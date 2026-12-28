"""Wave 16A behavioral unit tests for scripts/34 real MTP head, physical pruned loader,
deferred grading parity, batched left-padded DeltaNet parity, and scripts/20 volume=0 guard.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest
from safetensors.torch import save_file
import torch
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeDecoderLayer,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_20 = REPO_ROOT / "scripts/20_runpod_v080_edge_cloud_driver.py"
SCRIPT_34 = REPO_ROOT / "scripts/34_run_phase6_audit_pod.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_script20_pod_create_enforces_volume_zero_and_forwards_extra_args() -> None:
    m20 = _load_mod("s20_w16a", SCRIPT_20)
    cmd = m20.build_pod_create_cmd(gpu_id="NVIDIA A100-SXM4-80GB", container_disk_gb=180)
    assert "--container-disk-in-gb" in cmd and cmd[cmd.index("--container-disk-in-gb") + 1] == "180"
    assert "--volume-in-gb" in cmd and cmd[cmd.index("--volume-in-gb") + 1] == "0"
    rs = m20.build_remote_execution_script(
        runner_script="scripts/34_run_phase6_audit_pod.py",
        substage="6a_detector_shootout",
        extra_substage_args=("--defer-grading", "--gen-batch-size", "8"),
        vault_partition="A",
    )
    assert "--defer-grading" in rs and "--gen-batch-size" in rs and "8" in rs


def test_gpu_real_mtp_head_loads_strict_and_fails_loudly_when_missing(tmp_path: Path) -> None:
    m34 = _load_mod("s34_w16a_mtp", SCRIPT_34)
    text_cfg = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention"],
    )
    cfg = Qwen3_5MoeConfig(text_config=text_cfg, vision_config=Qwen3_5MoeVisionConfig(depth=1, hidden_size=16, intermediate_size=32, num_heads=2))
    cfg.save_pretrained(str(tmp_path))

    # 1. Missing mtp.* keys must raise RuntimeError (never silent fallback)
    save_file({"dummy.weight": torch.zeros(2, 2)}, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"dummy.weight": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="No `mtp.\\*` keys"):
        m34._GpuRealMtpHead.from_checkpoint_dir(tmp_path, device=torch.device("cpu"), dtype=torch.float32)

    # 2. Valid mtp.* checkpoint loads all keys strict=True and produces finite NextN hidden states
    torch.manual_seed(1969)
    dl = Qwen3_5MoeDecoderLayer(text_cfg, layer_idx=0)
    with torch.no_grad():
        for name, param in dl.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.02)
    tensors = {
        "mtp.pre_fc_norm_embedding.weight": torch.ones(32),
        "mtp.pre_fc_norm_hidden.weight": torch.ones(32),
        "mtp.fc.weight": torch.randn(32, 64) * 0.05,
        "mtp.norm.weight": torch.ones(32),
    }
    for k, v in dl.state_dict().items():
        tensors[f"mtp.layers.0.{k}"] = v.clone()
    save_file(tensors, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}), encoding="utf-8"
    )
    head = m34._GpuRealMtpHead.from_checkpoint_dir(tmp_path, device=torch.device("cpu"), dtype=torch.float32)
    assert head.keys_loaded == len(tensors)
    from transformers import DynamicCache

    cache = DynamicCache()
    prev_h0 = torch.randn(2, 4, 32)
    cur_e0 = torch.randn(2, 4, 32)
    mask0 = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    pos0 = torch.tensor([[0, 0, 1, 2], [0, 1, 2, 3]])
    h0 = head.forward_hidden(prev_h0, cur_e0, attn_mask_2d=mask0, position_ids=pos0, cache=cache)
    assert h0.shape == (2, 4, 32) and bool(torch.isfinite(h0).all().item())
    # Verify exact embed_then_hidden concatenation order against manual reference (catches M2 mutation!)
    ref_proj = head.fc(torch.cat([head.pre_fc_norm_embedding(cur_e0), head.pre_fc_norm_hidden(prev_h0)], dim=-1))
    swp_proj = head.fc(torch.cat([head.pre_fc_norm_hidden(prev_h0), head.pre_fc_norm_embedding(cur_e0)], dim=-1))
    assert float((ref_proj - swp_proj).abs().max().item()) > 1e-3
    pe0 = head.rotary_emb(ref_proj, pos0)
    m4_0 = head._build_4d_mask(mask0, 4, torch.float32)
    ref_h0 = head.norm(head.layer(ref_proj, position_embeddings=pe0, attention_mask=m4_0, position_ids=pos0, cache=DynamicCache()))
    assert float((h0 - ref_h0).abs().max().item()) <= 1e-5
    h1 = head.forward_hidden(
        torch.randn(2, 1, 32),
        torch.randn(2, 1, 32),
        attn_mask_2d=torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]),
        position_ids=torch.tensor([[3], [4]]),
        cache=cache,
    )
    assert h1.shape == (2, 1, 32) and bool(torch.isfinite(h1).all().item())


def test_detector_shootout_bs2_left_padded_real_mtp_matches_bs1(tmp_path: Path) -> None:
    """Regression test for W16A-B1: BS=2 left-padded real MTP-KL must match BS=1 exactly (incl. len-1 prompt)."""
    from unittest.mock import patch

    m34 = _load_mod("s34_w16a_mtp_par", SCRIPT_34)
    text_cfg = Qwen3_5MoeTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, num_experts=4, num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
    )
    cfg = Qwen3_5MoeConfig(text_config=text_cfg, vision_config=Qwen3_5MoeVisionConfig(depth=1, hidden_size=16, intermediate_size=32, num_heads=2))
    cfg.save_pretrained(str(tmp_path))
    torch.manual_seed(1969)
    dl = Qwen3_5MoeDecoderLayer(text_cfg, layer_idx=1)
    with torch.no_grad():
        for name, param in dl.named_parameters():
            param.fill_(1.0) if "norm" in name else param.normal_(0.0, 0.02)
    mtp_t = {
        "mtp.pre_fc_norm_embedding.weight": torch.ones(32),
        "mtp.pre_fc_norm_hidden.weight": torch.ones(32),
        "mtp.fc.weight": torch.randn(32, 64) * 0.05,
        "mtp.norm.weight": torch.ones(32),
        **{f"mtp.layers.0.{k}": v.clone() for k, v in dl.state_dict().items()},
    }
    save_file(mtp_t, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in mtp_t}}), encoding="utf-8"
    )
    mtp_head = m34._GpuRealMtpHead.from_checkpoint_dir(tmp_path, device=torch.device("cpu"), dtype=torch.float32)

    base_model = Qwen3_5MoeForCausalLM(text_cfg).eval()
    with torch.no_grad():
        for name, param in base_model.named_parameters():
            if not torch.isfinite(param).all():
                param.normal_(0.0, 0.02)

    class _VarTok:
        pad_token_id = 0
        eos_token_id = 63
        chat_template = None
        padding_side = "left"

        def __call__(self, texts, return_tensors="pt", padding=True):
            seqs = [[2, 3, 4] if t == "SHORT" else ([5] if t == "ONE" else [6, 7, 8, 9, 10]) for t in texts]
            ml = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), ml), dtype=torch.long)
            mask = torch.zeros((len(seqs), ml), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, ml - len(s) :] = torch.tensor(s, dtype=torch.long)
                mask[i, ml - len(s) :] = 1
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, ids, skip_special_tokens=True):
            return "FINAL_ANSWER: 1"

    def _run_case(bs: int, prompts: list[str], out_d: Path) -> dict[str, list[float]]:
        ns = type("NS", (), {
            "output_dir": str(out_d), "mini_smoke": False, "arm": "i_parent", "model_dir": str(tmp_path),
            "defer_grading": True, "score_from_transcripts": "", "parent_outcomes_json": "",
            "max_new_tokens": 4, "gen_batch_size": bs,
        })()
        fake_splits = {
            "d_fit": [{"orig_id": f"p{i}", "domain": "math", "prompt": p, "target": "1"} for i, p in enumerate(prompts)],
            "d_tune_quorum": [{"orig_id": "t0", "domain": "math", "prompt": "SHORT", "target": "1"}],
            "d_test": [{"orig_id": "e0", "domain": "math", "prompt": "SHORT", "target": "1"}],
        }
        with (
            patch.object(m34, "_load_real_parent_model_gpu", return_value=(base_model, _VarTok())),
            patch.object(m34._GpuRealMtpHead, "from_checkpoint_dir", return_value=mtp_head),
            patch.object(m34, "load_jsonl", side_effect=lambda p: fake_splits[Path(p).stem]),
            patch.object(m34, "validate_evidence_record", return_value=None),
        ):
            m34.run_substage_6a_detector_shootout(ns)
        import gzip
        out = {}
        with gzip.open(out_d / "raw_detector_i_parent_d_fit.jsonl.gz", "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                out[r["item_id"]] = r["per_step_mtp_kl"]
        return out

    r_bs1_s = _run_case(1, ["SHORT"], tmp_path / "b1_s")
    r_bs1_o = _run_case(1, ["ONE"], tmp_path / "b1_o")
    r_bs2_sl = _run_case(2, ["SHORT", "LONG"], tmp_path / "b2_sl")
    r_bs2_ol = _run_case(2, ["ONE", "LONG"], tmp_path / "b2_ol")
    for a, b in zip(r_bs1_s["p0"], r_bs2_sl["p0"]):
        assert abs(a - b) <= 1e-4, f"BS=2 left-pad SHORT drifted vs BS=1: {r_bs1_s['p0']} vs {r_bs2_sl['p0']}"
    for a, b in zip(r_bs1_o["p0"], r_bs2_ol["p0"]):
        assert abs(a - b) <= 1e-4, f"BS=2 left-pad ONE drifted vs BS=1: {r_bs1_o['p0']} vs {r_bs2_ol['p0']}"


def test_physical_pruned_model_loader_handles_heterogeneous_experts(tmp_path: Path) -> None:
    m34 = _load_mod("s34_w16a_phys", SCRIPT_34)
    text_cfg = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
    )
    vis_cfg = Qwen3_5MoeVisionConfig(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    cfg = Qwen3_5MoeConfig(text_config=text_cfg, vision_config=vis_cfg)
    cfg.save_pretrained(str(tmp_path))
    torch.manual_seed(2027)
    full = Qwen3_5MoeForConditionalGeneration(cfg).eval()
    sd = {k: v.clone() for k, v in full.state_dict().items()}
    # Prune layer 0 to 6 experts, layer 1 to 4 experts (while config still says num_experts=8)
    for li, e_keep in ((0, 6), (1, 4)):
        sd[f"model.language_model.layers.{li}.mlp.gate.weight"] = sd[f"model.language_model.layers.{li}.mlp.gate.weight"][:e_keep].contiguous()
        sd[f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"] = sd[f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"][:e_keep].contiguous()
        sd[f"model.language_model.layers.{li}.mlp.experts.down_proj"] = sd[f"model.language_model.layers.{li}.mlp.experts.down_proj"][:e_keep].contiguous()
    # Save minimal dummy tokenizer config via fast save workaround
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    save_file(sd, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in sd}}), encoding="utf-8"
    )

    from unittest.mock import patch

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "left"

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTok()):
        loaded, _tok = m34._load_physical_pruned_model_gpu(tmp_path, device=torch.device("cpu"), dtype=torch.float32)
    l0 = loaded.model.language_model.layers[0].mlp
    l1 = loaded.model.language_model.layers[1].mlp
    assert l0.gate.weight.shape == (6, 32) and l0.experts.down_proj.shape == (6, 32, 16)
    assert l1.gate.weight.shape == (4, 32) and l1.experts.down_proj.shape == (4, 32, 16)
    with torch.no_grad():
        out = loaded.model.language_model(input_ids=torch.tensor([[2, 3, 4, 5]]), attention_mask=torch.ones(1, 4, dtype=torch.long))
    assert out.last_hidden_state.shape == (1, 4, 32) and bool(torch.isfinite(out.last_hidden_state).all().item())


def test_detector_shootout_defer_grading_and_local_scoring_parity(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_bs2"
    scored_dir = tmp_path / "scored"
    inline_dir = tmp_path / "inline_bs1"
    for d, extra in (
        (raw_dir, ["--defer-grading", "--gen-batch-size", "2"]),
        (inline_dir, ["--gen-batch-size", "1"]),
    ):
        r = subprocess.run(
            [sys.executable, str(SCRIPT_34), "--substage", "6a_detector_shootout", "--output-dir", str(d), "--mini-smoke", *extra],
            capture_output=True, text=True, check=False,
        )
        assert r.returncode == 0, r.stderr + r.stdout

    assert (raw_dir / "detector_shootout_iii_winner_meta.json").is_file()
    assert (raw_dir / "raw_detector_iii_winner_d_test.jsonl.gz").is_file()
    assert not (raw_dir / "detector_shootout_iii_winner_summary.json").exists()

    r2 = subprocess.run(
        [
            sys.executable, str(SCRIPT_34),
            "--substage", "6a_detector_shootout",
            "--output-dir", str(scored_dir),
            "--score-from-transcripts", str(raw_dir),
            "--mini-smoke",
        ],
        capture_output=True, text=True, check=False,
    )
    assert r2.returncode == 0, r2.stderr + r2.stdout
    s_in = json.loads((inline_dir / "detector_shootout_iii_winner_summary.json").read_text(encoding="utf-8"))
    s_sc = json.loads((scored_dir / "detector_shootout_iii_winner_summary.json").read_text(encoding="utf-8"))
    assert s_sc["graded_locally_deferred"] is True
    assert s_sc["router_weights_sha256"] == s_in["router_weights_sha256"]
    assert s_sc["s1_fired"] == s_in["s1_fired"]
    assert (scored_dir / "detector_outcomes_iii_winner.json").is_file()


def test_score_vault_v2a_encrypted_roundtrip_and_usage_log(tmp_path: Path) -> None:
    import hashlib

    m34 = _load_mod("s34_w16a_vault", SCRIPT_34)
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_p = tmp_path / "priv.pem"
    priv_p.write_bytes(
        priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    pub = priv.public_key()

    vdir = tmp_path / "vault"
    vdir.mkdir()
    key_bytes = os.urandom(32)
    key_p = tmp_path / "vault.key"
    key_p.write_text(key_bytes.hex(), encoding="utf-8")
    items = [
        {"item_id": "m1", "domain": "math", "prompt": "2+2?", "target": "4"},
        {"item_id": "f1", "domain": "fact", "prompt": "Capital of France?", "target": "Paris"},
    ]
    v_pt = ("\n".join(json.dumps(x) for x in items) + "\n").encode("utf-8")
    vn = os.urandom(12)
    (vdir / "vault_v2_a.enc").write_bytes(vn + AESGCM(key_bytes).encrypt(vn, v_pt, b"VAULT_V2-A"))
    v_sha = hashlib.sha256((vdir / "vault_v2_a.enc").read_bytes()).hexdigest()
    usage_key = "a" * 64

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding

    tx = [
        {"item_id": "m1", "domain": "math", "truncated": False, "generated_ids": [1], "decoded_text": "FINAL_ANSWER: 4"},
        {"item_id": "f1", "domain": "fact", "truncated": False, "generated_ids": [2], "decoded_text": "FINAL_ANSWER: Lyon"},
    ]
    eph = os.urandom(32)
    en = os.urandom(12)
    ct = AESGCM(eph).encrypt(en, ("\n".join(json.dumps(x) for x in tx) + "\n").encode("utf-8"), f"VAULT_V2_TX-A-{usage_key}".encode("utf-8"))
    wk = pub.encrypt(eph, asym_padding.OAEP(mgf=asym_padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    enc_tx_p = tmp_path / "tx.enc"
    enc_tx_p.write_bytes(len(wk).to_bytes(4, "big") + wk + en + ct)
    tx_sha = hashlib.sha256(enc_tx_p.read_bytes()).hexdigest()
    # Recompute content-addressed usage_key matching real SHA-256 values (blocks forged usage_key)
    usage_key = m34.compute_vault_usage_key(vault_partition_sha256=v_sha, weights_digest="b" * 64, mask_hash="c" * 64)
    ct = AESGCM(eph).encrypt(en, ("\n".join(json.dumps(x) for x in tx) + "\n").encode("utf-8"), f"VAULT_V2_TX-A-{usage_key}".encode("utf-8"))
    enc_tx_p.write_bytes(len(wk).to_bytes(4, "big") + wk + en + ct)
    tx_sha = hashlib.sha256(enc_tx_p.read_bytes()).hexdigest()

    meta_p = tmp_path / "meta.json"
    meta_p.write_text(
        json.dumps({
            "usage_key": usage_key,
            "vault_partition_sha256": v_sha,
            "weights_digest": "b" * 64,
            "mask_hash": "c" * 64,
            "arm": "ii_brodmann_physical",
            "evidence_class": "real_weights_gpu",
            "actual_param_count": 22_894_847_856,
            "token_cap": 1024,
            "encrypted_transcript_sha256": tx_sha,
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    r = subprocess.run(
        [
            sys.executable, str(SCRIPT_34),
            "--substage", "score_vault_v2a_encrypted",
            "--output-dir", str(out_dir),
            "--vault-dir", str(vdir),
            "--vault-key-file", str(key_p),
            "--deferred-meta-json", str(meta_p),
            "--encrypted-transcript-path", str(enc_tx_p),
            "--transcript-privkey-file", str(priv_p),
        ],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    s = json.loads((out_dir / "vault_v2a_ii_brodmann_physical_summary.json").read_text(encoding="utf-8"))
    assert s["correct"] == 1 and s["sample_size_n"] == 2 and s["accuracy"] == 0.5
    assert s["by_domain"]["math"]["correct"] == 1 and s["by_domain"]["fact"]["correct"] == 0
    assert (vdir / "usage_log.jsonl").is_file()
    log_rec = json.loads((vdir / "usage_log.jsonl").read_text(encoding="utf-8").strip())
    assert log_rec["usage_key"] == usage_key and log_rec["completed"] is True

    # Tampered SHA-256 in metadata MUST fail closed (catches M4 mutation!)
    bad_meta_p = tmp_path / "bad_meta.json"
    bad_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    bad_meta["encrypted_transcript_sha256"] = "0" * 64
    bad_meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
    r_bad = subprocess.run(
        [
            sys.executable, str(SCRIPT_34),
            "--substage", "score_vault_v2a_encrypted",
            "--output-dir", str(tmp_path / "out_bad"),
            "--vault-dir", str(vdir),
            "--vault-key-file", str(key_p),
            "--deferred-meta-json", str(bad_meta_p),
            "--encrypted-transcript-path", str(enc_tx_p),
            "--transcript-privkey-file", str(priv_p),
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_bad.returncode != 0 and "SHA-256 mismatch" in (r_bad.stderr + r_bad.stdout)


def test_gpu_real_mtp_head_defaults_sdpa_and_matches_eager_parity() -> None:
    import copy as _copy
    from transformers import DynamicCache

    m34 = _load_mod("s34_w16a_sdpa", SCRIPT_34)
    text_cfg = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention"],
    )
    mtp_sdpa = m34._GpuRealMtpHead(text_cfg, device=torch.device("cpu"), dtype=torch.float32).eval()
    assert mtp_sdpa.mtp_cfg._attn_implementation == "sdpa"
    torch.manual_seed(1969)
    with torch.no_grad():
        for p in mtp_sdpa.parameters():
            p.normal_(0.0, 0.02)
    eager_cfg = _copy.deepcopy(text_cfg)
    eager_cfg._attn_implementation = "eager"
    eager_cfg._experts_implementation = "eager"
    mtp_eager = m34._GpuRealMtpHead(eager_cfg, device=torch.device("cpu"), dtype=torch.float32).eval()
    mtp_eager.load_state_dict(mtp_sdpa.state_dict(), strict=True)

    prev_h = torch.randn(2, 5, 32)
    tok_emb = torch.randn(2, 5, 32)
    m2 = torch.tensor([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    pos = (m2.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        os_ = mtp_sdpa.forward_hidden(prev_h, tok_emb, attn_mask_2d=m2, position_ids=pos, cache=DynamicCache())
        oe_ = mtp_eager.forward_hidden(prev_h, tok_emb, attn_mask_2d=m2, position_ids=pos, cache=DynamicCache())
    assert bool(torch.isfinite(os_).all().item())
    assert float((os_ - oe_).abs().max().item()) < 1e-5
    # Verify single-token decode step parity too
    m2_step = torch.cat([m2, torch.ones((2, 1), dtype=torch.long)], dim=1)
    pos_step = (m2_step.cumsum(-1) - 1).clamp_min(0)[:, -1:]
    h1 = torch.randn(2, 1, 32)
    e1 = torch.randn(2, 1, 32)
    with torch.no_grad():
        cs, ce = DynamicCache(), DynamicCache()
        _ = mtp_sdpa.forward_hidden(prev_h, tok_emb, attn_mask_2d=m2, position_ids=pos, cache=cs)
        _ = mtp_eager.forward_hidden(prev_h, tok_emb, attn_mask_2d=m2, position_ids=pos, cache=ce)
        os1 = mtp_sdpa.forward_hidden(h1, e1, attn_mask_2d=m2_step, position_ids=pos_step, cache=cs)
        oe1 = mtp_eager.forward_hidden(h1, e1, attn_mask_2d=m2_step, position_ids=pos_step, cache=ce)
    assert bool(torch.isfinite(os1).all().item())
    assert float((os1 - oe1).abs().max().item()) < 1e-5


def test_detector_shootout_length_sorted_chunking_and_oom_backoff(tmp_path: Path) -> None:
    import gzip
    from unittest.mock import patch

    m34 = _load_mod("s34_w16a_sort", SCRIPT_34)
    base_model, _ = m34._build_mini_model_for_smoke()
    seen_batch_lens: list[list[int]] = []
    oom_once = {"done": False}
    orig_bb = base_model.model

    class _LenTok:
        pad_token_id = 0
        eos_token_id = 1
        chat_template = None
        padding_side = "left"

        def __call__(self, texts, **kwargs):
            lens = [max(2, len(t) // 100 + 2) for t in texts]
            seen_batch_lens.append([len(t) for t in texts])
            if len(texts) >= 2 and len(texts[0]) < 100 and not oom_once["done"]:
                oom_once["done"] = True
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            ml = max(lens)
            ids = torch.zeros((len(texts), ml), dtype=torch.long)
            mask = torch.zeros((len(texts), ml), dtype=torch.long)
            for i, ln in enumerate(lens):
                ids[i, ml - ln :] = 3
                mask[i, ml - ln :] = 1
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, ids, skip_special_tokens=True):
            return "FINAL_ANSWER: 1"

    rows = [
        {"orig_id": "vlong", "domain": "code", "prompt": "X" * 4200, "target": "1"},
        {"orig_id": "s1", "domain": "math", "prompt": "A" * 20, "target": "1"},
        {"orig_id": "med", "domain": "arc", "prompt": "B" * 1200, "target": "1"},
        {"orig_id": "s2", "domain": "math", "prompt": "C" * 30, "target": "1"},
        {"orig_id": "long", "domain": "code", "prompt": "D" * 2100, "target": "1"},
    ]
    fake_splits = {"d_fit": rows, "d_tune_quorum": rows[:2], "d_test": rows[:2]}
    ns = m34.parse_args([
        "--substage", "6a_detector_shootout", "--arm", "i_parent",
        "--output-dir", str(tmp_path), "--gen-batch-size", "16",
        "--max-new-tokens", "2", "--defer-grading",
    ])
    with (
        patch.object(m34, "_load_real_parent_model_gpu", return_value=(base_model, _LenTok())),
        patch.object(m34._GpuRealMtpHead, "from_checkpoint_dir", side_effect=lambda *a, **k: m34._GpuRealMtpHead(base_model.config, device=torch.device("cpu"), dtype=torch.float32).eval()),
        patch.object(m34, "load_jsonl", side_effect=lambda p: fake_splits[Path(p).stem]),
        patch.object(m34, "validate_evidence_record", return_value=None),
        patch.object(torch.cuda, "empty_cache", return_value=None),
    ):
        # Ensure MTP head weights are initialized so outputs are finite
        orig_init = m34._GpuRealMtpHead.__init__
        def _init_filled(self, *a, **k):
            orig_init(self, *a, **k)
            self.keys_loaded = 19
            with torch.no_grad():
                for p in self.parameters():
                    p.normal_(0.0, 0.01)
        with patch.object(m34._GpuRealMtpHead, "__init__", _init_filled):
            m34.run_substage_6a_detector_shootout(ns)

    assert oom_once["done"] is True
    # Confirm long prompt (>3800), long (2100), and med (1200) were never grouped with short prompts
    for bl in seen_batch_lens:
        if any(x > 3800 for x in bl):
            assert len(bl) == 1
        if any(x > 1800 for x in bl):
            assert max(bl) - min(bl) < 2000
    got_ids = {json.loads(ln)["item_id"] for ln in gzip.open(tmp_path / "raw_detector_i_parent_d_fit.jsonl.gz", "rt", encoding="utf-8") if ln.strip()}
    assert got_ids == {"vlong", "s1", "med", "s2", "long"}


def test_physical_pruned_loader_places_visual_on_same_device_as_text_and_sets_sdpa(tmp_path: Path) -> None:
    from unittest.mock import patch

    m34 = _load_mod("s34_w16a_phys_dev", SCRIPT_34)
    text_cfg = Qwen3_5MoeTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, num_experts=8, num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
    )
    vis_cfg = Qwen3_5MoeVisionConfig(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    cfg = Qwen3_5MoeConfig(text_config=text_cfg, vision_config=vis_cfg)
    cfg.save_pretrained(str(tmp_path))
    full = Qwen3_5MoeForConditionalGeneration(cfg).eval()
    sd = {k: v.clone() for k, v in full.state_dict().items()}
    save_file(sd, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in sd}}), encoding="utf-8"
    )
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")

    # Verify visual keys are NOT hardcoded to CPU and SDPA is selected by default
    from safetensors import safe_open as real_safe_open

    seen_devs = {}
    orig_to = torch.Tensor.to
    class _SpySf:
        def __init__(self, path, framework="pt", device="cpu"):
            self._inner = real_safe_open(path, framework=framework, device=device)
        def __enter__(self):
            self._sf = self._inner.__enter__()
            return self
        def __exit__(self, *a):
            return self._inner.__exit__(*a)
        def get_slice(self, k):
            return self._sf.get_slice(k)
        def get_tensor(self, k):
            t = self._sf.get_tensor(k)
            class _Wrap:
                def __init__(self, ten, key):
                    self._t, self._k = ten, key
                def to(self, device=None, **kw):
                    seen_devs[self._k] = str(device)
                    return orig_to(self._t, device=torch.device("cpu"), **kw)
            return _Wrap(t, k)

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "left"

    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTok()),
        patch("safetensors.safe_open", _SpySf),
    ):
        loaded, _ = m34._load_physical_pruned_model_gpu(tmp_path, device=torch.device("cpu"), dtype=torch.float32)
    assert loaded.config._attn_implementation == "sdpa"
    assert loaded.config.text_config._attn_implementation == "sdpa"
    # Even better: check line-free invariant directly via sentinel device object matching check
    vis_keys = [k for k in seen_devs if k.startswith("model.visual.")]
    assert vis_keys, "expected visual keys loaded"
    assert all(seen_devs[k] == "cpu" for k in vis_keys)

    # Also spy with a sentinel device label (non-cpu) so hardcoded `torch.device('cpu')` for visual is caught!
    seen_noncpu = {}
    class _SpySf2(_SpySf):
        def get_tensor(self, k):
            t = self._sf.get_tensor(k)
            class _Wrap2:
                def __init__(self, ten, key):
                    self._t, self._k = ten, key
                def to(self, device=None, **kw):
                    seen_noncpu[self._k] = device
                    return orig_to(self._t, device=torch.device("cpu"), **kw)
            return _Wrap2(t, k)

    sentinel_dev = "cuda:0"
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTok()),
        patch("safetensors.safe_open", _SpySf2),
    ):
        try:
            m34._load_physical_pruned_model_gpu(tmp_path, device=sentinel_dev, dtype=torch.float32)  # type: ignore[arg-type]
        except (RuntimeError, AssertionError):
            pass
    assert all(seen_noncpu[k] == sentinel_dev for k in vis_keys), f"visual key sent to wrong device: {[(k, seen_noncpu[k]) for k in vis_keys[:3]]}"
