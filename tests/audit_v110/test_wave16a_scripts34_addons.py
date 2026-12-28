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
    h0 = head.forward_hidden(
        torch.randn(2, 4, 32),
        torch.randn(2, 4, 32),
        attn_mask_2d=torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
        position_ids=torch.tensor([[0, 0, 1, 2], [0, 1, 2, 3]]),
        cache=cache,
    )
    assert h0.shape == (2, 4, 32) and bool(torch.isfinite(h0).all().item())
    h1 = head.forward_hidden(
        torch.randn(2, 1, 32),
        torch.randn(2, 1, 32),
        attn_mask_2d=torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]),
        position_ids=torch.tensor([[3], [4]]),
        cache=cache,
    )
    assert h1.shape == (2, 1, 32) and bool(torch.isfinite(h1).all().item())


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
