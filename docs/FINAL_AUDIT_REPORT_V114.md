# Project Armstrong `v1.1.4` — Final Consolidated Executive Audit Dossier (`TASK-20261228-16D`)

- **Consolidation Date (UTC):** `2026-12-28`
- **Branch:** `main`
- **Executed Code Commit (Wave 16C, Independent Reviewer Signed `11/11` Mutations):** `55ad84428cc9110cd2ae69526b4c2dfb1c4fb4d1`
- **Pre-16D Ledger Commit (`main` HEAD at start of 16D):** `6af5ebc77aba3372b433e4ee26660d72a530bc39`
- **Prior Baseline Reports (Preserved Immutable):** `docs/FINAL_AUDIT_OVERHAUL_REPORT_V110.md` (`v1.1.1` gap closure), `docs/AUDIT_ISSUES_REGISTER_DF11903.md` (`v1.0.9` register), `docs/PREREGISTRATION.md` (dated pre-registration amendments)
- **Additional Cloud Spend (`TASK-20261228-16D`):** **`$0.00`** (`runpodctl pod list --all -o json == []`, `0` active pods)
- **60-Issue Ledger Status:** **`60/60` closed** (`40 CLOSED_VERIFIED`, `7 CLOSED_NEGATIVE_RESULT`, `13 CLAIM_WITHDRAWN`, `0 OPEN`, `0 PENDING_GPU`, `0 REOPENED`), **`60/60` non-empty Reviewer `verify.log` paths verified on disk**, both ledger copies byte-identical.
- **Sealed Vault Hygiene:** **`VAULT_V2-B` strictly unopened** (`~/.local/share/armstrong_sealed_vault_v2/usage_log.jsonl` contains `4` entries, all `partition='A'`, `0` entries for `'B'`).

---

## 1. Executive Summary & Local Meta-Stream Mount Disposition

Waves `16A` (`d1ad5d8`), `16B` (`f33351c`), `16C` (`55ad844` / `6af5ebc`), and `16D` (this consolidation) brought Project Armstrong from `13` unresolved issues (`11 PENDING_GPU`, `2 OPEN`) to **`60/60` Reviewer-verified closed issues** with strict forensic separation between passing infrastructure gates and honest negative scientific outcomes:

1. **Conditional Local `< 8.0B` Meta-Stream Mount (`TASK-20261228-16D` Step 1) — `N/A (NOT_PUSHED_DUE_TO_S4)`:**
   - Wave `16C` built and cold-reloaded a real 40-layer `< 8.0B` `Gen-0 v2` checkpoint (`7,385,071,984` logical params = `7.385072B`, `5.239955 GB` safetensors / `5.263227 GB` decimal directory, separate `BF16` delta shard `0.583920 GB` `<= 1.30 GB`) and cut `H_test` perplexity by **`-87.9%`** vs `v1.1.0` (`236.2473 -> 28.605437`).
   - Because `28.605437` still exceeded the pre-registered Stopping Rule `S4` threshold (`19.218110` = `1.5 * 12.812073`), `S4` fired (`ratio = 2.232694`). Per protocol, `beyblado5/armstrong-qwen3.6-sub8b` received **zero model weights** and `VAULT_V2-B` stayed strictly sealed.
   - Live Hugging Face API check (`HfApi.repo_info("beyblado5/armstrong-qwen3.6-sub8b", repo_type="model", files_metadata=True)`) confirms `private=True`, `sha=60b72f9a4a221393e5e2006f25715559c64de4a`, containing only `.gitattributes` (`1,519` bytes, blob `a6344aac8c09253b3b630fb776ae94478aa0275b`). *(Correction to Wave 16C `carbon_sync.md` prose: the single `1,519`-byte file is `.gitattributes`, not `README.md`.)*
   - Therefore, local `torch.device("meta")` shard-streaming mount and parity check against a pushed `< 8.0B` checkpoint are **not applicable** in `16D`. Only legacy checkpoints (`armstrong-18b-a3b-brodmann`, `armstrong-18b-a3b-uniform128`) reside in `~/armstrong_recovery/checkpoints/`.
2. **Pre-Registered Stopping Rule Verdicts (Final Post-Wave-16C State):**
   - **`S1` (Error Detector vs Simple Baselines, Wave `16A`):** **FIRED (`NOT PASSED`).** On real 40-layer `iii_winner` `D_test` (`n=260`), `AccGhostMonitor` `ghost_score` (`AUROC=0.802951`, `AURC=0.221285`) lost to `hidden_linear_probe` (`0.886734` / `0.174563`), `prompt_only_classifier` (`0.848719`), and `token_entropy` (`0.812201`). On `i_parent`, `ghost_score` scored `0.500000` vs `hidden_linear_probe` `0.810871`. Default remains **`acc_ghost_enabled = False`**.
   - **`S2` (Clean REAP Winner vs Random Controls, `v1.1.1` Regrade):** **PASSED.** Frozen `f522cda` Ring-0 regrade on `VAULT_V2-A` (`n=320`, `0` grader exclusions): `iii_winner` `108/320` (`33.75%`) vs `iv_random_4101` `36/320` (`11.25%`), `+22.50 pp` (McNemar `n10=79, n01=7, p=1.52e-16`), `H_test` NLL delta `+0.163866`.
   - **`S3` (Sealed `VAULT_V2-B` Sub-8B vs 4-bit `Qwen3.5-4B`):** **NOT EVALUATED** (`VAULT_V2-B` kept sealed because `S4` fired).
   - **`S4` (`< 8.0B` `Gen-0 v2` `H_test` PPL <= `1.5x` Parent):** **FIRED (`NOT PASSED`).** `28.605437 > 19.218110` (`2.232694x` parent `12.812073`).
3. **Honest Target-Scale Zero-Teacher Delta RSI Result (Wave `16C`, Issues `4.10` & `6.4`):**
   - Pure air-gapped mechanics (`ARMSTRONG_PURE_RSI_AIRGAP=1`, `parent_72gb_deleted=True`, `external_teacher_vram_bytes=0`, `EpiC delta_rho=1.718232`, `4/4` frozen base+ghost shards `0` bytes changed, `obs_max_abs_grad=0.0`, `bwrap_available=False` so `16` code items cleanly excluded without unsandboxed fallback) executed end-to-end on real 40-layer H100 weights (`6.4` → `CLOSED_VERIFIED`).
   - Accuracy outcome is an **honest null / negative result** (`4.10` → `CLOSED_NEGATIVE_RESULT`): `Gen-0 v2` truncated `240/240` non-code `Select` items (`uopsd_pairs=0`), `Gen-1` scored `0/240` (`n01=0, n10=0, p=1.0`), `Gen-2` scored `1/240` (`0.42%`, `n01=1, n10=0, p=1.0`, nominal tie-break promotion only — NOT statistically significant), and `tool_math` scored `0/56` across all three generations.

---

## 2. Verified Real-Weight Benchmark & Evaluation Ledger (`weight_class`, `actual_param_count`, `sample_size_n`, `token_cap`)

| Milestone / Arm | `weight_class` | `evidence_class` | `actual_param_count` | Benchmark / Split | `sample_size_n` | `token_cap` | Key Verified Result |
|---|---|---|---:|---|---:|---:|---|
| `i_parent` (`Qwen3.6-35B-A3B`) | `pretrained_full_40l` | `real_weights_gpu` | `35,951,822,704` | `VAULT_V2-A` (frozen `f522cda`) | `320` | `1024` | `124/320` (**`38.75%`**; math `70/110`, code `39/105`, fact `15/105`, trunc `63`) |
| `iii_winner` (`REAP 85/38/75`, runtime mask) | `pretrained_full_40l` | `real_weights_gpu` | `35,951,822,704` *(~`22.9B` active equiv.)* | `VAULT_V2-A` (frozen `f522cda`) | `320` | `1024` | `108/320` (**`33.75%`**, **`87.10%`** ret; math `76/110`, code `29/105`, fact `3/105`, trunc `57`) |
| `ii_brodmann_physical` (contrastive CHAP) | `pretrained_full_40l` | `real_weights_gpu` | `22,050,207,088` *(excl. `0.845B` `mtp.*`)* | `VAULT_V2-A` (`@d1ad5d8`, Wave `16A`) | `320` | `1024` | `71/320` (**`22.19%`**, **`57.26%`** ret; math `49/110`, code `22/105`, fact `0/105`, trunc `27`, `40.26 tok/s`) |
| `iv_random_4101` (`6,092E` random) | `pretrained_full_40l` | `real_weights_gpu` | `35,951,822,704` *(~`22.9B` active equiv.)* | `VAULT_V2-A` (frozen `f522cda`) | `320` | `1024` | `36/320` (**`11.25%`**, **`29.03%`** ret; math `19/110`, code `14/105`, fact `3/105`, trunc `90`) |
| `i_parent` detector shootout (`S1`) | `pretrained_full_40l` | `real_weights_gpu` | `35,951,822,704` | `D_fit`/`D_tune`/`D_test` (`@2d716a1`) | `260` | `1024` | `ghost=0.5000` vs `hidden_probe=0.8109`, `prompt_only=0.8090`, `entropy=0.7054` (`S1 FIRED`) |
| `iii_winner` detector shootout (`S1`) | `pretrained_full_40l` | `real_weights_gpu` | `35,951,822,704` | `D_fit`/`D_tune`/`D_test` (`@2d716a1`) | `260` | `1024` | `ghost=0.8030` vs `hidden_probe=0.8867`, `prompt_only=0.8487`, `entropy=0.8122`, `mtp_kl=0.7792` (`S1 FIRED`); `y_excised_err` (`n=20`): `ghost=0.5749` vs `mtp_kl=0.7513` |
| CUDA `grouped_mm` parity (`7.4`) | `random_mini_toy` | `random_mini` | `0` *(mini BF16 `E=6/H=32`, `E=8/H=128`)* | `pytest -m gpu` (`@d1ad5d8`) | `2` | `0` | `2 passed` (`7.12s`, `UNTESTED_NO_CUDA=0`) |
| `Gen-0 v1` (`v1.1.0` `MR75` + `INT4`) | `pretrained_full_40l` | `real_weights_gpu` | `6,636,000,000` *(approx.)* | Cold-reloaded `H_test` (`5.3`) | `256` | `512` | `H_test PPL=236.2473` (`S4 FIRED`), closed-book math `0/56` |
| `Gen-0 v2` (`v1.1.3` Wave `16C`, Rung-2 `ShLoRA`) | `pretrained_full_40l` | `real_weights_gpu` | `7,385,071,984` (`5.263227 GB` dir) | Cold-reloaded `H_test` (`@55ad844`) | `256` | `256` | `H_select`: `9.787 -> 12.237 -> 58.038 -> 61.333 -> 30.439 (R1) -> 28.485 (R2)`; `H_test PPL=28.605437` (`-87.9%` vs `v1.1.0`, **`S4 FIRED`** vs `19.218110`); ViT 3-img PASS; `MTP-64` `0.426897` (`KL=1.5294`) |
| `Gen-0 v2` -> `Gen-1` -> `Gen-2` RSI (`4.10`/`6.4`) | `pretrained_full_40l` | `real_weights_gpu` | `7,385,071,984` (`0.583920 GB` delta) | Non-code `Select` (`16` code excl., no `bwrap`) | `240` | `512` | `Gen-0`: `0/240` (`H_sel=28.483`); `Gen-1`: `0/240` (`KL=0.0224`, `p=1.0`); `Gen-2`: `1/240` (`KL=0.0227`, `n01=1, n10=0, p=1.0`, `obs_grad=0.0`, `0 B` base change) |
| Stage 03 `<tool_call>` math transcripts | `pretrained_full_40l` | `real_weights_gpu` | `7,385,071,984` | `rsi_gen{0,1,2}_tool_math.jsonl` | `56` | `512` | `0/56` correct in all 3 gens; `<tool_call>` tag count: `11` / `3` / `4` (`26,911` / `27,142` / `27,186` emitted tokens) |

---

## 3. Wave `16D` Consolidation & Integrity Audits (`$0.00`)

1. **60/60 Audit Closure Ledger Verification:**
   - Both `docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md` and `artifacts/audit_overhaul_v110/TECHNICAL_ISSUES_CLOSURE_LEDGER.md` are **byte-identical**.
   - `60` total rows, `60` unique IDs, `0` duplicates.
   - Status counts: **`40 CLOSED_VERIFIED`**, **`7 CLOSED_NEGATIVE_RESULT`**, **`13 CLAIM_WITHDRAWN`**, **`0 OPEN`**, **`0 PENDING_GPU`**, **`0 REOPENED`**.
   - Evidence-class counts: `38 code_check`, `15 real_weights_gpu`, `6 real_weights_cpu`, `1 random_mini` (issue `7.4`).
   - On-disk receipt check: **`60/60` non-empty Reviewer `verify.log` files verified present on disk** (`MISSING_EV=0`, `EMPTY_EV=0`).
2. **Wave `16C` Downloaded Manifest SHA-256 Re-Verification:**
   - `artifacts/v112c_sub8b_vaultv2b_rsi/phase6_downloads/00_env_and_parent_dl`: `2/2` files match SHA-256 & byte length (`diff=0`).
   - `artifacts/v112c_sub8b_vaultv2b_rsi/phase6_downloads/01_gen0_build`: `5/5` files match SHA-256 & byte length (`diff=0`).
   - `artifacts/v112c_sub8b_vaultv2b_rsi/phase6_downloads/03_stage2_rsi`: `7/7` files match SHA-256 & byte length (`diff=0`).
3. **Sealed `VAULT_V2-B` & Cloud Quarantine Verification:**
   - `~/.local/share/armstrong_sealed_vault_v2/usage_log.jsonl`: `4` entries total, **all `4` on `partition='A'`** (`i_parent`, `iii_winner`, `iv_random_4101`, `ii_brodmann_physical`), **`0` entries on `partition='B'`**.
   - `runpodctl pod list --all -o json`: **`[]`** (`0` active pods, `$0/hr`).
4. **Codebase Footprint (`main`):**
   - `src/armstrong`: `48` `.py` files, **`29,249` lines** (`-36,581` vs `df11903`'s `65,830`).
   - `scripts`: `10` `.py` files, **`9,928` lines**.
   - Combined `src + scripts`: **`39,177` lines** (`-56,907` / `-59.2%` vs `df11903`'s `96,084` baseline in `feature_freeze_line_ledger.json`).
   - `src/armstrong/rsi/delta_self_distill.py`: **`443` lines** (`< 450`).
   - Note: `README.md` retains its `v1.1.1` baseline wording to preserve `test_issue_7_5_7_6_accurate_specs_and_vllm_deleted` invariants untouched.

---

## 4. Cumulative Cloud Spend & Storage Accounting

| Wave / Phase | RunPod Spend (USD) | Cap (USD) | Final Balance (USD) | Active Pods | Notes |
|---|---:|---:|---:|---:|---|
| Pre-`v1.1.0` baseline | `>= $3.21` | — | — | `0` | `~$2.93` `v0.7.0` H100 + `$0.2768` 2026-12-26 failed pods (2026-12-24 pod unarchived) |
| `v1.1.0-audit` (`6c448f0`) | `$9.7814` | `$18.00` | — | `0` | Pod `dpxt4fh36jjbhr` (`A100-SXM4-80GB`, `267.98 min`, `S4` fired) |
| `v1.1.1` (`1932611`) + `v1.1.1a` (`b81edcf`) | `$0.00` | `$0.00` | — | `0` | Local CPU audit & Step-3 merge repair |
| `v1.1.2a` Wave `16A` (`d1ad5d8`) | `$14.3197` | `$15.00` | `$63.1723` | `0` | `$57.4920 + $20.00` top-up; pods `2s4qlc7hta45ju` + `hmh4qrx9avrd02` + `$2.8568` aborted attempts |
| `v1.1.2b` Wave `16B` (`f33351c`) | `$0.00` | `$0.00` | — | `0` | Local CPU prep + `6/6` mutation proofs |
| `v1.1.3` Wave `16C` (`55ad844`) | `$14.0705` | `$22.00` | `$49.0084` | `0` | Starting `$63.0789` (`$0.0934` metering drift vs `16A` final); `$6.3697` debug pods + `$7.7008` final pod `cigxjo1hxaulzj` |
| `v1.1.4` Wave `16D` (this dossier) | **`$0.00`** | `$0.00` | `$49.0084` | **`0`** | Local CPU consolidation only |
| **Total Documented (`v1.1.0`–`v1.1.4`)** | **`$38.1716`** | — | **`$49.0084`** | **`0`** | **`>= $41.3816` including pre-`v1.1.0` minimum** |

- **Hugging Face Private Storage (`beyblado5`, `< 100.0 GB` decimal quota):**
  - `beyblado5/armstrong-18b-a3b-brodmann`: `45.8551 GB` (`private=True`, per `cloud_spend_and_storage_receipt.json`)
  - `beyblado5/armstrong-18b-a3b-brodmann-v070-rsi`: `45.8576 GB` (`private=True`, **`DEPRECATED_DIVERGED_STAGE2`**)
  - `beyblado5/armstrong-qwen3.6-sub8b`: `1,519 B` (`.gitattributes` only, `private=True`, `sha=60b72f9a4a221393e5e2006f25715559c64de4a`, `0` weights uploaded)
  - Total documented HF storage: **`91.7127 GB` / `100.0 GB`** (`8.2873 GB` headroom).

---

## 5. Open Decisions / Next Scientific Directions (No Active Queued Tasks)

With `60/60` audit issues closed, `0` `PENDING` tasks, and `0` active pods, **no further unattended cloud spend is authorized or queued**. Any future campaign requires explicit user authorization and should focus on the single remaining scientific bottleneck:
1. **Crossing `S4` (`H_test PPL <= 19.22`) at `< 8.0B` / `<= 5.50 GB`:** Wave `16C` jumped from `236.25 -> 28.605` (`-87.9%`), leaving a `1.49x` gap above `19.22`. Promising levers before unsealing `VAULT_V2-B` include AWQ/GPTQ activation-aware `INT4` quantization calibration (instead of naive RTN packing), larger `ShLoRA` / layer-norm / router-logit teacher-KL recovery budgets on `chap_1969 + wake`, and higher-retention expert selection (`L=512` `REAP`/OMP-MoE instead of `L=64` locked mask, where `1,190` experts differed).
2. **Non-Null Multi-Gen Self-Distillation Signal:** Once `Gen-0` clears `S4` (avoiding `240/240` `Select` truncations) and runs in a `bwrap`-capable environment (to unlock code `ROSD` traces rather than excluding `16` code items), `delta_self_distill.py` (`443L`, already verified for air-gap, base-shard invariance, and `obs_max_abs_grad=0.0`) can be re-evaluated for statistically significant (`p < 0.05`) `Gen-0 -> Gen-N` accuracy lift.
3. **Minor Housekeeping Option:** Updating `README.md` (and `test_issue_7_5_7_6_accurate_specs_and_vllm_deleted` if desired) to reflect `v1.1.4` closure rather than `v1.1.1` / `PENDING_GPU` phrasing.
