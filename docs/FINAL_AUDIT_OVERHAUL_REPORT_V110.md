# Project Armstrong `v1.1.0-audit` — Final Forensic Remediation & Real-Weight Scientific Overhaul Report

- **Outcome:** `STOPPED_BY_RULE_S4` (Pre-registered stopping rule S4 fired cleanly on real cold-reloaded `< 8.0B` `Gen-0` 40-layer weights)
- **Baseline Commit:** `df11903` (`v1.0.9`)
- **Reviewer-Signed Code Commit:** `b0a3865e1a368507eec64504effa114f57f33bcd` (Phase 6A executed on signed `6a80ecfaf296ab811fae4cf566504e7d983d86df`, Phase 6B Stage 1 on signed `ffe0d40324a2ab75b0a738bb6a8cccc3430f3155`)
- **Independent Reviewer Sign-Off:** `~/.local/share/armstrong_reviews/final_phase6_audit_signoff.json` (`46 CLOSED_VERIFIED`, `3 CLOSED_NEGATIVE_RESULT`, `3 CLAIM_WITHDRAWN`, `8 OPEN`, `0 REOPENED` across all 60 canonical issues `1.1–7.10`)
- **Verification Gates:**
  - Local unsharded `pytest -v`: **`374 passed, 2 skipped [UNTESTED_NO_CUDA], 25 subtests passed, 0 failed`** (`1230.09s`)
  - Live A100-SXM4-80GB `pytest -m gpu`: **`2 passed, 0 failed, UNTESTED_NO_CUDA=0`** (`5.97s`, `torch 2.10.0+cu128`)
  - Clean-clone CI (`scripts/verify_clean_clone.sh`): **ALL GATES PASSED** (shell syntax, Ring-0 SHA-256 `OK`, `SECRET_SCAN_CLEAN`, Ring-1 AST firewall `0` violations, Feature Freeze default import isolation `OK`)
  - RunPod Active Pods: **`[]` (`0` active pods)** | Phase 6 Spend: **`$9.7814`** (`267.98 min` @ `$2.19/hr`, `$5.22` under `$15.00` S5 soft stop)

---

## Deliverable 1: 60-Issue Forensic Closure Summary (`1.1–7.10`, `OPEN` Listed First)

Full row-by-row ledger with regression test names, changed files, and reviewer verdicts is mirrored from `/home/keanu/.local/share/armstrong_reviews/verdicts.jsonl` in `docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md` and `artifacts/audit_overhaul_v110/TECHNICAL_ISSUES_CLOSURE_LEDGER.md`.

### Unresolved / `OPEN` Issues (8 / 60)

| ID | Sev | Reviewer Status | Reason `OPEN` (Raw Evidence) | Local Remediation Verified |
|---|---|---|---|---|
| `1.1` | `C` | `OPEN` | `NOT RUN (6A budget)`: `6a_detector_shootout` (`$3.70`) & `6a_live_decoder_20` (`$0.78`) exceeded `$9.00` 6A sub-budget after `i_parent` (`$8.22` spent + `$0.55` reserve). `AccGhostMonitor` disabled by default (`S1` defaulted fired). | Strict modality separation & post-`<obs>` refire block verified in unit tests. |
| `1.3` | `C` | `OPEN` | `NOT RUN (6A budget)`: real GPU detector calibration unrun (`phase6a_schedule_ledger.json`). | Uniform prompt wrapper across all 12 splits; `'Closed-book factual recall:'` stripped; `pooling='last'` banned. |
| `1.4` | `C` | `OPEN` | `NOT RUN (6A budget)`: real GPU `y_err` detector shootout unrun (`phase6a_schedule_ledger.json`). | 3-way `y_err` error-detection protocol verified locally. |
| `1.6` | `M` | `OPEN` | `NOT RUN (6A budget)`: real GPU deployed sequence-quorum evaluation unrun. | Multiplicity-controlled quorum & post-`<obs>` refire block verified locally. |
| `1.7` | `M` | `OPEN` | `NOT RUN (6A budget)`: real GPU 3-way `D_fit`/`D_tune_quorum`/`D_test` shootout unrun. | Disjoint `260/260/260` splits built & verified zero overlap. |
| `1.8` | `M` | `OPEN` | `NOT RUN (6A budget)`: real GPU uncertainty-baseline shootout (`token_entropy`, `1-max_prob`, `MTP-KL`, linear probe, prompt-only) unrun. | Single-pass shootout & S1 paired bootstrap gate verified locally. |
| `1.9` | `M` | `OPEN` | `NOT RUN (6A budget)`: real GPU threshold-file deployment unrun. | Fail-closed policy keys & `router_weights_sha256` verification enforced (`RuntimeError`). |
| `4.10` | `M` | `OPEN` | `STOPPED_BY_RULE_S4`: Phase 6B Stage 2 target-scale `<8.0B` RSI halted before launch when cold-reloaded `Gen-0` collapsed (`H_test` PPL `236.25 > 19.22`). | `DemoPSD` tagged `random_mini`; delta-only cold-reload RSI loop verified locally. |

### Closed Issues (52 / 60)

- **`CLOSED_NEGATIVE_RESULT` (3):**
  - `3.2`: Contrastive CHAP (`H_select` PPL `34.16` / legacy Brodmann `H_test` `34.60`) loses to unnormalized REAP (`H_select` `23.03` / GPU `H_test` `15.81`) and even loses to random `6,092E` controls (`17.78–20.32`). Unnormalized REAP promoted to default; contrastive CHAP demoted to explicit legacy flag.
  - `5.1`: Non-existent `6.145B / 2.27 GiB` (`5.85B / 2.22 GiB`) tautology deleted. Real `6.636B / 5.324 GB` safetensors (`5.347 GB` dir, `0.892 GB` separate BF16 delta shard) `Gen-0` exported, header-audited (`verify_exported_checkpoint_physical_budget` PASSED), and cold-reloaded after parent purge, but collapsed to `H_test` PPL `236.25 > 19.22` (`0/56` tool calls) -> `STOPPED_BY_RULE_S4`.
  - `5.3`: Full 5-step real 40-layer compression progression measured on GPU (`H_select` PPL: `13.562` parent -> `16.301` pruned -> `281.973` REAM 8:1 merge -> `269.345` packed no deltas -> `231.753` packed + EoRA BF16 deltas; cold-reloaded `H_test` PPL `236.25`, `tool_call_eval` `0/56`, `MTP` `56.58%` 2nd-token acceptance). Proves 8:1 expert merging causes collapse while rank-13 EoRA recovers `-37.6` PPL / `-0.20` KL.
- **`CLAIM_WITHDRAWN` (3):** `5.2` (878M unimplemented ViT/MTP cuts withdrawn), `5.6` (`4.19/3.97 GiB` "22B" claims assuming unperformed 42% cut withdrawn; unpruned `5.90/5.58 GiB` tagged `projection`), `7.6` (unverified `RTX 5090 262K`, cluster `veRL`/EP, and `vLLM` serving withdrawn; `vllm_plugin.py` quarantined to `experimental/`).
- **`CLOSED_VERIFIED` (46):** `1.2`, `1.5`, `2.1`, `2.2`, `2.3`, `2.4`, `2.5`, `2.6`, `2.7`, `2.8`, `2.9`, `2.10`, `3.1`, `3.3`, `3.4`, `3.5`, `3.6`, `3.7`, `3.8`, `4.1`, `4.2`, `4.3`, `4.4`, `4.5`, `4.6`, `4.7`, `4.8`, `4.9`, `5.4`, `5.5`, `5.7`, `5.8`, `6.1`, `6.2`, `6.3`, `6.4`, `6.5`, `7.1`, `7.2`, `7.3`, `7.4`, `7.5`, `7.7`, `7.8`, `7.9`, `7.10`.

---

## Deliverable 2: Real-Weight Scientific Comparison Table (`real_weights_gpu`, A100-SXM4-80GB)

All `H_test` (`n=256`, `37,493` tokens) and `VAULT_V2-A` (`n=320`, `enable_thinking=False`, `max_new_tokens=1024`, model-tokens-only grading, `0.0%` abstention) metrics independently recomputed from raw downloaded JSONLs and reviewer-decrypted `.enc` transcripts.

| Arm / Model | Evidence Class | Header Params | Physical Size | `H_test` PPL (`n=256`) | `H_test` KL vs Parent | `VAULT_V2-A` Acc (`n=320`) | `VAULT_V2-A` Domain (Math / Code / Fact) | Paired McNemar / 95% CI | Tool-Call (`n=56`) | Real MTP 2nd-Tok Acc | Peak VRAM (GiB) | Model-Only `tok/s` |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|
| **`Qwen/Qwen3.6-35B-A3B` Parent** | `real_weights_gpu` | `35.952B` | `71.904 GB` (`66.97 GiB`) | **`12.8121`** | `0.0000` | **`32.50%`** (`104/320`) | `58.18% / 24.76% / 13.33%` | Reference arm | `NOT RUN (6A budget)` | — | `69.21` | `48.28` (`BS=8`) |
| **Clean REAP Laminar `85/38/75` (`6,092E`, Winner)** | `real_weights_gpu` | `22.916B`* (`22.895B` + `21M` ghost) | `45.832 GB` (`42.68 GiB`) | **`15.8117`** (`1.234x`) | `0.3065` | **`28.75%`** (`92/320`, **`88.46%`** parent ret.) | `64.55% / 18.10% / 1.90%` | vs Random: **`+19.69 pp`** CI `[+15.00, +24.38]`, `n10=67, n01=4, p=8.74e-16`; vs Parent: `-3.75 pp` CI `[-7.19, -0.31]`, `n10=11, n01=23, p=0.0576` | `NOT RUN (6A budget)` | — | `69.21` (runtime mask) | `44.41` (`BS=8`) |
| **Random `6,092E` Control (s4101 / s4102 / s4103)** | `real_weights_gpu` | `22.916B`* | `45.832 GB` | `18.4576` / `17.7759` / `20.3234` | `0.5533` / `0.5650` / `0.6134` | `9.06%` (`29/320`, s4101) | `15.45% / 8.57% / 2.86%` | vs Parent: `-23.44 pp` CI `[-28.44, -18.75]`, `n10=3, n01=78, p=7.33e-20` | `NOT RUN (6A budget)` | — | `69.21` (runtime mask) | `42.07` (`BS=8`) |
| **Legacy Contrastive CHAP Brodmann (`6,092E`)** | `real_weights_gpu` | `22.916B` (`22.895B` + `21M` ghost) | `45.832 GB` (`42.68 GiB`) | `34.5989` (worse than random) | `1.1725` | `NOT RUN (6A budget)` | — | `H_test` NLL vs Winner: `+0.5966` CI `[+0.5293, +0.6640]` worse | `NOT RUN (6A budget)` | — | `69.21` | — |
| **Legacy `Uniform128` (`5,120E`, `-3.06B` capacity gap)** | `real_weights_gpu` | `19.856B` (`19.835B` + `21M` ghost) | `39.712 GB` (`36.99 GiB`) | `51.8443` | `1.5734` | `NOT RUN (H_test only)` | — | `-3.06B` capacity gap vs `6,092E` arms | `NOT RUN` | — | `69.21` | — |
| **Armstrong `<8.0B` `Gen-0` (Cold-Reloaded)** | `real_weights_gpu` | **`6.636B`** (`<8.0B`, `0.446B` BF16 deltas) | **`5.324 GB`** safetensors (`5.347 GB` dir, `0.892 GB` delta shard) | **`236.2473`** (`18.44x`, **S4 FIRED**) | `H_select`: `3.1365` | `VAULT_V2-B`: `NOT RUN (S4)` | `H_select` 5-step: `13.56->16.30->281.97->269.34->231.75` | **S4 FIRED (`236.25 > 19.22`)** | **`0.0%`** (`0/56`) | **`56.58%`** (`embed_then_hidden` vs `0.69%` swapped, `MTP-KL=0.6568`, `n=3,335` pos; `ViT [16,1152]` finite) | `47.49` (`40.25` base reload) | `272.93` (`BS=16`) |
| **Armstrong `<8.0B` `Gen-N`** | — | `NOT RUN (S4)` | — | `NOT RUN (S4)` | — | `VAULT_V2-B`: `NOT RUN (S4)` | — | — | `NOT RUN (S4)` | — | — | — |
| **Stock 4-bit `NF4` `Qwen/Qwen3.5-4B`** | — | `NOT RUN (S4)` | — | `NOT RUN (S4)` | — | `VAULT_V2-B`: `NOT RUN (S4)` | — | — | `NOT RUN (S4)` | — | — | — |

*\*Runtime-masked arms match physical `22.895B` (`22.916B` with ghost routers) logits verified in FP32 (`max_abs_logit_diff <= 1.24e-3`, `top1_agreement = 1.0000`). Detector shootout (`AccGhostMonitor` vs `token_entropy` / `1-max_prob` / `MTP-KL` / linear probe / prompt-only) was `NOT RUN (6A budget)`; `AccGhostMonitor` remains disabled by default.*

---

## Deliverable 3: Killed / Quarantined Mechanisms & Line-Count Ledger (`Feature Freeze 7.8`)

| Metric | Baseline (`df11903`) | Post-Overhaul (`b0a3865`) | Delta |
|---|---:|---:|---:|
| Default-imported production modules under `src/armstrong/` (excl. `experimental/`) | `78` | `63` | **`-15` modules** |
| Default-imported production lines under `src/armstrong/` (excl. `experimental/`) | `65,830` | `47,181` (`47,160` at Freeze audit) | **`-18,649` lines (`-28.33%`)** |
| Quarantined modules under `src/armstrong/experimental/` (excluded from default imports) | `0` (`0` lines) | `17` files (`17,106` lines) | Quarantined cleanly |

### Quarantined / Demoted / Disabled Mechanisms
1. **Quarantined to `src/armstrong/experimental/` (excluded from default imports, verified by CI):** `azr_self_play`, `case_dynamic_k`, `cognitive_grammar`, `connectome_3d`, `cortical_plasticity`, `ephemeral_ttt`, `experimental_discovery_lab`, `frontier_graph`, `frontier_rsi_hooks`, `matryoshka_slicing`, `prefrontal_world_model`, `recurrent_depth`, `tree_search`, `venn_abers_calibration`, `vllm_plugin`, `wildcard_mechanisms`.
2. **Demoted / Disabled by Evidence:**
   - **Contrastive CHAP (`3.2`):** Demoted to explicit legacy ablation flag after losing to unnormalized REAP on 40L `H_select` (`34.16` vs `23.03`) and GPU `H_test` (`34.60` vs `15.81`).
   - **`AccGhostMonitor` (`S1`):** Disabled by default (`acc_ghost_enabled_default=False`) because `6a_detector_shootout` was `NOT RUN (6A budget)` and earlier real `n=500` parent capture showed `calc AUROC=0.524, Youden J=0.0`.
   - **Prompt-regex abstention cheat (`5.5`), `<obs>` grading (`2.1`), 30% stem-overlap cheat lexicon (`2.3`), raw vocab token-ID calculator fallback (`2.6`), fabricated McNemar vectors (`4.3`), and `1.58-bit` ternary in primary `<8.0B` profile:** Permanently deleted / banned by AST firewall & regression tests.
   - **Aggressive 8:1 REAM expert merging (`6,092 -> 760` shared bases, `5.1/5.3/S4`):** Failed S4 (`H_test` PPL `236.25 > 19.22`, `0/56` tool calls); halted before `VAULT_V2-B` and self-distillation.
   - **Untested subcortical modules (`Titans`, `DentateGyrus`, `Amygdala`, `Astrocyte`, `rigid_skill_dag_lookup`):** Kept OFF by default (`NOT RUN`, not labeled negative results); `HippoRAG` renamed to `PersonalizedPageRankTripleStore`.

---

## Deliverable 4: Cloud Spend & Storage Receipt

- **Live RunPod Pods (`runpodctl pod list --all -o json`):** **`[]` (`0` active pods verified)**
- **Phase 6 Pod:** `dpxt4fh36jjbhr` (`1x NVIDIA A100-SXM4-80GB`, `US-MD-1`, `$2.19/hr`, `--container-disk-in-gb 180 --volume-in-gb 0`)
- **Runtime Window:** `2026-12-27T16:06:01Z` -> `2026-12-27T20:34:00Z` = **`267.98 minutes` (`4.4664 hours`)**
- **Exact Phase 6 Cloud Spend:** **`$9.7814`** (strictly below `$15.00` S5 soft stop and `$18.00` hard cap; secrets & vault shredded on pod prior to deletion)
- **Historical Pre-`v1.1.0` Cloud Spend:** `>= $3.21` (`~$2.93` `v0.7.0` H100 + `$0.2768` `2026-12-26` failed pods + unrecorded earlier Phase-2 CHAP surgery pod note)
- **Private HuggingFace Storage (`beyblado5`, `< 100.0 GB` decimal quota):**
  - `beyblado5/armstrong-18b-a3b-brodmann` (`private=true`, untouched): `45.8551 GB`
  - `beyblado5/armstrong-18b-a3b-brodmann-v070-rsi` (`private=true`, untouched, marked `DEPRECATED_DIVERGED_STAGE2` in code/docs): `45.8576 GB`
  - **Total Used:** **`91.7127 / 100.0 GB` decimal** (`8.2873 GB` free; collapsed S4-stopped `Gen-0` not uploaded, and fine-grained HF token also returned HTTP `403` on `repos/create`).

---

## Deliverable 5: Pre-Registered Stopping-Rule Audit (`S1–S5`, `docs/PREREGISTRATION.md`)

| Rule | Pre-Registered Criterion (`B=10,000`, `seed=20261227`) | Observed Statistic & 95% CI | Decision | Action Taken |
|---|---|---|---|---|
| **S1 (Detector)** | Primary `y_err` on arm `(iii)` `D_test` (`n>=250`): $\Delta_{\text{AUROC}} > 0$ AND $\Delta_{\text{AURC}} > 0$ AND $\text{FAR}_{\text{quorum}} \le 5\%$ | `NOT RUN (6A budget)` (`$8.22` spent after `i_parent`; `$3.70` projected exceeded `$9.00` 6A sub-budget) | **FIRED BY DEFAULT (Unevaluated)** | `AccGhostMonitor` disabled by default; pod & Phase 6B continued per S1 protocol; `1.1, 1.3–1.4, 1.6–1.9` remain `OPEN`. |
| **S2 (Pruning)** | Winner beats random `6,092E` on BOTH `H_test` NLL (`n=256`) AND `VAULT_V2-A` Acc (`n=320`) | $\Delta_{\text{NLL}} = +0.1639$, 95% CI **`[+0.1437, +0.1851]`**; $\Delta_{\text{Acc}} = +19.69\text{ pp}$, 95% CI **`[+15.00, +24.38]\text{ pp}`** (`n10=67, n01=4, p=8.74\times 10^{-16}`) | **PASSED** (`s2_fired=false`) | Authorized entry into Phase 6B Stage 1 `<8.0B` `Gen-0` build. |
| **S3 (Usefulness)** | Cold-reloaded `Gen-0` vs stock 4-bit `NF4` `Qwen/Qwen3.5-4B` on `VAULT_V2-B` (`n=640`) | `NOT RUN (STOPPED_BY_RULE_S4)` (`VAULT_V2-B` unopened) | **NOT EVALUATED (Blocked by S4)** | Halted before opening `VAULT_V2-B` or Stage 2 RSI. |
| **S4 (Quality Collapse)** | Cold-reloaded `Gen-0` `H_test` PPL $\le 1.50 \times \text{PPL}(\text{Parent}) = 19.2181$ | **`Gen-0 H_test PPL = 236.2473`** (`18.44x` parent `12.8121`; tool-call `0/56`) | **FIRED (`STOPPED_BY_RULE_S4`)** | Halted before `VAULT_V2-B` & Stage 2 self-distillation; downloaded verified receipts and immediately deleted pod `dpxt4fh36jjbhr`. |
| **S5 (Budget Guard)** | Soft stop `$15.00` (Phase 6A `$9.00`, hard cap `$18.00`, 15-min `$0.5475` reserve) | Phase 6A stopped cleanly at `$8.22 <= $9.00`; total Phase 6 spend **`$9.7814 <= $15.00`** | **NOT FIRED** (6A sub-budget enforced cleanly) | Zero budget overrun; pod deleted cleanly (`[]`). |

- **Pre-Registration Amendments:** None (`0` amendments; all S2 and S4 primary estimates follow locked `docs/PREREGISTRATION.md` verbatim).
