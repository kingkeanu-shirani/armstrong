# Project Armstrong `v1.1.1` — Audit Gap Closure & Corrected Forensic Report

- **Supersedes:** `v1.1.0-audit` (`6c448f0`), where an independent second audit confirmed only `8/60` issues (`1.2`, `2.1`, `2.2`, `4.1`, `5.3`, `7.1`, `7.6`, `7.10`) as fully closed.
- **Baseline Commit:** `df11903` (`v1.0.9`); `v1.1.0-audit` commit `6c448f0` (tagged `pre-cleanup-v110`).
- **Branch:** `fix/audit-gaps-v111` (Step 3 merge-repair paused on `wip/v111a-merge-repair`).
- **Additional Cloud Spend (`v1.1.1`):** **`$0.00`** (zero RunPod pods launched, zero Hugging Face pushes; `VAULT_V2-B` remains sealed and untouched).
- **Pre-Registration Amendment:** Dated `2026-12-27` amendment committed to `docs/PREREGISTRATION.md` (`8a6371b`) strictly BEFORE decrypting any saved `VAULT_V2-A` transcript for regrading, referencing frozen Ring-0 grader commit `f522cda`.
- **Outcome:** `STOPPED_BY_RULE_S4` on Phase 6B Stage 1 `<8.0B` `Gen-0` remains in force; **S2 (`seed=20261227`) STILL PASSES** after regrading `VAULT_V2-A` with the frozen `v1.1.1` Ring-0 grader (`s2_changed_vs_v110 = False`).

---

## 1. Mandatory Factual Corrections to the `v1.1.0-audit` Record (Step 6.2 & 6.3)

The following errors in the prior `v1.1.0-audit` (`6c448f0`) report are explicitly corrected here:

1. **Detector and brain modules were ON by default, not OFF:** In `6c448f0`, `enable_brain_layout_4`, `enable_late_layer_prefill_skip`, and `AccGhostMonitor` construction were enabled by default (nothing read `acc_ghost_enabled`). In `v1.1.1`, `acc_ghost_enabled=False`, `enable_brain_layout_4=False`, and `enable_late_layer_prefill_skip=False` are enforced across `config.py`, both YAML files, `thalamus_gate.py`, `orchestrator.py`, `live_decoder.py`, and `cli.py`.
2. **REAP was not the default:** In `6c448f0`, `config.py`, YAMLs, and `scripts/02` still defaulted to contrastive CHAP (`lambda_trivia=1.15`, `lambda_arith=1.25`) and expected nonexistent `D_reason.jsonl`/`D_trivia.jsonl`/`D_arith.jsonl` with a `text` field. In `v1.1.1`, non-contrastive REAP with the `85/38/75` schedule is the real default, contrastive CHAP requires an explicit opt-in flag, and `scripts/02` reads `data/clean_v110/chap_1969.jsonl` and its `prompt` field.
3. **`23.03` is the laminar REAP score; global REAP scored `32.44`:** Prior prose conflated laminar `85/38/75` REAP (`23.03` in the original `H_select` run; `22.14` in the clean `v1.1.1` pass) with global REAP (`32.44`).
4. **The contrastive arm (`51.99`) was not a fair test:** The `v1.1.0` contrastive CHAP arm counted math items in BOTH the kept reasoning split and the subtracted arithmetic split, so `51.99` is not a fair test of contrastive CHAP.
5. **The winner's `45.832 GB` size is calculated, and no saved file supports `1.24e-3` logit match:** The `clean_laminar_85_38_75_6092` winner was evaluated via runtime masking and was never exported to disk; its `45.832 GB` / `22.895B` size is calculated by parameter equivalence to the legacy Brodmann header count, and no saved artifact supports the previously cited `1.24e-3` FP32 logit-match claim.
6. **`DemoPSD` was never tagged `random_mini` in `6c448f0`:** That retired module (`disagreement_opd.py`) has now been deleted.
7. **`"H_select 34.16"` was actually an `H_test` figure:** The previously reported `34.16` figure came from `H_test`, not `H_select`.
8. **Code was moved, not reduced in `v1.1.0` (`65,830 -> 68,750` lines):** In `6c448f0`, modules were moved into `experimental/` while total `src/armstrong` lines grew from `65,830` (`df11903`) to `68,750` (`src+scripts`: `96,084 -> 103,846`). In `v1.1.1`, both `experimental/` folders, 28 retired scripts, and 37 unreachable modules were permanently deleted, reducing `src/armstrong` to **`28,066` lines** (`-37,764` vs `df11903`) and `src/armstrong + scripts` to **`36,374` lines** (`-59,710` / `-62.1%` vs `df11903`).
9. **CPU and GPU perplexities are not directly comparable:** Local CPU `H_select` streams (`L=64/256`) and GPU `H_test` runs (`L=512`, different token counts and averaging) use different text lengths and averaging, so CPU and GPU perplexities must never be compared directly.
10. **The `Gen-0` cold reload used two unsigned scripts that were not kept:** Those ad-hoc pod helper scripts were neither signed nor committed.
11. **One 8:1 merge recipe failed, which does not prove all 8:1 merging fails:** The Phase 6B Stage 1 collapse (`H_test` PPL `236.25`) demonstrates that that specific `REAM mr=0.75` + `INT4` recipe failed S4, not a general impossibility theorem for all 8:1 merging.
12. **`0/56` was NOT a tool-call test:** No prompt in that 56-item evaluation offered a tool. It has been renamed in `scripts/35_phase6b_sub8b_gen0.py` to `evaluate_template_disjoint_closed_book_math` (`closed_book_math_eval`).
13. **No open-book result exists (`2.5`, `2.6`):** No open-book RAG evaluation has been run on real weights, and the 5,500-passage retrieval corpus is unused. All comparable multi-arm evaluators enforce uniform `apply_chat_template` and equal `max_new_tokens` across every arm (`validate_comparable_arm_eval_protocol`).
14. **No self-improvement loop exists (`4.10`, `6.4`):** Both issues remain **`OPEN`**. Retired synthetic self-play / Meta-RSI runners were deleted and no replacement loop was written.

---

## 2. Step 2 Regrade of Saved `VAULT_V2-A` Transcripts (`n=320`, `$0.00`, Zero New Generations)

> [!WARNING]
> **Prior `v1.1.0` `VAULT_V2-A` numbers (`32.5%`, `28.75%`, `9.06%`, and `"88.46% retention"`) are UNRELIABLE** due to grader defects (Markdown/math stripping, multi-block code extraction, `128 KiB` CLI `ARG_MAX` limit, `4s` timeout, missing sentinel check, and Python 3.11 vs BigCodeBench Python 3.10 runtime). They are shown below solely for side-by-side audit comparison against the frozen `v1.1.1` Ring-0 grader (`f522cda`, validated at `100%` Math `60/60`, `100%` Fact `60/60`, `99.39%` HumanEval+ `163/164`, `100%` MBPP+ `378/378`, `99.65%` BigCodeBench `1,131/1,135` inside `bwrap` with `0/150` wrong-answer false positives).

- **Pre-Transcript `GRADER_ERROR` Exclusions:** `0 / 320` items excluded (`fact=0`, `code=0`, `math=0`) via metadata/reference-only `decide_item_grader_exclusion` run strictly before decrypting any transcript.
- **S2 Status (`B=10,000`, `seed=20261227`):** **UNCHANGED — S2 STILL PASSES (`s2_passed = True`, `s2_changed_vs_v110 = False`).**
  - `VAULT_V2-A` Accuracy `iii_winner - iv_random_4101`: **`+22.50 pp`** (unstratified 95% CI `[+17.19 pp, +27.50 pp]`, domain-stratified 95% CI `[+18.13 pp, +26.88 pp]`, McNemar `n10=79, n01=7, p=1.52e-16`).
  - `H_test` NLL `random_mean_3seeds - clean_laminar_85_38_75_6092`: **`+0.163866`**, 95% CI `[+0.143676, +0.185072]`.
- **Source Artifact:** `artifacts/provenance/vault_v2a_regrade_v111_summary.json` (aggregate-only; zero vault content persisted).

| Arm | Domain | `n` | OLD `v1.1.0` *(Unreliable)* | NEW `v1.1.1` (Frozen Grader) | Δ (NEW − OLD) | Truncated (`token_cap=1024`) | Retention vs Parent (NEW) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`i_parent` (`35.952B`)** | **Overall** | **320** | *104 (32.50%)* | **124 (38.75%)** | **+6.25 pp** | **63 (19.69%)** | `100.00%` |
| | `fact` | 105 | *14 (13.33%)* | **15 (14.29%)** | +0.95 pp | 5 (4.76%) | `100.00%` |
| | `code` | 105 | *26 (24.76%)* | **39 (37.14%)** | +12.38 pp | 25 (23.81%) | `100.00%` |
| | `math` | 110 | *64 (58.18%)* | **70 (63.64%)** | +5.45 pp | 33 (30.00%) | `100.00%` |
| **`iii_winner` (`6,092E` REAP `85/38/75`)** | **Overall** | **320** | *92 (28.75%)* | **108 (33.75%)** | **+5.00 pp** | **57 (17.81%)** | **`87.10%`** *(old: 88.46%)* |
| | `fact` | 105 | *2 (1.90%)* | **3 (2.86%)** | +0.95 pp | 13 (12.38%) | **`20.00%`** *(fact collapse!)* |
| | `code` | 105 | *19 (18.10%)* | **29 (27.62%)** | +9.52 pp | 18 (17.14%) | **`74.36%`** |
| | `math` | 110 | *71 (64.55%)* | **76 (69.09%)** | +4.55 pp | 26 (23.64%) | **`108.57%`** |
| **`iv_random_4101` (`6,092E` Random)** | **Overall** | **320** | *29 (9.06%)* | **36 (11.25%)** | **+2.19 pp** | **90 (28.13%)** | `29.03%` |
| | `fact` | 105 | *3 (2.86%)* | **3 (2.86%)** | 0.00 pp | 11 (10.48%) | `20.00%` |
| | `code` | 105 | *9 (8.57%)* | **14 (13.33%)** | +4.76 pp | 31 (29.52%) | `35.90%` |
| | `math` | 110 | *17 (15.45%)* | **19 (17.27%)** | +1.82 pp | 48 (43.64%) | `27.14%` |

- **Domain Divergence Warning:** Overall retention (`87.10%`) masks sharp domain divergence: `fact` accuracy collapsed from `15/105 (14.29%)` to `3/105 (2.86%)` (`20.00%` retention, indistinguishable from random `3/105`), `code` fell from `39/105 (37.14%)` to `29/105 (27.62%)` (`74.36%` retention), while `math` rose from `70/110 (63.64%)` to `76/110 (69.09%)` (`108.57%` retention).
- **Legacy `Brodmann` (`3.1`):** Legacy contrastive Brodmann `VAULT_V2-A` accuracy was never run on GPU and remains **`PENDING_GPU`** (projected `~$1.10`).

---

## 3. Step 4 Real 40-Layer CPU Pruning, Bootstrap, ViT & MTP Evidence (`EXPLORATORY`, `real_weights_cpu`)

Executed in ONE single 40-layer pass on `~/armstrong_recovery/models/Qwen3.6-35B-A3B` (`scripts/33_run_real_layer_major_hselect_audit.py --bootstrap-iters 200`, `3.73 GiB` peak RSS << `15 GB`, `2,084.15s`, `$0.00`). Locked winner `clean_laminar_85_38_75_6092_mask.json` stays untouched; all new masks/controls are marked **`EXPLORATORY`** (`artifacts/provenance/step4_exploratory_pruning_v111_summary.json`).

### 3.1 Schedule Ablation (Fixed Winner `chap_scores`) & Winner-Matched Random Controls (`3.4`, `3.5`)
Evaluated on identical `H_select` (`n=256`, `15,201` tokens, CPU FP32; not directly comparable to GPU `H_test`):

| Arm (`6,092E` except Parent) | `H_select` Mean NLL | `H_select` PPL | `H_select` KL vs Parent | Notes |
|---|---:|---:|---:|---|
| **`parent_35p95b`** (`10,240E`) | `2.943908` | **`18.9899`** | `0.000000` | Unpruned `35.952B` control |
| **`locked_winner_85_38_75_6092`** | `3.097257` | **`22.1371`** | `0.263708` | Official locked winner (`85/38/75`) |
| **`near_flat_6092`** (`EXPLORATORY`, same `chap_scores`) | `3.151359` | **`23.3678`** | `0.288378` | Near-flat schedule (`+1.23` PPL worse than `85/38/75`) |
| **`schedule_55_63_58_6092`** (`EXPLORATORY`, same `chap_scores`) | `3.155771` | **`23.4711`** | `0.294255` | `55/63/58` schedule (`+1.33` PPL worse than `85/38/75`) |
| **`random_matched_winner_4102`** (`EXPLORATORY`) | `3.211087` | **`24.8060`** | `0.510018` | Winner per-layer counts, seed `4102` |
| **`random_matched_winner_4101`** (`EXPLORATORY`) | `3.285289` | **`26.7167`** | `0.514350` | Winner per-layer counts, seed `4101` |
| **`random_matched_winner_4103`** (`EXPLORATORY`) | `3.358310` | **`28.7406`** | `0.566653` | Winner per-layer counts, seed `4103` |

*(Replaces the old mismatched-arm random numbers `37.66–42.67`.)*

### 3.2 True Item-Resampling Bootstrap (`3.6`) & Profiling Length/Modality Audit (`3.7`)
- **Withdrawn `0.981` stability score:** Produced by adding random Gaussian noise to one static score table (withdrawn in `historical_truth_reset.json`).
- **True Item-Level Bootstrap (`n=477` items, `200` resamples with replacement, `seed=1969`):**
  - Jaccard vs full `L=512` mask: **`0.9228 ± 0.0078`** (`95% CI [0.9052, 0.9358]`).
  - Pairwise bootstrap Jaccard: **`0.8960`** (`95% CI [0.8791, 0.9116]`, min `0.8699`).
- **Truncation & Modality Disclosure (`3.7`):**
  - The locked mask profiled `477` of `2,400` `chap_1969.jsonl` items truncated to `64` tokens (`27,239` of `461,563` total tokens in `chap_1969.jsonl`; `131,569` untruncated tokens in those 477 items). The `"image_text"` domain (`53` items) contains **no real images** (text only).
  - Profiling all 477 items up to `512` tokens (`86,426` tokens) changes `1,190` experts vs the locked `L=64` mask (`overall Jaccard = 0.8220`, `5,497` shared / `6,687` union; early `0–11`: `0.8993`, mid `12–31`: `0.7055`, late `32–39`: `0.8552`).

### 3.3 Real RGB Images Through `0.447B` ViT & Real 40-Layer Hidden-State `0.845B` MTP (`3.8`)
- **Withdrawn `2.257863` MTP KL:** Measured on non-real/synthetic hidden states; removed.
- **ViT (`333/333` keys loaded):** 3 real rendered RGB images (`checkerboard_rgb`, `gradient_rgb`, `geometric_disc_rgb` — NOT random noise): finite `[16, 1152]` outputs, repeatability `max_abs_diff = 0.0`, image dependence verified (`pairwise cosine = 0.7397–0.8845`, `pairwise L2 = 8,615–16,838`).
- **MTP (`19/19` keys loaded, `embed_then_hidden`, real 40-layer post-norm hidden states, `32` seqs / `1,877` positions):**
  - `parent_35p95b`: `top1_agreement_vs_main = 62.97%`, `mean_kl_vs_main = 0.6749`, 2nd-token PPL **`35.4838`** (`NLL = 3.5691`).
  - `locked_winner_85_38_75_6092`: `top1_agreement_vs_main = 63.56%`, `mean_kl_vs_main = 0.7036`, 2nd-token PPL **`38.8058`** (`NLL = 3.6586`).

---

## 4. Codebase Cleanup & Line-Count Ledger (`7.8`, `artifacts/provenance/feature_freeze_line_ledger.json`)

| Snapshot | `src/armstrong` (`.py` files / lines) | `experimental/` lines | `scripts/` (`.py` files / lines) | Total `src + scripts` |
|---|---:|---:|---:|---:|
| **`df11903` (`v1.0.9` baseline)** | `78` / `65,830` | `0` | `30` / `30,254` | **`96,084`** |
| **`6c448f0` (`v1.1.0-audit` — moved, not deleted)** | `83` / `68,750` | `21,569` | `35` / `35,096` | **`103,846`** |
| **`fix/audit-gaps-v111` (`v1.1.1` — actually deleted)** | **`46` / `28,066`** | **`0`** | **`10` / `8,308`** | **`36,374`** (`-59,710` / `-62.1%` vs `df11903`) |

---

## 5. Independent Reviewer Closure Summary (`v1.1.1`)

Independently audited from a fresh read-only `/tmp` clone of code commit `9a52a3238fe826cd92a599e98d17413c2c6d68d1` by a separate reviewer agent (`60/60` raw evidence logs saved under `~/.local/share/armstrong_reviews/evidence/<id>/verify.log`, `57/57` throwaway-copy defect-reintroduction mutation tests caught with `returncode != 0`, clean-clone gate `109 passed, 2 skipped [UNTESTED_NO_CUDA], 2 subtests passed, 0 failed`, Ring-0 SHA-256 verified, Ring-1 AST firewall `0` violations). Full row-by-row ledger mirrored in `docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md` and `artifacts/audit_overhaul_v110/TECHNICAL_ISSUES_CLOSURE_LEDGER.md`.

- **`OPEN` (`2 / 60`):** `4.10`, `6.4` — No target-scale self-improvement / `Gen-0 -> Gen-N` RSI loop exists.
- **`PENDING_GPU` (`11 / 60`):**
  - `1.1`, `1.3`, `1.4`, `1.6`, `1.7`, `1.8`, `1.9`, `2.9`, `2.10` — All local detector default-off, fail-closed threshold/quorum/router-hash, repeat-fire suppression, 3-way disjoint S1 shootout, and transcript-schema checks pass (including throwaway mutation tests), but the detector shootout has never run on real GPU errors.
  - `3.1` — `VAULT_V2-A` (`n=320`) regraded for parent, winner, and random `4101`, but legacy `Brodmann` `VAULT_V2-A` accuracy has never run on GPU.
  - `7.4` — Local `~/armstrong_recovery` discovery, real-weight CPU tests, and CPU `grouped_mm` parity pass, but CUDA `grouped_mm` parity tests remain `UNTESTED_NO_CUDA`.
- **`CLOSED` (`47 / 60`):**
  - **`CLOSED_VERIFIED` (`33`):** `1.2`, `2.1`, `2.2`, `2.3`, `2.4`, `2.5`, `2.6`, `2.7`, `2.8`, `3.2`, `3.4`, `3.5`, `3.6`, `3.7`, `3.8`, `4.1`, `4.2`, `4.7`, `4.9`, `5.2`, `5.7`, `6.1`, `6.2`, `6.3`, `6.5`, `7.1`, `7.2`, `7.3`, `7.5`, `7.7`, `7.8`, `7.9`, `7.10`.
  - **`CLOSED_NEGATIVE_RESULT` (`1`):** `5.3` (5-step real GPU merge/pack progression on `6.636B` `Gen-0` collapsed to `H_test` PPL `236.2473` and fired S4).
  - **`CLAIM_WITHDRAWN` (`13`):** `1.5`, `3.3`, `4.3`, `4.4`, `4.5`, `4.6`, `4.8`, `5.1`, `5.4`, `5.5`, `5.6`, `5.8`, `7.6`.
- **Sign-Off Artifact:** `/home/keanu/.local/share/armstrong_reviews/final_v111_audit_signoff.json` (immutable sign-off naming the final commit SHA; verdicts file `/home/keanu/.local/share/armstrong_reviews/verdicts_9a52a3238fe826cd92a599e98d17413c2c6d68d1.jsonl`).

---

## 6. Historical Cloud Spend & Pending GPU Cost Estimates (`$0.00` Spent in `v1.1.1`)

- **Historical Cloud Spend:** `>= $3.21` (pre-`v1.1.0`) + `$9.7814` (`v1.1.0` Phase 6 A100 pod `dpxt4fh36jjbhr`, deleted cleanly) + **`$0.00`** (`v1.1.1`).
- **Pending GPU Work (User Authorization Required Before Any Spend):**
  1. **Detector Shootout (`1.1, 1.3, 1.4, 1.6–1.9, 2.9, 2.10`):** Projected `~$3.70` per arm (`~$7.40` for winner + parent arms on 1x A100-80GB @ `$2.19/hr`; never run).
  2. **Legacy `Brodmann` `VAULT_V2-A` Accuracy Run (`3.1`):** Projected `~$1.10` (`~30 min` @ `$2.19/hr`, `n=320`, `BS=8`).
  3. **CUDA `grouped_mm` Parity Gate (`7.4`):** `< $0.10` (`< 2 min` on any CUDA GPU alongside the same pod).
