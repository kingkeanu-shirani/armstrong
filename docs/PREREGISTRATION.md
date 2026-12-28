# Project Armstrong `v1.1.0-audit` — Pre-Registered Statistical Analysis & Stopping Rules

- **Status:** LOCKED BEFORE PHASE 3 MEASUREMENTS (`2026-12-27`, `v1.1.0a0`).
- **Amendment Rule:** Any modification to estimators, seeds, sample sizes, sign conventions, or thresholds after locking requires a dated amendment section appended to this file and marks affected results `EXPLORATORY`.
- **Bootstrap Engine:** Stratified paired bootstrap with `B = 10,000` resamples, deterministic PRNG `seed = 20261227`, percentile 95% two-sided confidence interval `[q_0.025, q_0.975]`.
- **Evidence Class Enforcement:** Every reported metric carries exactly one `evidence_class` in `{"random_mini", "real_weights_cpu", "real_weights_gpu", "projection", "solver_or_simulation"}`. Only `real_weights_cpu` and `real_weights_gpu` may support claims about Armstrong's model.

---

## Pre-Registered Stopping Rules (`S1–S5`)

> **Execution Semantics:** When **S2, S3, S4, or S5** fires, write up the negative result plainly, download and SHA-256-verify all completed transcripts/logs, delete any active RunPod pod (`runpodctl pod list --all -o json == []`), and do not start blocked stages. **S1** does NOT stop the pod or Phase 6B: if S1 fires, disable `AccGhostMonitor` by default for the remainder of the run (never re-enabling it in Phase 6B) and withdraw the epistemic nociception claim, while continuing Phase 6A/6B.

### S1 — Epistemic Nociception Detector Gate (`AccGhostMonitor` vs Simple Baselines)
- **Single Pre-Registered Primary Test:**
  - **Target Label:** `y_err = 1` iff the model's closed-book generated answer (post-`</obs>`, post-`</think>`, `enable_thinking=False`, `max_new_tokens=1024`) is graded incorrect (`0` if correct).
  - **Primary Arm:** Phase 6A arm `(iii)` — Phase-4 `H_select`-locked winning clean `6,092`-expert mask.
  - **Every other `(label, arm)` pair** (including `y_excised_err`, parent arm `(i)`, or Brodmann arm `(ii)`) is pre-registered as `EXPLORATORY`.
- **Candidate Simple Baselines (All Computed in One Closed-Book Pass):**
  1. `token_entropy` (mean/max next-token Shannon entropy over generated tokens),
  2. `1 - max_softmax_prob` (max/mean `1 - max_v p(v)`),
  3. Real `MTP-KL` (`KL(p_main(t+1) || p_mtp(t+1))` from executed `0.845B` `mtp.*` head),
  4. Hidden-state linear probe (L2-regularized logistic regression fitted strictly on `D_fit` final-layer hidden states to predict `y_err`),
  5. Prompt-only classifier (bag-of-words + character/token length + punctuation counts, fitted strictly on `D_fit` `y_err`).
  - **`best_simple_baseline` Selection:** Strictly whichever of baselines 1–5 achieves the highest `AUROC` on held-out `D_tune_quorum` (`n >= 250`).
- **Evaluation Split & Power Requirement:**
  - Held-out `D_test` (`n >= 250`), requiring `>= 25` error items (`y_err = 1`) and `>= 25` correct items (`y_err = 0`). If either class has `< 25` items, report `UNDERPOWERED`, disable `AccGhostMonitor` by default, and withdraw the claim.
- **Sign Conventions & Thresholds (`B = 10,000` stratified paired bootstrap on `D_test`):**
  - $\Delta_{\text{AUROC}} = \text{AUROC}(\text{AccGhostMonitor}) - \text{AUROC}(\text{best\_simple\_baseline})$ (higher is better for Ghost).
  - $\Delta_{\text{AURC}} = \text{AURC}(\text{best\_simple\_baseline}) - \text{AURC}(\text{AccGhostMonitor})$ (lower AURC = lower selective risk, so positive $\Delta_{\text{AURC}}$ favors Ghost).
  - **Benign Reasoning False-Alarm Rate ($\text{FAR}_{\text{quorum}}$):** Using the deployed sequence quorum frozen on `D_tune_quorum`, compute offline from per-step per-layer ghost-mass captures (valid up to first firing) the fraction of **correctly answered math, code, and ARC items in `D_test`** on which the quorum fires.
- **Stopping Criterion (S1 Fires If ANY Condition Holds):**
  1. Lower bound of 95% paired bootstrap CI of $\Delta_{\text{AUROC}} \le 0$, OR
  2. Lower bound of 95% paired bootstrap CI of $\Delta_{\text{AURC}} \le 0$, OR
  3. $\text{FAR}_{\text{quorum}} > 0.05$ (`5%`) on correctly answered math, code, and ARC items in `D_test`.
- **Action When S1 Fires:** Disable `AccGhostMonitor` by default for the rest of the run (never re-enable in Phase 6B) and withdraw the epistemic nociception claim. Do **NOT** terminate the pod or block Phase 6B.

### S2 — Pruning Superiority Over Layer-Count-Matched Random Mask Control
- **Locked Before Phase 6A:** Winning clean `6,092`-expert mask SHA-256 and random-mask seeds (`3` seeds for `H_test` perplexity; `1` pre-registered primary seed for `VAULT_V2-A`) committed to `artifacts/provenance/phase6a_mask_lock.json` using ONLY `H_select` (never `H_test` or `VAULT_V2-A`).
- **Sign Conventions (`B = 10,000` paired bootstrap):**
  - Perplexity (`H_test`, `n >= 256` sequences): $\Delta_{\text{NLL}} = \text{NLL}(\text{random\_mean}) - \text{NLL}(\text{winning})$ (positive favors winning mask).
  - Accuracy (`VAULT_V2-A`, `n >= 300` items, `enable_thinking=False`, `max_new_tokens=1024`): $\Delta_{\text{Acc}} = \text{Acc}(\text{winning}) - \text{Acc}(\text{random})$ (positive favors winning mask).
- **Stopping Criterion:** S2 fires if EITHER the 95% paired bootstrap CI of $\Delta_{\text{NLL}}$ is NOT strictly above `0`, OR the 95% paired bootstrap CI of $\Delta_{\text{Acc}}$ is NOT strictly above `0` (or if `VAULT_V2-A` could not be fully evaluated for both arms within the Phase 6A `$9.00` sub-budget).
- **Action When S2 Fires:** Stop before Phase 6B, pull & SHA-256-verify all transcripts/logs, delete the RunPod pod (`runpodctl pod list --all -o json == []`), and record `STOPPED_BY_RULE_S2`.

### S3 — Compact `< 8.0B` `Gen-0` Usefulness vs Stock 4-Bit `NF4` `Qwen/Qwen3.5-4B`
- **Evaluation Split:** Sealed `VAULT_V2-B` (`n >= 600`, NO ARC items, `enable_thinking=False`, `max_new_tokens=1024`, model-tokens-only grading, abstention & false refusals separated).
- **Sign Convention (`B = 10,000` paired bootstrap):** $\Delta_{\text{Use}} = \text{Acc}(\text{Gen0}) - \text{Acc}(\text{Qwen3.5\_4B\_NF4})$.
- **Stopping Criterion:** S3 fires if the entire 95% paired bootstrap CI of $\Delta_{\text{Use}}$ is strictly below `0` (upper bound `< 0`).
- **Action When S3 Fires:** Stop before Phase 6B Stage 2 self-distillation, pull & verify all transcripts/logs, delete pod, record `STOPPED_BY_RULE_S3`.

### S4 — Quality Collapse Guard on `Gen-0`
- **Evaluation Split:** Held-out `H_test` (`n >= 256`), evaluated **exactly once** on the final exported `< 8.0B` `Gen-0` checkpoint (all intermediate build ablations use `H_select` exclusively).
- **Stopping Criterion:** S4 fires if $\text{PPL}_{H\_\text{test}}(\text{Gen0}) > 1.50 \times \text{PPL}_{H\_\text{test}}(\text{Parent}_{35.952\text{B}})$.
- **Action When S4 Fires:** Stop before Phase 6B Stage 2 self-distillation, pull & verify all transcripts/logs, delete pod, record `STOPPED_BY_RULE_S4`.

### S5 — Hard Budget & Teardown Guard
- **Limits:** Phase 6A sub-budget `<= $9.00`; cumulative Phase 6 soft stop `$15.00`; hard pod deadline (`stopAt` and detached in-pod `nohup` self-delete timer) = `($17.00 - phase6_spend_so_far) / actual_hourly_price`; absolute hard ceiling `<= $18.00`.
- **Stopping Criterion:** S5 fires when cumulative Phase 6 spend reaches `$15.00` OR remaining budget below `$15.00` cannot cover the projected cost of the next sub-stage (projected from measured GPU `tok/s`) plus a 15-minute save/download/teardown reserve.
- **Action When S5 Fires:** Pull & SHA-256-verify all completed artifacts/transcripts immediately, delete pod (`runpodctl pod list --all -o json == []`), record `STOPPED_BY_RULE_S5`.

---

## Pre-Registered Promotion Gate (`Gen-0 -> Gen-N`, Phase 6B Stage 2)
- Candidates are serialized to distinct `checkpoint_genk/` directories (`model-base-*.safetensors` byte-identical; only `model-deltas-*.safetensors` updated) and cold-reloaded into a fresh `CorticalSubstrate`.
- Exact per-item paired `(y_incumbent[i], y_genk[i])` evaluated on `Select (seed=2028, n >= 200)`: promote ONLY if exact one-sided McNemar binomial test passes $\alpha = 0.05$ with Holm-Bonferroni correction across all candidates tried AND `H_select` perplexity is non-degraded relative to BOTH incumbent and `Gen-0` (with immediate in-step abort + on-disk rollback if `H_select` perplexity rises `> 5%` above `Gen-0` or `approx_kl > 0.05`).
- If nothing is promoted, `Gen-N` is `Gen-0` and `VAULT_V2-B` is NOT re-run.

---

## Dated Amendment `2026-12-27` — Grader Remediation, `GRADER_ERROR` Exclusion Rule & S2 Seed Correction (Pre-Regrade)

- **Frozen Ring-0 Grader Commit:** `f522cda213678b5d6b1d5753d31da080dfc54569` (`src/armstrong/rsi/ring0_evaluator.py` SHA-256 `e6f705666d2303b1efb447ac68dc3a51b63a0950a9b456dc81a660fcdb5e8289`; resealed in `artifacts/ring0_sha256_manifest.json` and `artifacts/provenance/ring0_reseal_v111_step2.json`).
- **Scope & Timing:** Committed **before** decrypting or regrading any of the three saved `VAULT_V2-A` encrypted transcripts (`parent`, `winner`, `random_4101`). `VAULT_V2-B` remains completely sealed and untouched; no new completions are generated on `VAULT_V2-A`.
- **1. Unified Ring-0 Grader Fixes (`2.3`, `3.1`):**
  1. Final-answer extraction unwraps Markdown emphasis, backticks, display math (`$$...$$`, `\[...\]`), and `\boxed{...}` (`**FINAL_ANSWER:** 42`, `FINAL_ANSWER: **42**`, `$$42$$`, `\boxed{42}` all yield `42`).
  2. Multi-block code extraction selects the code block whose AST defines the required entry point (falling back to function/class-defining blocks) and accepts `python3` fences.
  3. Code unit tests are written to a temporary file (`$WORK/test_file.py`) inside a fresh per-item directory rather than passed as a single CLI argument (eliminating the 128 KiB `ARG_MAX` failure).
  4. Code passes only if the harness prints a random per-run sentinel token (popped from `os.environ` before candidate execution) after all tests succeed; `sys.exit(0)` and `os._exit(0)` cannot pass.
  5. BigCodeBench items execute in a dedicated pinned Python 3.10.22 environment (`ARMSTRONG_BCB_PY310_PYTHON`, 168 packages from BigCodeBench `requirements-eval.txt`, 70/70 top-level imports verified inside `bwrap`).
  6. All model code executes exclusively inside a `bwrap` sandbox hiding `/home`, `/mnt`, `/tmp`, `/run`, network (`--unshare-all`), and host environment secrets (`--clearenv`), with a 60 s wall-clock timeout, physical RSS watchdog (`4 GiB`), `RLIMIT_AS = 16 GiB`, single-threaded BLAS, and a strict AST-whitelisted SymPy math parser (zero `eval` / `sympy.sympify`, exact rational equality without float tolerance for distinct exact rationals). Split graders in `scripts/34` and `scripts/35` were removed in favor of this single shared Ring-0 grader.
- **2. Pre-Regrade Public Validation (`artifacts/provenance/grader_v111_public_validation.json`):**
  - Hand-formatted math (`n=60`): `60/60` (`100.0%`) reference pass, `0/60` (`0.0%`) matched wrong pass.
  - Hand-formatted fact (`n=60`): `60/60` (`100.0%`) reference pass, `0/60` (`0.0%`) matched wrong pass.
  - Public `HumanEval+` (`n=164`): `163/164` (`99.39%`) reference pass, `0/30` wrong pass (only failure is upstream `evalplus/humanevalplus` test typo in `HumanEval/32`: `_poly(*candidate(*inp), inp)`).
  - Public `MBPP+` (`n=378`): `378/378` (`100.0%`) reference pass, `0/30` wrong pass.
  - Public `BigCodeBench v0.1.4` (`n=1,140`): `1,131/1,135` (`99.65%`) non-excluded reference pass, `0/30` wrong pass. Offline/internet-dependent items excluded strictly from reference-solution sandbox telemetry: `BigCodeBench/101`, `BigCodeBench/314`, `BigCodeBench/590`, `BigCodeBench/1005`, `BigCodeBench/1012` (DNS resolution under `--unshare-all`), plus `BigCodeBench/176` (reverse DNS lookup of `8.8.4.4`; 3 remaining items `461`, `1040`, `1104` timed out at 60 s).
- **3. `GRADER_ERROR` Exclusion Protocol for `VAULT_V2-A` Regrade:**
  - Any `GRADER_ERROR` exclusion is decided **before** reading any model transcript, strictly from each vault item's metadata and reference solution via `decide_item_grader_exclusion` inside the `bwrap` sandbox (never from what a model imported or generated).
  - The exact same excluded item set is dropped across all three arms (`parent`, `winner`, `random_4101`). Any other failed import in model output is graded incorrect.
  - Regraded scores are reported side by side with the prior unreliable scores (`32.5%`, `28.75%`, `9.06%`, `88.46%` retention), broken out separately by domain (`fact`, `code`, `math`) with truncated-response counts per arm and domain.
- **4. S2 Paired Bootstrap Seed Correction:**
  - `scripts/34_run_phase6_audit_pod.py` previously hard-coded `seed=2027` in `paired_bootstrap_mean_diff_ci` instead of the pre-registered `seed=20261227`. This amendment records the correction to `seed=20261227` (`B=10,000`) for the `VAULT_V2-A` regrade and all subsequent S2 computations.
- **5. Vault One-Shot Keying (`4.7`):**
  - One-shot `VAULT_V2` usage tracking is keyed strictly on `SHA256(vault_partition_sha256 : weights_digest : mask_hash)` rather than directory names, labels, or runtime profiles. The three already-run `VAULT_V2-A` arms are backfilled under this key so they remain blocked on `VAULT_V2-A` without blocking the unpruned parent reference on `VAULT_V2-B`.
