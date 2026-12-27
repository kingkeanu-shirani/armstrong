# Project Armstrong `v1.1.0-audit` — 60-Issue Technical Closure Ledger

- **Baseline Commit:** `df11903` (`v1.0.9`)
- **Canonical Register:** `docs/AUDIT_ISSUES_REGISTER_DF11903.md`
- **Initialized UTC:** `2026-12-27T11:43:57Z`
- **Status Governance:** Implementer may set ONLY `OPEN`, `READY_FOR_REVIEW`, `PENDING_GPU`, or `BLOCKED`. ONLY the independent reviewer sets `CLOSED_VERIFIED`, `CLOSED_NEGATIVE_RESULT`, `CLAIM_WITHDRAWN`, or `REOPENED`.

| ID | Sev | Category | Status | Root Cause (`df11903`) | Files Changed | Regression Test | Evidence Class | n | Raw Evidence Path | Reviewer Verdict |
|---|---|---|---|---|---|---|---|---:|---|---|
| `1.1` | `C` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Alarm saturation on real checkpoint (120/60 firings at interrupt cap, reasoning FAR=1.0, always-on 0.667/1.0/0.8) | — | — | — | 0 | — | Pending independent review |
| `1.2` | `C` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Omitted `n=500` real parent report (`calc AUROC=0.524`, `Youden J=0.0`) vs headlined `n=20` `1.0` | — | — | — | 0 | — | Pending independent review |
| `1.3` | `C` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Calibration punctuation/prefix confound (`.` / `?` / `=` + `'Closed-book factual recall:'` on `pooling='last'`) | — | — | — | 0 | — | Pending independent review |
| `1.4` | `C` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Wrong target variable (prompt topic instead of model error / excised knowledge) | — | — | — | 0 | — | Pending independent review |
| `1.5` | `C` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Simulated Gaussian router masses (`1.0 -> 0.0` FAR) reported as detector repair | — | — | — | 0 | — | Pending independent review |
| `1.6` | `M` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Pooled-max AUROC vs deployed 1-of-45 layer OR without multiplicity control or post-`<obs>` re-fire block | — | — | — | 0 | — | Pending independent review |
| `1.7` | `M` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Undersized/reused `n=20` calibration set for fitting, layer selection, and reporting | — | — | — | 0 | — | Pending independent review |
| `1.8` | `M` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | No uncertainty baselines (`token_entropy`, `max_prob`, `MTP-KL`, linear probe, random/always/never) | — | — | — | 0 | — | Pending independent review |
| `1.9` | `M` | 1. Detector Validity (`1.1–1.9`) | `OPEN` | Quorum silently reverts to 1-of-N on real threshold file without policy keys or router-hash checks | — | — | — | 0 | — | Pending independent review |
| `2.1` | `C` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | `score_answer_grounding` grades injected `<obs>` tool output (`+0.6667` with zero model text) | — | — | — | 0 | — | Pending independent review |
| `2.2` | `C` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | No unpruned `35.952B` parent control on real weights | — | — | — | 0 | — | Pending independent review |
| `2.3` | `C` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | Invalid `D_reason` metrics (32-token verbatim sentence match, then 30% 6-char stem overlap + 52-word answer-key cheat lexicon) | — | — | — | 0 | — | Pending independent review |
| `2.4` | `C` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | Divergence-blind acceptance test (`0.667` before/after Stage-2 collapse, no held-out perplexity) | — | — | — | 0 | — | Pending independent review |
| `2.5` | `M` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | Chat checkpoint evaluated without `apply_chat_template` and truncated at 32 tokens (plus `8/22` bootstrap `<ABSTAIN>` bias) | — | — | — | 0 | — | Pending independent review |
| `2.6` | `M` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | Retrieval leakage (20 trivia targets inside 60-entry generation table; raw token-ID fallback addition on calc false alarms) | — | — | — | 0 | — | Pending independent review |
| `2.7` | `M` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | Vacuous overlap audit (`chap_splits=None` empty pass + ~60% `1969`/`2027` overlap) | — | — | — | 0 | — | Pending independent review |
| `2.8` | `M` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | Benchmark contamination (`750/750` `SimpleQA` & `95/95` `HumanEval` in both CHAP calibration and External Vault) | — | — | — | 0 | — | Pending independent review |
| `2.9` | `M` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | Inflated `tok/s` counting pasted `<obs>` text (~8 actual model `tok/s`) and `prefill_skip` L24–35 unablated | — | — | — | 0 | — | Pending independent review |
| `2.10` | `M` | 2. Evaluation Validity (`2.1–2.10`) | `OPEN` | No saved transcripts, router masses, or firing positions | — | — | — | 0 | — | Pending independent review |
| `3.1` | `C` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Unmeasured capability retention vs `35.952B` parent | — | — | — | 0 | — | Pending independent review |
| `3.2` | `M` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Contrastive CHAP loses 523-seed toy KL ablation to unnormalized REAP (`0.295` vs `0.169`), active-token vs total-token objective mismatch, unbracketed `(1.15,1.25)` vs `(0.75,0.75)` lambdas, and in-sample 2-prompt ridge claim | — | — | — | 0 | — | Pending independent review |
| `3.3` | `M` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Circular 16/32 router-loss toy ablation testbed | — | — | — | 0 | — | Pending independent review |
| `3.4` | `M` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Unablated hardcoded `85/38/75` depth schedule vs `55/63/58` global ranking (and positive-reasoning experts mislabelled `GHOST_FACT`/`CALC` without `GHOST_REASON_LOSS`) | — | — | — | 0 | — | Pending independent review |
| `3.5` | `M` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Unevaluated, non-parameter-matched `Uniform128` (`19.835B` vs `22.895B` Brodmann) | — | — | — | 0 | — | Pending independent review |
| `3.6` | `M` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Missing mask provenance/hashes and single-seed profiling without bootstrap stability | — | — | — | 0 | — | Pending independent review |
| `3.7` | `M` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Narrow calibration data (~2/3 GSM8K, 347/500 arithmetic overlap, 0 GSM8K in `2027` eval, no dialogue/multilingual/long-context/image data) | — | — | — | 0 | — | Pending independent review |
| `3.8` | `M` | 3. Pruning Method (`3.1–3.8`) | `OPEN` | Unexercised `0.447B` `ViT` and unexecuted `0.845B` `MTP` head (`mtp_kl_spike=0.0` vacuous default) | — | — | — | 0 | — | Pending independent review |
| `4.1` | `C` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Diverged Stage-2 SFT (`3.01 -> 10.96`) & RLVR (`KL 4.38e8`) hardcoded as passed | — | — | — | 0 | — | Pending independent review |
| `4.2` | `C` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Diverged `v070-rsi` exported/published without rollback, Rung-4 off-lobe delta omitted from safety maxima, and Rung-1/3 promotions unserialized on export | — | — | — | 0 | — | Pending independent review |
| `4.3` | `C` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Fabricated McNemar outcome vectors in `_build_default_paired_accept_outcomes` | — | — | — | 0 | — | Pending independent review |
| `4.4` | `C` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Headline Gauntlet/Accept/Public-Vault gains produced by asymmetric/promotion-gated Python solvers without the LLM | — | — | — | 0 | — | Pending independent review |
| `4.5` | `C` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Guaranteed `24/24` and `6/6` wake-sleep promotions from constants, formula ECE, and JSON-whitespace `-3649 B` deltas | — | — | — | 0 | — | Pending independent review |
| `4.6` | `M` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Reconstructed `n10=0` marginal McNemar p-values and same-object `before`/`after` wrappers (`0.0 -> 0.0` pass) | — | — | — | 0 | — | Pending independent review |
| `4.7` | `M` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Sealed Vault `seed=2029` reused >= 15 times and Meta-RSI 1,296 looks on 4 seeds | — | — | — | 0 | — | Pending independent review |
| `4.8` | `M` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Scripted 15-record "AZR self-play" and index-template "endogenous" edits without model rollouts | — | — | — | 0 | — | Pending independent review |
| `4.9` | `M` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | `±20` log-ratio clamping in `tree_grpo_loss.py` killing KL gradients on diverged tokens + unvalidated toy RLVR self-fix | — | — | — | 0 | — | Pending independent review |
| `4.10` | `M` | 4. Training & Self-Improvement (`4.1–4.10`) | `OPEN` | Null real-token miniature `DemoPSD` ablation (`3.68M` toy labelled `<8.0B`) and untested target-scale RSI | — | — | — | 0 | — | Pending independent review |
| `5.1` | `C` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | Non-existent `6.145B / 2.27 GiB` (`5.85B / 2.22 GiB`) model (`matches_budget_exact` compares formula with itself) | — | — | — | 0 | — | Pending independent review |
| `5.2` | `C` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | Budget assumes 878M unimplemented ViT/MTP cuts | — | — | — | 0 | — | Pending independent review |
| `5.3` | `C` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | Zero real-weight compression/merge measurements after `v0.7.0` | — | — | — | 0 | — | Pending independent review |
| `5.4` | `C` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | `v1.0.9` `4/4` tool-call recovery is training-corpus memorization (`0/4` prompt arguments, shared templates, in-memory-only `scripts/32` steps without disk reload, 540k zero-grad MTP params counted) | — | — | — | 0 | — | Pending independent review |
| `5.5` | `C` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | `v1.0.6` `0/8 -> 1/8` subcortical gain caused by benchmark trap-wording prompt regex | — | — | — | 0 | — | Pending independent review |
| `5.6` | `M` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | "22B" `4.19 / 3.97 GiB` figures assume unperformed 42% expert cut (vs `5.90 / 5.58 GiB`) | — | — | — | 0 | — | Pending independent review |
| `5.7` | `M` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | `BF16` deltas priced at ~4.125 bits and inconsistent parameter/GiB accounting across tables | — | — | — | 0 | — | Pending independent review |
| `5.8` | `M` | 5. Compression Claims (`5.1–5.8`) | `OPEN` | Weak/rigged baselines (`9.9x` vs 64-expert Python loop, self-copy `1.0` MTP acceptance, literal `0.0` `REAM` gate KL, unequal-bit `LeapQuant` omitting FP32 residual, recency-trapped `DeltaS`, single-scale vs block-16 `NVFP4`) | — | — | — | 0 | — | Pending independent review |
| `6.1` | `C` | 6. Pending Cloud Run (`6.1–6.5`) | `OPEN` | Gitignored `ring0_sha256_manifest.json` missing from pod `git bundle` -> startup crash | — | — | — | 0 | — | Pending independent review |
| `6.2` | `C` | 6. Pending Cloud Run (`6.1–6.5`) | `OPEN` | Missing Ring-0 token on `seed=2029` calls in `scripts/18:1528-1529` -> `PermissionError` crash before HF upload | — | — | — | 0 | — | Pending independent review |
| `6.3` | `C` | 6. Pending Cloud Run (`6.1–6.5`) | `OPEN` | Cloud driver defaults to diverged `v070-rsi` and `checkpoint_health_audit` fails open when untracked artifacts are absent | — | — | — | 0 | — | Pending independent review |
| `6.4` | `C` | 6. Pending Cloud Run (`6.1–6.5`) | `OPEN` | `--create-sub8b-next-model` scores `Gen-0` only with no `Gen-0 -> Gen-N` RSI loop | — | — | — | 0 | — | Pending independent review |
| `6.5` | `M` | 6. Pending Cloud Run (`6.1–6.5`) | `OPEN` | `< 8.0B` gate checks analytical formula `budget_40l` instead of exported `.safetensors` shards | — | — | — | 0 | — | Pending independent review |
| `7.1` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | Clean clone fails 6/8 integrity tests due to gitignored manifests/masks/reports | — | — | — | 0 | — | Pending independent review |
| `7.2` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | `scripts/cloud_h100_launch.sh:61-65` syntax crash (`exit 127`) and README `probes/` overwrite footgun | — | — | — | 0 | — | Pending independent review |
| `7.3` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | 3/5 `h100_anchor` files are synthetic CPU smoke outputs | — | — | — | 0 | — | Pending independent review |
| `7.4` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | `328` unit tests use `<= 128`-wide miniatures only, `~/armstrong_recovery` unsearched, and CUDA `grouped_mm` test skipped/self-comparing | — | — | — | 0 | — | Pending independent review |
| `7.5` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | Inaccurate `~18B` / `40–50%` / `Qwen3.5` docs and custom `config.json` vs stock runtime claims | — | — | — | 0 | — | Pending independent review |
| `7.6` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | Unverified `RTX 5090` `262K`, cluster `veRL`/EP, and unwired `vLLM` plugin claims | — | — | — | 0 | — | Pending independent review |
| `7.7` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | Unread `Titans` memory, overstated `HippoRAG 2` PPR store, and tautological `75/75` tool-wrapper gauntlet | — | — | — | 0 | — | Pending independent review |
| `7.8` | `M` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | ~45k lines and 17 versions added since `9414cf2` without real-weight validation | — | — | — | 0 | — | Pending independent review |
| `7.9` | `m` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | Conflicting versions (`0.7.1` vs `1.0.9`), unpinned deps missing `z3-solver`, no CI, no `LICENSE`, and inaccurate `GSM-Symbolic` `CC-BY-NC-ND-4.0` notice | — | — | — | 0 | — | Pending independent review |
| `7.10` | `m` | 7. Engineering & Reporting (`7.1–7.10`) | `OPEN` | Historical cloud spend understated (`$0.28` vs `>= $3.21`) | — | — | — | 0 | — | Pending independent review |
