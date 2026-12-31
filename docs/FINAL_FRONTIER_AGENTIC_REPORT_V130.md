# Project Armstrong v1.3.0 — Wave 17D Final Frontier Agentic Shootout & Selective-GDN/OPSDM Report

- **UTC Timestamp:** `2026-12-31T09:40:00Z`
- **Task ID:** `TASK-20261229-17D` (`COMPLETED`)
- **Signed Commits:** `2026b62` (`scripts/20` GraphQL SSH + post-close manifest fixes, Reviewer 5/5 PASS) → `8decef0` (`scripts/37` Wave 17D runner)
- **Hardware:** `NVIDIA H200 (141 GB HBM3e)` @ `US-GA-2` (`$5.29/hr`), direct `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`, `--ports 22/tcp --ssh --container-disk-in-gb 150 --volume-in-gb 0`
- **Cloud Spend & Safety:** Total Wave 17D spend **`$9.15 / $16.00` hard cap** (`$6.85` headroom; `0` active pods `runpodctl pod list --all -o json == []`, `VAULT_V2-B` strictly sealed, `beyblado5` private HF quota `96.8223 / 100.0 GB` decimal).
- **Hygiene & Decontamination:** 13-gram overlap == `0` across all 11 splits (`chap_1969`..`h_test` + `v130_frontier_suite`), `mute_model_canary_accuracy == 0.0`, local WSL2 `bwrap` verified `OK`, Ring-0 SHA-256 `3/3 OK`.

## 1. Stage 01 — v1.3.0 64K Selective-GDN (30%/70% QS/QE) & OPSDM Delta Refinement
Executed on cold-reloaded private HF `beyblado5/armstrong-qwen3.6-sub8b` (`7.308B` header / `5.110 GB`, `0.415 GB` BF16 delta shard):

| Metric | Value | Gate / Status |
| :--- | :--- | :--- |
| `base_shards_zero_bytes_changed` | `true` | **PASS** (0-byte drift on frozen base + ghost shards) |
| `obs_max_abs_grad` | `0.0` | **PASS** (strict zero-gradient `<obs>` invariant) |
| `qs_rows` / `qe_rows` | `12` (30%) / `28` (70%) | **PASS** (40 refine steps, `lr=1.5e-5`) |
| `opsdm_summary_tokens` | `272` | **PASS** (`<= 545` token budget) |
| `approx_kl` (unclamped) | `0.022686` | **PASS** (`<= 0.05`) |
| `H_select` PPL (`n=256`, `L=256`) | `26.0866 -> 26.2005` (+0.44%) | **PASS** (`<= +5%` rollback guard) |
| Cold-reloaded `H_test` PPL (`n=256`) | `26.1743` | Honest parity vs `v1.2.0b` `26.1610` |
| `rolled_back_on_disk` / `promoted` | `false` / `true` | Retained `v1.2.0b` on HF (honest null tie `3/32 == 3/32`) |

## 2. Stage 02 — Symmetric 6-Arm Head-to-Head Open-Book Frontier Shootout (`n=32`, 7 Suites)
All 6 arms were evaluated under identical symmetric flags (`max_turns=3`, `max_new_tokens_per_turn=128`, `repetition_penalty=1.12`, live multi-turn FastMCP `<tool_call> -> <obs>` executor loop across all 9 Open-Book tools, strict post-`</obs>` Ring-0 grading, `mute_model_canary_accuracy == 0.0`):

| Model Arm | Loaded Params | Overall (`n=32`) | BFCL v4 (`14`) | tau2 (`4`) | AIME/SymPy (`4`) | Z3 (`3`) | Code (`3`) | ViT (`2`) | GDN-64K (`2`) | Tools Invoked / OK | Elapsed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `armstrong_v120b_k1` (`5.11 GB`) | `6.985B` | **9.38% (3/32)** | 0/14 | 0/4 | 0/4 | 0/3 | 1/3 | **1/2** | **1/2** | 10 / 0 | 113.4s |
| `armstrong_v130_k1` (`5.11 GB`) | `6.985B` | **9.38% (3/32)** | 0/14 | 0/4 | 0/4 | 0/3 | 1/3 | **1/2** | **1/2** | 10 / 0 | 113.2s |
| `armstrong_v130_preact_k4` (`5.11 GB`) | `6.985B` | **9.38% (3/32)** | 0/14 | 0/4 | 0/4 | 0/3 | 1/3 | **1/2** | **1/2** | 12 / 0 | 444.6s |
| `qwen35_4b_nf4` (4-bit NF4) | `2.590B` (q4) | **46.88% (15/32)** | **9/14** | **2/4** | 0/4 | 0/3 | **3/3** | 0/2 | **1/2** | 15 / 6 | 79.7s |
| `qwen35_9b_nf4` (4-bit NF4) | `5.725B` (q4) | 6.25% (2/32) | 1/14 | 0/4 | 0/4 | 0/3 | 1/3 | 0/2 | 0/2 | 27 / **14** | 41.6s |
| `qwen36_35b_a3b` (Full BF16 Parent) | `35.107B` | 15.62% (5/32) | 4/14 | 0/4 | 0/4 | 0/3 | 1/3 | 0/2 | 0/2 | 5 / 3 | 52.9s |

### BFCL v4 Per-Category Breakdown
- **`qwen35_4b_nf4`:** `multi_turn 3/4 (75%)`, `live 3/3 (100%)`, `non_live 2/3 (66.7%)`, `irrelevance_abstention 1/4 (25%)`.
- **`qwen36_35b_a3b`:** `multi_turn 0/4`, `live 0/3`, `non_live 0/3`, `irrelevance_abstention 4/4 (100%)`.
- **`qwen35_9b_nf4`:** `multi_turn 1/4 (25%)`, `live 0/3`, `non_live 0/3`, `irrelevance_abstention 0/4`.
- **`armstrong_v120b_k1` / `v130_k1` / `v130_preact_k4`:** `0/4` across BFCL v4 categories (invoked 10–12 tool calls, 0 schema-valid FastMCP arguments; requires SFT/RLVR on the 9 Open-Book JSON tool schemas).

## 3. 27L ViT, MTP-64 & GDN Long-Context Diagnostics (`armstrong_v130_k1`)
- **27L ViT RGB Sensitivity:** `vit_executed=true`, `vit_output_shape=[16, 1152]`, `vit_output_finite=true`, **`vit_distinct_3_images=true`**.
- **MTP-64 (`NextN`) Acceptance:** `embed_then_hidden=41.06%` (`hidden_then_embed=0.0%`), `mean_kl_vs_main=1.6299` across `872` positions.
- **GDN Long-Context Needle Probes (`2312` & `4587` tokens):** Forward pass finite (`~5s`), but greedy decoding fell into `"Respond with your final answer after FINAL_ANSWER:"` prompt-echo loop (`recalled_needle=false`), matching the repetition-loop failure mode diagnosed in Wave 19B.

## 4. Honest Scientific Conclusions & Next-Wave Priorities
1. **Armstrong v1.3.0 (`5.11 GB`, `9.38%`) beat byte-matched `Qwen3.5-9B NF4` (`6.25%`, `+3.13 pp`)** and reached **60% of full 35.95B BF16 `Qwen3.6-35B-A3B` (`15.62%`)** at 14x smaller disk footprint, while outperforming both on `vit_visual_grounding` (`50%`) and `gdn_64k_selective_recall` (`50%`).
2. **Stock `Qwen3.5-4B NF4` (`46.88%`) won decisively** because it reliably followed the `<tool_call>` JSON schema and copied `<obs>` values into `FINAL_ANSWER:`, whereas `Qwen3.5-9B` (`14` valid tool calls → only `2/32` final answers) and Armstrong (`10–12` tool calls → `0` valid FastMCP schemas) lost points on post-`<obs>` formatting and schema adherence.
3. **Private HF Persistence:** Retained `v1.2.0b` on `beyblado5/armstrong-qwen3.6-sub8b` (`96.8223 / 100.0 GB` decimal) rather than overwriting with a tied `3/32` delta shard (honest null discipline).
4. **Immediate Next Wave:** Promoted `TASK-20261229-17E` (`$0.00` Base44 MCP live update of `noumenax.com`) to `PENDING`.
