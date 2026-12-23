# Project Armstrong — Agent Operating Contract

## System Identity
Armstrong is a neuromorphic cognitive core built on `Qwen/Qwen3.6-35B-A3B` (`Qwen3_5MoeForConditionalGeneration`: 40 hybrid 3:1 Gated DeltaNet + Full Attention layers, 256 routed + 1 shared expert/layer, `hidden_size=2048`, `NEXTN` MTP head).

## Hard Rules
1. Python & Env: Run all Python, `pytest`, and scripts using `/home/keanu/projects/armstrong/.venv/bin/python` (managed via `uv`). Never run `apt install nvidia-utils-*` inside WSL2.
2. Benchmark Hygiene: Keep evaluation seeds (`seed=2027`) strictly disjoint from CHAP calibration seeds (`seed=1969`).
3. Verification Gate: Every code task must pass `pytest -v` before committing.
4. Carbon Sync Protocol: At the end of every `/goal` task, write a concise status digest to `artifacts/carbon_sync.md` containing:
   - Git commit hash and branch
   - Modified/added files
   - Exact `pytest` and benchmark metrics
   - Any open blockers or architectural questions for the Carbon High Orchestrator
