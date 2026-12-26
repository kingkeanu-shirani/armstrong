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
5. Mission Control Telemetry: Update `artifacts/progress.json` for live milestone/worker tracking (served locally via `scripts/05_serve_progress.py` on `http://127.0.0.1:8765`).
6. Google Drive `Armstrong_Sync` Bus: After every milestone or `/goal` run, sync `artifacts/carbon_sync.md`, `artifacts/progress.json`, and `< 5 MB` summary JSON/Markdown reports (never `.safetensors`/`.pt`/`.bin` weights) to Google Drive `Armstrong_Sync/` via the `drive` MCP server, and read/update queued specs in `Armstrong_Task_Queue` via the `docs` MCP server (see `scripts/sync_drive_bus.md` and `.agents/rules/drive_sync_bus.md`).

## Custom Subagents
- `.agents/agents/cortex-surgeon.md` — CHAP/Brodmann MoE surgery, Cale masking, Ghost-Receptor preservation, and multi-shard safetensors packing.
- `.agents/agents/subcortical-verifier.md` — Disjoint eval gauntlet (`seed=2027`), live decoder, MCP cerebellum organ audits, and Carbon Sync verification.
