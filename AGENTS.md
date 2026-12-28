# Project Armstrong — Agent Operating Contract

## System Identity
Armstrong is a research architecture built on `Qwen/Qwen3.6-35B-A3B` (upstream Hugging Face model class `Qwen3_5MoeForConditionalGeneration`: 40 hybrid 3:1 Gated DeltaNet + Full Attention layers, 256 routed + 1 shared expert/layer, `hidden_size=2048`, 27-layer `visual.*` ViT encoder `0.447B`, and `mtp.*` `NextN` MTP head `0.845B`).

## Hard Rules
1. Python & Env: Run all Python, `pytest`, and scripts using `/home/keanu/projects/armstrong/.venv/bin/python` (managed via `uv`). Never run `apt install nvidia-utils-*` inside WSL2.
2. Benchmark Hygiene: Keep calibration seeds (`seed=1969`) strictly disjoint from evaluation splits (`VAULT_V2-A` / `VAULT_V2-B`, `H_select`, `H_test`). Never decrypt `VAULT_V2-B` without explicit user authorization and never write plain-text vault content to disk.
3. Verification Gate: Every code task must pass `pytest -v` and Ring-0 SHA-256 integrity checks before committing.
4. Carbon Sync Protocol: At the end of every `/goal` task, write a concise status digest to `artifacts/carbon_sync.md` containing:
   - Git commit hash and branch
   - Modified/added files
   - Exact `pytest` and benchmark metrics
   - Any open blockers or architectural questions for the Carbon High Orchestrator
5. Mission Control Telemetry: Update `artifacts/progress.json` for live milestone/worker tracking (served locally via `scripts/05_serve_progress.py` on `http://127.0.0.1:8765`).
6. Google Drive `Armstrong_Sync` Bus: After every milestone or `/goal` run, sync `artifacts/carbon_sync.md`, `artifacts/progress.json`, and `< 5 MB` summary JSON/Markdown reports (never `.safetensors`/`.pt`/`.bin` weights or vault contents) to Google Drive `Armstrong_Sync/` via the `drive` MCP server, and read/update queued specs in `Armstrong_Task_Queue` via the `docs` MCP server (see `scripts/sync_drive_bus.md` and `.agents/rules/drive_sync_bus.md`).

## Custom Subagents
- `.agents/agents/cortex-surgeon.md` — REAP/CHAP MoE surgery, Cale masking, Ghost-Receptor preservation, and multi-shard safetensors checkpoint packing.
- `.agents/agents/subcortical-verifier.md` — Frozen Ring-0 verification, live decoder, MCP cerebellum organ audits, and Carbon Sync verification.
