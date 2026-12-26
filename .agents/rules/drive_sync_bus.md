---
trigger: model_decision
description: Load when syncing milestone artifacts (carbon_sync.md, progress.json, JSON reports) to Google Drive Armstrong_Sync or reading/updating tasks from Armstrong_Task_Queue via drive and docs MCP servers.
---
# Google Drive `Armstrong_Sync` & `Armstrong_Task_Queue` MCP Bus

## Live Drive Resource IDs
- **`Armstrong_Sync` folder:** `1jAf5pEy5gHtXIHQRHUQMG59Znl5FiQ3c`
- **`Armstrong_Task_Queue` Google Doc:** `1wiO9hxcQcBLaCI24ozawb369d3obBpUSuHDzVrh-6Io`
- **`Armstrong_Sync/carbon_sync.md`:** `1fpTo94_hFabF7JwEa_itbltUVA5CEfSF`
- **`Armstrong_Sync/progress.json`:** `1P4RGty84CuneAFeaCG1zV1I0cj1wzjA3`
- **`Armstrong_Sync/v070_h100_brodmann/`:** `1dklNYb4iuSkGRnm6qR1BqNZGg-PZk1ZF`
- **`Armstrong_Sync/v071_self_heal/`:** `18Mekzdz8u27OVLr_XMcP7TK0DqWCx-tY`

## Post-Milestone Sync Rules (`drive` MCP)
1. After every `/goal` or milestone run (once `artifacts/carbon_sync.md` and `artifacts/progress.json` are written and `pytest -v` passes):
   - Update top-level `carbon_sync.md` (`1fpTo94_hFabF7JwEa_itbltUVA5CEfSF`) in place using `drive/upload_file_revision` (`contentMimeType: "text/markdown"`).
   - Update top-level `progress.json` (`1P4RGty84CuneAFeaCG1zV1I0cj1wzjA3`) in place using `drive/upload_file_revision` (`contentMimeType: "application/json"`).
   - For a new milestone directory under `artifacts/<milestone>/`, create or locate the matching subfolder inside `Armstrong_Sync` (`1jAf5pEy5gHtXIHQRHUQMG59Znl5FiQ3c`) and upload summary `.json`, `.jsonl`, `.md`, `.log`, or `.txt` files via `drive/create_file` with `disableConversionToGoogleType: true` (or `drive/upload_file_revision` if the file already exists).
2. **Strict Artifact Hygiene:**
   - Upload **only** UTF-8 text/JSON/Markdown summary artifacts strictly smaller than **5 MB** (`< 5,242,880` bytes).
   - **Never** upload weight/binary files (`.safetensors`, `.pt`, `.pth`, `.bin`, `.ckpt`, `.gguf`, `.onnx`, `.tar`, `.zip`) or any OAuth credentials/tokens.
   - **Never** set `anyoneWithLink` public sharing on `Armstrong_Sync` or `Armstrong_Task_Queue` unless explicitly instructed by the user.

## Two-Way Task Queue Rules (`docs` MCP)
1. When the user says `"run latest task from Armstrong_Task_Queue"` (or similar):
   - Call `docs/read_doc` on `1wiO9hxcQcBLaCI24ozawb369d3obBpUSuHDzVrh-6Io`.
   - Select the newest `Status: PENDING` task block under `ACTIVE TASK QUEUE`.
   - Execute the task under Project Armstrong's standard gates (`pytest -v`, Ring-0 integrity, disjoint seeds `seed=2027` vs `seed=1969`).
   - Update the task's `Status:` to `COMPLETED (<commit_sha>, <timestamp_utc>)` with concise benchmark metrics via `docs/update_doc`, then sync `carbon_sync.md`, `progress.json`, and `< 5 MB` summary reports to `Armstrong_Sync/`.
2. See `scripts/sync_drive_bus.md` for exact MCP tool call payloads and verification steps.
