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
- **`Armstrong_Sync/v080_hyper_compact/`:** `1l6vXgUsYbCbpfyiApZJp2ScGXLTqdbPA`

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
1. When triggered on a 15-minute schedule or when the user says `"run latest task from Armstrong_Task_Queue"` (or similar):
   - **Single-Instance Lock & Active-Process Guard:** Wrap execution with `scripts/run_queue_tick_lock.sh` (`flock -n /tmp/armstrong_task_queue.lock`) and skip immediately (`NOOP: worker already running`) if the lock is held or an active pipeline process (`18_run_v080|17_run_compression|16_launch_cloud|15_run_real|12_run_omega|pytest|runpodctl`) is running.
   - **Read Queue & Fast Idle Exit:** Call `docs/read_doc` on `1wiO9hxcQcBLaCI24ozawb369d3obBpUSuHDzVrh-6Io`. If a task has `Status: IN_PROGRESS` and its recorded PID/pod is still alive, exit immediately (`NOOP`). If no task has `Status: PENDING`, exit cleanly with zero edits and zero cloud calls.
   - **Atomic Claim (`PENDING -> IN_PROGRESS`):** Before editing code or calling `runpodctl`, record PID/UTC timestamp/Task ID in `/tmp/armstrong_task_queue.lock` and immediately call `docs/update_doc` (with `writeControl.requiredRevisionId`) to change the claimed task's `Status: PENDING` line to `Status: IN_PROGRESS (claimed <UTC_ISO8601>, pid=<pid>)`.
   - **Execution Gates:** Run under Project Armstrong's standard gates (`pytest -v`, Ring-0 SHA-256 lock intact via `artifacts/ring0_sha256_manifest.json`, and strictly disjoint calibration vs evaluation splits with `VAULT_V2-B` sealed).
   - **Paid Cloud Billing & Quota Safety (`FAILED_CLOUD_HALT`):** Enforce at most 1 GPU pod (`runpodctl pod list --all -o json` must be `[]` before provisioning) and wrap pod lifecycle in an unconditional teardown (`EXIT` trap deleting the pod). Never pause an active paid pod for interactive input. On unrecoverable cloud failure, sync `< 5 MB` error logs, delete the pod immediately (`runpodctl pod list --all -o json == []`), and set `Status: FAILED_CLOUD_HALT (<reason>, pod_deleted=true, <UTC_ISO8601>)` — **never** leave or reset a failed paid cloud task to `Status: PENDING`.
   - **Completion, Sequential Promotion & Sync:** Once all acceptance gates pass, update the task to `Status: COMPLETED (<commit_sha>, <UTC_ISO8601>)` with concise benchmark/pytest metrics via `docs/update_doc`, promote the immediate next `QUEUED_AFTER_*` task whose prerequisite just completed to `Status: PENDING` (when specified by the task gate / queue protocol), sync `carbon_sync.md`, `progress.json`, and `< 5 MB` summary reports to `Armstrong_Sync/`, and release `/tmp/armstrong_task_queue.lock`.
2. See `scripts/sync_drive_bus.md` for exact MCP tool call payloads and verification steps.
