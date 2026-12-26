# Project Armstrong — Google Drive & Docs Two-Way MCP Bus Runbook

This runbook documents the live two-way bridge between **Antigravity** (`/home/keanu/projects/armstrong`) and **Gemini Web** using Google's official hosted Streamable HTTP MCP servers (`drive` and `docs`).

> **Security:** Never store OAuth `clientId`, `clientSecret`, or access/refresh tokens in this repository. Global MCP OAuth configuration lives exclusively in `~/.gemini/config/mcp_config.json` (`0600`).

---

## 1. Live Google Drive Resource Map (`Armstrong_Sync`)

| Resource | Type | Drive / Doc ID | Purpose |
| :--- | :--- | :--- | :--- |
| `Armstrong_Sync` | Folder | `1jAf5pEy5gHtXIHQRHUQMG59Znl5FiQ3c` | Root two-way sync bus in My Drive |
| `Armstrong_Task_Queue` | Google Doc | `1wiO9hxcQcBLaCI24ozawb369d3obBpUSuHDzVrh-6Io` | Shared Gemini Web <-> Antigravity prompt/spec queue |
| `carbon_sync.md` | `text/markdown` | `1fpTo94_hFabF7JwEa_itbltUVA5CEfSF` | Latest Carbon Sync status digest |
| `progress.json` | `application/json` | `1P4RGty84CuneAFeaCG1zV1I0cj1wzjA3` | Live Mission Control telemetry snapshot |
| `v070_h100_brodmann/` | Folder | `1dklNYb4iuSkGRnm6qR1BqNZGg-PZk1ZF` | `v0.7.0` H100 run summary JSON/Markdown/log reports |
| `v071_self_heal/` | Folder | `18Mekzdz8u27OVLr_XMcP7TK0DqWCx-tY` | `v0.7.1` local self-healing RSI ledgers & packet |

---

## 2. Post-Milestone Sync Checklist (Antigravity -> Gemini Web)

Run this sync after every `/goal` or milestone run once `pytest -v` passes and local `artifacts/carbon_sync.md` & `artifacts/progress.json` are updated:

1. **Filter eligible files locally (`< 5 MB`, text/JSON/Markdown only, zero weights):**
   ```bash
   /home/keanu/projects/armstrong/.venv/bin/python -c '
   from pathlib import Path
   root = Path("/home/keanu/projects/armstrong/artifacts")
   blocked_ext = {".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".gguf", ".onnx", ".tar", ".zip"}
   allowed_ext = {".md", ".json", ".jsonl", ".txt", ".log", ".exit"}
   for rel in ["carbon_sync.md", "progress.json"]:
       p = root / rel
       if p.exists():
           assert p.stat().st_size < 5 * 1024 * 1024, f"Too large: {p}"
           print(f"ROOT\t{p.stat().st_size}\t{p}")
   '
   ```
   - Never upload `.safetensors`, `.pt`, `.pth`, `.bin`, `.ckpt`, `.gguf`, or any file `>= 5 MB`.

2. **Update top-level `carbon_sync.md` in place (`drive/upload_file_revision`):**
   ```json
   {
     "fileId": "1fpTo94_hFabF7JwEa_itbltUVA5CEfSF",
     "contentMimeType": "text/markdown",
     "textContent": "<UTF-8 contents of artifacts/carbon_sync.md>"
   }
   ```

3. **Update top-level `progress.json` in place (`drive/upload_file_revision`):**
   ```json
   {
     "fileId": "1P4RGty84CuneAFeaCG1zV1I0cj1wzjA3",
     "contentMimeType": "application/json",
     "textContent": "<UTF-8 contents of artifacts/progress.json>"
   }
   ```

4. **Upload new milestone subfolder reports (`drive/search_files` + `drive/create_file`):**
   - Check if `artifacts/<milestone>` already has a subfolder under `1jAf5pEy5gHtXIHQRHUQMG59Znl5FiQ3c`:
     ```json
     {
       "query": "parentId = '1jAf5pEy5gHtXIHQRHUQMG59Znl5FiQ3c' and trashed = false",
       "excludeContentSnippets": true
     }
     ```
   - Create subfolder if missing (`contentMimeType: "application/vnd.google-apps.folder"`).
   - For each new `< 5 MB` summary `.json` / `.jsonl` / `.md` file, call `drive/create_file` with **`"disableConversionToGoogleType": true`** so Drive preserves the raw file MIME type (`application/json`, `text/markdown`, `text/plain`) rather than converting to a Google Doc:
     ```json
     {
       "title": "<filename>",
       "parentId": "<subfolder_id>",
       "contentMimeType": "application/json",
       "disableConversionToGoogleType": true,
       "textContent": "<UTF-8 contents>"
     }
     ```
   - If the file already exists in that subfolder, update it in place using `drive/upload_file_revision` instead of creating duplicates.

---

## 3. Running Queued Tasks (Gemini Web -> Antigravity)

When prompted **"run latest task from Armstrong_Task_Queue"**:

1. **Read the queue (`docs/read_doc`):**
   ```json
   {
     "documentId": "1wiO9hxcQcBLaCI24ozawb369d3obBpUSuHDzVrh-6Io"
   }
   ```
2. **Execute** the newest `Status: PENDING` task block under `ACTIVE TASK QUEUE`, honoring `AGENTS.md` Hard Rules (`.venv/bin/python`, disjoint `seed=2027` vs `seed=1969`, `pytest -v`, Ring-0 SHA-256 lock).
3. **Mark task complete (`docs/update_doc`):**
   Use `replaceAllText` (or `insertText` at body index `>= 1`) to change the task's `Status: PENDING` to `Status: COMPLETED (<commit_sha>, <timestamp_utc>)` and append key benchmark/pytest results.
4. **Sync telemetry** back to `Armstrong_Sync/` following Section 2.
