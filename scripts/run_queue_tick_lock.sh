#!/usr/bin/env bash
set -euo pipefail

# Single-instance advisory lock + active-process guard for unattended
# 15-minute Armstrong_Task_Queue ticks.
#
# Usage:
#   scripts/run_queue_tick_lock.sh [--task-id ID] [--check-only] [--ensure-daemons] [--] [command ...]
#
# Exit codes:
#   0  - Either NOOP (lock held or active pipeline process detected) or command succeeded.
#   >0 - Wrapped command exited non-zero (or invalid arguments).

LOCK_FILE="${ARMSTRONG_QUEUE_LOCK:-/tmp/armstrong_task_queue.lock}"
PROC_PATTERN="${ARMSTRONG_QUEUE_PROC_PATTERN:-25_run_scientific|20_runpod_|18_run_v080|17_run_compression|16_launch_cloud|15_run_real|12_run_omega|run_wave.*cloud|pytest|runpodctl}"
RUNPODCTL_BIN="${ARMSTRONG_RUNPODCTL_BIN:-runpodctl}"
TASK_ID="${ARMSTRONG_QUEUE_TASK_ID:-pending-check}"
CHECK_ONLY=0
ENSURE_DAEMONS=0
LOCK_HELD=0
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ARMSTRONG_PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
LOG_DIR="${HOME}/.local/state/armstrong"

while (($# > 0)); do
  case "$1" in
    --task-id)
      if (($# < 2)); then
        echo "ERROR: --task-id requires a value" >&2
        exit 2
      fi
      TASK_ID="$2"
      shift 2
      ;;
    --lock-file)
      if (($# < 2)); then
        echo "ERROR: --lock-file requires a value" >&2
        exit 2
      fi
      LOCK_FILE="$2"
      shift 2
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --ensure-daemons)
      ENSURE_DAEMONS=1
      shift
      ;;
    --)
      shift
      break
      ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      break
      ;;
  esac
done

cleanup() {
  if [[ "$LOCK_HELD" -eq 1 ]]; then
    rm -f "$LOCK_FILE"
  fi
}

find_active_procs() {
  if [[ "${ARMSTRONG_SKIP_PROC_CHECK:-0}" == "1" ]]; then
    return 0
  fi
  ps -eo pid=,args= | ARMSTRONG_MATCH_PAT="$PROC_PATTERN" awk -v self="$$" -v parent="$PPID" '
    BEGIN { pat = ENVIRON["ARMSTRONG_MATCH_PAT"] }
    $1 != self && $1 != parent && $0 !~ /run_queue_tick_lock\.sh/ && $0 ~ pat {
      print $0
    }
  ' || true
}

extract_lock_pid() {
  if [[ ! -f "$LOCK_FILE" ]]; then
    return 0
  fi
  sed -n 's/^pid=\([0-9][0-9]*\).*/\1/p' "$LOCK_FILE" | head -n 1 || true
}

runpod_pods_are_zero() {
  if [[ "${ARMSTRONG_SKIP_RUNPOD_CHECK:-0}" == "1" ]]; then
    return 0
  fi
  if ! command -v "$RUNPODCTL_BIN" >/dev/null 2>&1; then
    return 0
  fi
  local out
  if ! out="$("$RUNPODCTL_BIN" pod list --all -o json 2>/dev/null)"; then
    return 1
  fi
  local trimmed
  trimmed="$(printf '%s' "$out" | tr -d '[:space:]')"
  [[ "$trimmed" == "[]" ]]
}

reclaim_stale_lock_if_safe() {
  local recorded_pid
  recorded_pid="$(extract_lock_pid)"
  if [[ -n "$recorded_pid" ]] && kill -0 "$recorded_pid" 2>/dev/null; then
    return 1
  fi
  local active_procs
  active_procs="$(find_active_procs)"
  if [[ -n "$active_procs" ]]; then
    return 1
  fi
  if ! runpod_pods_are_zero; then
    return 1
  fi
  echo "RECLAIMED_STALE_LOCK: ${LOCK_FILE} (dead_pid=${recorded_pid:-none}, active_procs=0, runpod_pods=0)"
  rm -f "$LOCK_FILE"
  return 0
}

if [[ "$ENSURE_DAEMONS" -eq 1 ]]; then
  mkdir -p "$LOG_DIR"
  if [[ -f "$LOCK_FILE" ]]; then
    rec_pid="$(extract_lock_pid)"
    if [[ -n "$rec_pid" ]] && ! kill -0 "$rec_pid" 2>/dev/null; then
      reclaim_stale_lock_if_safe || true
    fi
  fi
  if ! pgrep -f "26_armstrong_24x7_daemon.py" >/dev/null 2>&1; then
    nohup "$PYTHON_BIN" "${REPO_ROOT}/scripts/26_armstrong_24x7_daemon.py" --continuous-24x7 >>"${LOG_DIR}/plane1_daemon.log" 2>&1 &
    echo "STARTED_PLANE1_PID=$!"
  else
    echo "PLANE1_ALIVE"
  fi
  if ! pgrep -f "27_parallel_research_merge_scout.py" >/dev/null 2>&1; then
    nohup nice -n 15 "$PYTHON_BIN" "${REPO_ROOT}/scripts/27_parallel_research_merge_scout.py" --offline --interval-sec 1800 >>"${LOG_DIR}/plane2_scout.log" 2>&1 &
    echo "STARTED_PLANE2_PID=$!"
  else
    echo "PLANE2_ALIVE"
  fi
  exit 0
fi

# Check for a stale lockfile whose recorded PID is dead even before acquiring flock.
# Open in append mode so we do NOT truncate an active holder's metadata before flock.
if [[ -f "$LOCK_FILE" ]]; then
  pre_pid="$(extract_lock_pid)"
  if [[ -n "$pre_pid" ]] && ! kill -0 "$pre_pid" 2>/dev/null; then
    if reclaim_stale_lock_if_safe; then
      :
    else
      holder="$(tr '\n' ' ' <"$LOCK_FILE" 2>/dev/null || true)"
      echo "NOOP: lockfile has dead pid=${pre_pid} but active job/pod guard blocked reclaim (${LOCK_FILE}${holder:+; ${holder}})"
      exit 0
    fi
  fi
fi

exec 9>>"$LOCK_FILE"
if ! flock -n 9; then
  if reclaim_stale_lock_if_safe; then
    exec 9>&-
    exec 9>>"$LOCK_FILE"
    if ! flock -n 9; then
      holder="$(tr '\n' ' ' <"$LOCK_FILE" 2>/dev/null || true)"
      echo "NOOP: worker already running after stale-lock reclaim race (lock held: ${LOCK_FILE}${holder:+; ${holder}})"
      exit 0
    fi
  else
    holder="$(tr '\n' ' ' <"$LOCK_FILE" 2>/dev/null || true)"
    echo "NOOP: worker already running (lock held: ${LOCK_FILE}${holder:+; ${holder}})"
    exit 0
  fi
fi

LOCK_HELD=1
trap cleanup EXIT INT TERM

active_procs="$(find_active_procs)"
if [[ -n "$active_procs" ]]; then
  echo "NOOP: active Armstrong pipeline process detected; skipping tick."
  echo "$active_procs"
  exit 0
fi

# We hold the exclusive lock on fd 9 and no conflicting pipeline process is running.
: >"$LOCK_FILE"
printf 'pid=%s\nstarted_utc=%s\ntask_id=%s\n' "$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TASK_ID" >&9

if [[ "$CHECK_ONLY" -eq 1 || "$#" -eq 0 ]]; then
  echo "LOCK_ACQUIRED: ${LOCK_FILE} (pid=$$, task_id=${TASK_ID})"
  exit 0
fi

# Safely load optional local cloud credentials (chmod 0600, strictly outside git)
ARMSTRONG_SECRETS_ENV="${ARMSTRONG_SECRETS_ENV:-${HOME}/.config/armstrong/cloud_secrets.env}"
if [[ -f "${ARMSTRONG_SECRETS_ENV}" ]]; then
  _sec_mode="$(stat -c '%a' "${ARMSTRONG_SECRETS_ENV}" 2>/dev/null || echo '777')"
  if [[ "${_sec_mode}" == "600" || "${_sec_mode}" == "400" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${ARMSTRONG_SECRETS_ENV}"
    set +a
  else
    echo "WARNING: skipping ${ARMSTRONG_SECRETS_ENV} (insecure mode ${_sec_mode}; expected 600)." >&2
  fi
fi

"$@"
