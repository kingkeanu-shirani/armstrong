#!/usr/bin/env bash
set -euo pipefail

# Single-instance advisory lock + active-process guard for unattended
# 15-minute Armstrong_Task_Queue ticks.
#
# Usage:
#   scripts/run_queue_tick_lock.sh [--task-id ID] [--check-only] [--] [command ...]
#
# Exit codes:
#   0  - Either NOOP (lock held or active pipeline process detected) or command succeeded.
#   >0 - Wrapped command exited non-zero (or invalid arguments).

LOCK_FILE="${ARMSTRONG_QUEUE_LOCK:-/tmp/armstrong_task_queue.lock}"
PROC_PATTERN="${ARMSTRONG_QUEUE_PROC_PATTERN:-18_run_v080|17_run_compression|16_launch_cloud|15_run_real|12_run_omega|pytest|runpodctl}"
TASK_ID="${ARMSTRONG_QUEUE_TASK_ID:-pending-check}"
CHECK_ONLY=0
LOCK_HELD=0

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

# Open in append mode so we do NOT truncate an active holder's metadata before flock.
exec 9>>"$LOCK_FILE"
if ! flock -n 9; then
  holder="$(tr '\n' ' ' <"$LOCK_FILE" 2>/dev/null || true)"
  echo "NOOP: worker already running (lock held: ${LOCK_FILE}${holder:+; ${holder}})"
  exit 0
fi

LOCK_HELD=1
trap cleanup EXIT INT TERM

if [[ "${ARMSTRONG_SKIP_PROC_CHECK:-0}" != "1" ]]; then
  active_procs="$(
    ps -eo pid=,args= | ARMSTRONG_MATCH_PAT="$PROC_PATTERN" awk -v self="$$" -v parent="$PPID" '
      BEGIN { pat = ENVIRON["ARMSTRONG_MATCH_PAT"] }
      $1 != self && $1 != parent && $0 !~ /run_queue_tick_lock\.sh/ && $0 ~ pat {
        print $0
      }
    ' || true
  )"
  if [[ -n "$active_procs" ]]; then
    echo "NOOP: active Armstrong pipeline process detected; skipping tick."
    echo "$active_procs"
    exit 0
  fi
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
