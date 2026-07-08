#!/usr/bin/env bash
set -euo pipefail

BASE="${CL_EXPORT_BASE:-$HOME/cl-export}"
STATE_DIR="${CL_EXPORT_STATE_DIR:-$HOME/.local/state/cl-export}"
LOG_DIR="${CL_EXPORT_LOG_DIR:-$BASE/logs}"
PID_FILE="$STATE_DIR/runner.pid"
RUNNER="$BASE/cl1_data_framework/deployment/rootless_runner.sh"
LOG_FILE="$LOG_DIR/rootless_runner.log"

mkdir -p "$STATE_DIR" "$LOG_DIR"
chmod 700 "$STATE_DIR" "$LOG_DIR"

is_running() {
  [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

case "${1:-status}" in
  start)
    if is_running; then
      echo "runner=active pid=$(cat "$PID_FILE")"
      exit 0
    fi
    nohup "$RUNNER" loop >>"$LOG_FILE" 2>&1 &
    echo "$!" > "$PID_FILE"
    sleep 1
    if is_running; then
      echo "runner=started pid=$(cat "$PID_FILE") log=$LOG_FILE"
    else
      echo "runner=failed log=$LOG_FILE" >&2
      exit 1
    fi
    ;;
  stop)
    if is_running; then
      kill "$(cat "$PID_FILE")"
      echo "runner=stopped pid=$(cat "$PID_FILE")"
    else
      echo "runner=inactive"
    fi
    rm -f "$PID_FILE"
    ;;
  restart)
    "$0" stop || true
    "$0" start
    ;;
  once)
    "$RUNNER" once
    ;;
  assay-once)
    "$RUNNER" assay-once
    ;;
  status)
    if is_running; then
      echo "runner=active pid=$(cat "$PID_FILE")"
    else
      echo "runner=inactive"
    fi
    echo "base=$BASE"
    echo "state_dir=$STATE_DIR"
    echo "log=$LOG_FILE"
    tail -40 "$LOG_FILE" 2>/dev/null || true
    ;;
  logs)
    tail -n "${2:-120}" "$LOG_FILE" 2>/dev/null || true
    ;;
  *)
    echo "usage: $0 {start|stop|restart|once|assay-once|status|logs [n]}" >&2
    exit 2
    ;;
esac
