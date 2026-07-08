#!/usr/bin/env bash
set -euo pipefail

HOST="${CL1_SSH_HOST:-labuser@cl1-2544-149.corticalcloud}"
SOCKET="${CL1_KEEPALIVE_SOCKET:-$HOME/.ssh/cl1-2544-149-cl-export.sock}"

ssh_args=(
  -o StrictHostKeyChecking=accept-new
  -o ServerAliveInterval=60
  -o ServerAliveCountMax=3
  -o ControlMaster=yes
  -S "$SOCKET"
)

case "${1:-status}" in
  start)
    if ssh -S "$SOCKET" -O check "$HOST" >/dev/null 2>&1; then
      echo "keepalive=active socket=$SOCKET"
      exit 0
    fi
    rm -f "$SOCKET"
    ssh "${ssh_args[@]}" -fN "$HOST"
    ssh -S "$SOCKET" -O check "$HOST"
    echo "keepalive=started socket=$SOCKET"
    ;;
  stop)
    ssh -S "$SOCKET" -O exit "$HOST" >/dev/null 2>&1 || true
    rm -f "$SOCKET"
    echo "keepalive=stopped"
    ;;
  status)
    if ssh -S "$SOCKET" -O check "$HOST" >/dev/null 2>&1; then
      echo "keepalive=active socket=$SOCKET"
    else
      echo "keepalive=inactive socket=$SOCKET"
      exit 1
    fi
    ;;
  *)
    echo "usage: $0 {start|stop|status}" >&2
    exit 2
    ;;
esac
