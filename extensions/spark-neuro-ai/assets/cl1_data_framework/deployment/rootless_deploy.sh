#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOST="${CL1_SSH_HOST:-labuser@cl1-2544-149.corticalcloud}"
BASE="${CL_EXPORT_BASE:-/home/labuser/cl-export}"

ssh_args=(-o StrictHostKeyChecking=accept-new)
rsync_ssh=(ssh "${ssh_args[@]}")
printf -v rsync_ssh_cmd "%q " "${rsync_ssh[@]}"

ssh "${ssh_args[@]}" "$HOST" "mkdir -p '$BASE' ~/.config/cl-export ~/.local/state/cl-export '$BASE/logs' && chmod 700 ~/.config/cl-export ~/.local/state/cl-export '$BASE/logs'"
rsync -az --delete -e "$rsync_ssh_cmd" "$ROOT/cl1_data_framework/" "$HOST:$BASE/cl1_data_framework/"
ssh "${ssh_args[@]}" "$HOST" "set -e; chmod +x '$BASE/cl1_data_framework/deployment/rootless_runner.sh' '$BASE/cl1_data_framework/deployment/rootless_control.sh'; python3 -m pip install --user boto3 >/tmp/cl-export-pip.log 2>&1 || { cat /tmp/cl-export-pip.log; exit 1; }; PYTHONPATH='$BASE' python3 - <<'PY'
import importlib
for name in ['h5py', 'boto3', 'cl', 'cl1_data_framework']:
    importlib.import_module(name)
    print(f'{name}=ok')
PY"
ssh "${ssh_args[@]}" "$HOST" "set -e; if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active default.target >/dev/null 2>&1; then mkdir -p ~/.config/systemd/user; cp '$BASE/cl1_data_framework/deployment/cl-export-rootless.service' ~/.config/systemd/user/cl-export-rootless.service; systemctl --user daemon-reload; systemctl --user enable cl-export-rootless.service >/dev/null; echo 'user_systemd=enabled'; else echo 'user_systemd=unavailable'; fi"
echo "rootless deploy complete. Configure ~/.config/cl-export/.env, then run:"
echo "  ssh $HOST 'systemctl --user start cl-export-rootless.service'"
