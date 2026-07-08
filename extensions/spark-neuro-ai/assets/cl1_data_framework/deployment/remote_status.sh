#!/usr/bin/env bash
set -euo pipefail

HOST="${CL1_SSH_HOST:-labuser@cl1-2544-149.corticalcloud}"
KEY="${CL1_SSH_KEY:-auto}"
RUN_EXPORT="${CL1_RUN_EXPORT_CHECK:-0}"

ssh_args=(-o StrictHostKeyChecking=accept-new)
if [ "$KEY" != "auto" ] && [ -n "$KEY" ]; then
  ssh_args=(-i "$KEY" -o IdentitiesOnly=yes "${ssh_args[@]}")
fi

ssh "${ssh_args[@]}" "$HOST" "sudo env CL1_RUN_EXPORT_CHECK='$RUN_EXPORT' bash -s" <<'REMOTE'
set -euo pipefail

echo "== host =="
hostname
date -Is
python3 --version

echo "== install =="
test -d /opt/cl-export/cl1_data_framework && echo "package=present" || echo "package=missing"
test -d /data/recordings && echo "recordings_dir=present" || echo "recordings_dir=missing"
test -d /var/lib/cl-export && echo "state_dir=present" || echo "state_dir=missing"

echo "== secret file =="
if [ -f /etc/cl-export/.env ]; then
  stat -c 'env_file=%n mode=%a owner=%U group=%G' /etc/cl-export/.env
  set -a
  # shellcheck disable=SC1091
  . /etc/cl-export/.env
  set +a
  test -n "${COS_ACCESS_KEY_ID:-}" && echo "COS_ACCESS_KEY_ID=set" || echo "COS_ACCESS_KEY_ID=missing"
  test -n "${COS_SECRET_ACCESS_KEY:-}" && echo "COS_SECRET_ACCESS_KEY=set" || echo "COS_SECRET_ACCESS_KEY=missing"
  echo "COS_BUCKET=${COS_BUCKET:-cl1-real-recordings}"
else
  echo "env_file=missing"
fi

echo "== python imports =="
PYTHONPATH=/opt/cl-export python3 - <<'PY'
import importlib
for name in ["h5py", "boto3", "cl1_data_framework", "cl1_data_framework.ibm_cos"]:
    importlib.import_module(name)
    print(f"{name}=ok")
try:
    import cl
except Exception as exc:
    print(f"cl=unavailable:{type(exc).__name__}:{exc}")
else:
    print("cl=ok")
PY

echo "== systemd =="
systemctl is-enabled cl-collect-rest.timer cl-export.timer || true
systemctl is-active cl-collect-rest.timer cl-export.timer || true
systemctl list-timers cl-collect-rest.timer cl-export.timer --no-pager || true
systemctl status cl-collect-rest.timer cl-export.timer --no-pager --lines=5 || true

echo "== recent collector/export logs =="
journalctl -u cl-collect-rest.service -u cl-export.service --since "24 hours ago" --no-pager -n 80 || true

echo "== local recordings/state =="
find /data/recordings -maxdepth 2 -type f \( -name '*.h5' -o -name '*.hdf5' -o -name '*.done' \) -printf '%TY-%Tm-%TdT%TH:%TM:%TS %s %p\n' 2>/dev/null | sort | tail -30 || true
if [ -f /var/lib/cl-export/uploaded.json ]; then
  PYTHONPATH=/opt/cl-export python3 - <<'PY'
import json
from pathlib import Path
p = Path("/var/lib/cl-export/uploaded.json")
state = json.loads(p.read_text())
uploaded = state.get("uploaded", {})
print(f"uploaded_count={len(uploaded)}")
for source, item in list(uploaded.items())[-10:]:
    print(f"uploaded source={source} key={item.get('key')} manifest={item.get('manifest_key')} at={item.get('uploaded_at')}")
PY
else
  echo "uploaded_state=missing"
fi

if [ "${CL1_RUN_EXPORT_CHECK:-0}" = "1" ]; then
  echo "== export check =="
  systemctl start cl-export.service
  journalctl -u cl-export.service -n 40 --no-pager
fi
REMOTE
