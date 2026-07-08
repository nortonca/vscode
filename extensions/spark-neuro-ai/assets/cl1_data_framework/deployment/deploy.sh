#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOST="${CL1_SSH_HOST:-labuser@cl1-2544-149.corticalcloud}"
KEY="${CL1_SSH_KEY:-auto}"
REMOTE_TMP="${CL1_REMOTE_TMP:-/tmp/cl1-data-framework-deploy}"

ssh_args=(-o StrictHostKeyChecking=accept-new)
if [ "$KEY" != "auto" ] && [ -n "$KEY" ]; then
  ssh_args=(-i "$KEY" -o IdentitiesOnly=yes "${ssh_args[@]}")
fi

rsync_ssh=(ssh "${ssh_args[@]}")
printf -v rsync_ssh_cmd "%q " "${rsync_ssh[@]}"

ssh "${ssh_args[@]}" "$HOST" "rm -rf '$REMOTE_TMP' && mkdir -p '$REMOTE_TMP'"
rsync -az -e "$rsync_ssh_cmd" \
  "$ROOT/cl1_data_framework" \
  "$HOST:$REMOTE_TMP/"

ssh "${ssh_args[@]}" "$HOST" "sudo env CL1_REMOTE_TMP='$REMOTE_TMP' bash -s" <<'REMOTE'
set -euo pipefail
REMOTE_TMP="${CL1_REMOTE_TMP:-/tmp/cl1-data-framework-deploy}"

install -d -m 0755 /opt/cl-export
install -d -m 0755 /var/lib/cl-export
install -d -m 0700 /etc/cl-export
install -d -m 0755 /data/recordings
chown labuser:labuser /var/lib/cl-export /data/recordings

rm -rf /opt/cl-export/cl1_data_framework
cp -R "$REMOTE_TMP/cl1_data_framework" /opt/cl-export/
find /opt/cl-export/cl1_data_framework -type d -exec chmod 0755 {} +
find /opt/cl-export/cl1_data_framework -type f -exec chmod 0644 {} +

install -m 0644 /opt/cl-export/cl1_data_framework/deployment/cl-export.service /etc/systemd/system/cl-export.service
install -m 0644 /opt/cl-export/cl1_data_framework/deployment/cl-export.timer /etc/systemd/system/cl-export.timer
install -m 0644 /opt/cl-export/cl1_data_framework/deployment/cl-collect-rest.service /etc/systemd/system/cl-collect-rest.service
install -m 0644 /opt/cl-export/cl1_data_framework/deployment/cl-collect-rest.timer /etc/systemd/system/cl-collect-rest.timer
install -m 0644 /opt/cl-export/cl1_data_framework/deployment/cl-wgp-lite.service /etc/systemd/system/cl-wgp-lite.service

if [ -f /etc/cl-export/.env ]; then
  chown root:root /etc/cl-export/.env
  chmod 0600 /etc/cl-export/.env
else
  echo "Missing /etc/cl-export/.env. Create it from env.example with real COS HMAC values before enabling cl-export.timer." >&2
fi

python3 - <<'PY' >/dev/null 2>&1 || python3 -m pip install boto3 h5py >/dev/null || python3 -m pip install --break-system-packages boto3 h5py >/dev/null
import boto3
import h5py
PY
systemctl daemon-reload
systemctl enable --now cl-collect-rest.timer
if [ -f /etc/cl-export/.env ]; then
  systemctl enable --now cl-export.timer
fi

echo "Installed cl1_data_framework. WGP-lite is not timer-enabled; run: sudo systemctl start cl-wgp-lite.service"
REMOTE
