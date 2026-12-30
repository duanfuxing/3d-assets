#!/usr/bin/env bash
# Generate systemd units without replacing existing host services.
set -euo pipefail
role=${1:?api, worker, tagger or backup}
case "$role" in api|worker|tagger|backup) ;; *) exit 2 ;; esac
root=${ASSET_ROOT:-/opt/3d-asset-service/current}
user=${ASSET_USER:-asset3d}
[[ "$root" =~ ^/[a-zA-Z0-9_./-]+$ && "$user" =~ ^[a-z_][a-z0-9_-]+$ ]] || exit 2
mkdir -p var/units
file=var/units/asset3d-$role.service
python_path="$root/.venv/bin/python"
if [[ "$role" == tagger ]]; then python_path="$root/var/tagger/venv/bin/python"; fi
cat > "$file" <<EOF
[Unit]
Description=3D Asset Service ($role)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=120
StartLimitBurst=6

[Service]
User=$user
WorkingDirectory=$root
ExecStart=$python_path $root/deploy/production.py $role /run/secrets/asset3d-$role
UMask=0077
NoNewPrivileges=yes
ProtectSystem=full
PrivateTmp=yes
TimeoutStopSec=120
KillMode=mixed
EOF
if [[ "$role" == backup ]]; then
cat >> "$file" <<EOF
Type=oneshot
TimeoutStartSec=1h
EOF
cat > var/units/asset3d-backup.timer <<EOF
[Unit]
Description=Encrypted backup of the 3D asset database
[Timer]
OnCalendar=*-*-* 03:00:00 UTC
Persistent=true
RandomizedDelaySec=180
[Install]
WantedBy=timers.target
EOF
else
cat >> "$file" <<EOF
Type=simple
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
fi
echo "$file"
