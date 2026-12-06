#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${INRIA:?}" "${DG:?}" "${STDC:?}"
mkdir -p runs/primary ~/.config/systemd/user
unit=~/.config/systemd/user/seg-primary.service
systemctl --user is-active --quiet seg-primary && { echo 'Already running'; exit 0; }
printf 'export PATH=%q INRIA=%q DG=%q STDC=%q LEGACY=%q\n' "$PATH" "$INRIA" "$DG" "$STDC" "${LEGACY:-$PWD/runs/mmcv-env/bin/python}" > runs/primary/env.sh
cat > "$unit" <<UNIT
[Unit]
Description=Segmentation primary benchmark
StartLimitIntervalSec=3600
StartLimitBurst=4
[Service]
WorkingDirectory=$PWD
ExecStart=/bin/bash -c 'source runs/primary/env.sh && exec bash scripts/primary.sh'
Restart=on-failure
RestartSec=120
[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now seg-primary.service
loginctl show-user "$USER" -p Linger
