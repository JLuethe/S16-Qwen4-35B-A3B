#!/usr/bin/env bash
# Run as the account that owns the weights. Only unit installation needs sudo.
set -euo pipefail
repo=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "${AI_ROOT:-$HOME/local-ai/qwen4-cpu}")
user=$(id -un)
[[ $EUID -ne 0 ]] || { echo "Run this as the account that owns the model." >&2; exit 1; }
[[ $root =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo "Use an install path with letters, digits, /, ., _ or -." >&2; exit 1; }
[[ -x "$root/llama-tuned/build/bin/llama-server" ]] || { echo "Run ./prepare.sh tuned first." >&2; exit 1; }
for part in 00001 00002; do
  [[ -s "$root/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-$part-of-00002.gguf" ]] || { echo "Run ./prepare.sh weights first." >&2; exit 1; }
done
install -m 755 "$repo/run-server" "$root/run-server"
if [[ ! -e "$root/settings" ]]; then install -m 644 "$repo/settings.example" "$root/settings"; fi
unit=$(mktemp)
trap 'rm -f "$unit"' EXIT
cat > "$unit" <<UNIT
[Unit]
Description=Local Qwen4 CPU chat on loopback

[Service]
User=$user
WorkingDirectory=$root
ExecStart=$root/run-server
LimitMEMLOCK=40G
NoNewPrivileges=yes
Restart=always
RestartSec=3
TimeoutStopSec=60
UNIT
sudo install -m 644 "$unit" /etc/systemd/system/qwen4-cpu.service
sudo systemctl daemon-reload
sudo systemctl restart qwen4-cpu.service
