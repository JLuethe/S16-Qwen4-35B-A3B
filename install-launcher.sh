#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "${AI_ROOT:-$HOME/local-ai/qwen4-cpu}")
[[ $root =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo "Use a simple install path as documented." >&2; exit 1; }
apps=${XDG_DATA_HOME:-$HOME/.local/share}/applications
mkdir -p "$apps"
install -m 755 "$repo/open-chat" "$root/open-chat"
cat > "$apps/qwen4-cpu.desktop" <<ENTRY
[Desktop Entry]
Type=Application
Name=Local Qwen Chat
Comment=Start Qwen4 on this computer and open its chat
Exec=$root/open-chat
Icon=applications-science
Categories=Utility;
Terminal=false
ENTRY
