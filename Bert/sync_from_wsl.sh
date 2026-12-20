#!/usr/bin/env bash
set -euo pipefail

WIN_PROJECT="${WIN_PROJECT:-/mnt/c/Users/sierra/Documents/ESP32-S3-Bert-Kluster}"
WSL_PROJECT="${WSL_PROJECT:-$HOME/projects/ESP32-S3-Bert-Kluster}"
WSL_PRUNED="$WSL_PROJECT/Bert/pruned"
WIN_PRUNED="$WIN_PROJECT/Bert/pruned"

if [[ ! -d "$WIN_PROJECT" ]]; then
  echo "Windows project folder not found: $WIN_PROJECT" >&2
  exit 1
fi
if [[ ! -d "$WSL_PRUNED" ]]; then
  echo "WSL training output not found: $WSL_PRUNED" >&2
  exit 1
fi
mkdir -p "$WIN_PRUNED"

# Stream file contents through userspace. Some WSL/Windows mounts reject
# copy_file_range when cp copies large binary files directly.
while IFS= read -r -d '' src; do
  rel="${src#"$WSL_PRUNED"/}"
  dest="$WIN_PRUNED/$rel"
  mkdir -p "$(dirname "$dest")"
  tmp="$(mktemp "$(dirname "$dest")/.sync.XXXXXXXX")"
  if ! cat "$src" > "$tmp"; then
    rm -f "$tmp"
    echo "Copy failed: $rel" >&2
    exit 1
  fi
  if [[ "$(stat -c %s "$src")" != "$(stat -c %s "$tmp")" ]]; then
    rm -f "$tmp"
    echo "Copy size mismatch: $rel" >&2
    exit 1
  fi
  if ! mv -f "$tmp" "$dest"; then
    rm -f "$tmp"
    echo "Could not replace Windows file: $dest" >&2
    exit 1
  fi
done < <(find "$WSL_PRUNED" -type f -print0)

echo "WSL training outputs copied to Windows: $WIN_PRUNED"
echo "Only Bert/pruned was copied; Windows source files were left untouched."
