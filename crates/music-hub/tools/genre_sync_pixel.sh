#!/usr/bin/env bash
# DESC: push the music hub's genre side files (comrade ~/.local/share/shader-backdrop/genre_v1) to the Pixel
#       (~/.shader/genre_v1), only for packs the phone has (~/.shader/features_v2), plus labels.json. Safe to re-run:
#       rsync sends only new / changed files and never deletes. Run tools/genre_export.py first.
# ARGS: [--dry-run]
# TAGS: music-hub genre pixel sync
set -euo pipefail
SRC="$HOME/.local/share/shader-backdrop/genre_v1"
HOST="${PIXEL_SSH:-phone}"   # ssh target of the phone (Termux sshd), e.g. a Host alias
SSH="ssh -p 8022 -o ConnectTimeout=15"
DRY=""
[ "${1:-}" = "--dry-run" ] && DRY="--dry-run"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/phone_packs.txt" "$tmp/files.txt"; rmdir "$tmp"' EXIT
# the phone's pack names (a directory listing: a few hundred KB, not a pull of data)
timeout 120 $SSH "$HOST" 'cd ~/.shader/features_v2 && ls' > "$tmp/phone_packs.txt"
echo labels.json > "$tmp/files.txt"
sed -n 's/\.npz$//p' "$tmp/phone_packs.txt" | while IFS= read -r stem; do
  if [ -f "$SRC/$stem.gnr" ]; then printf '%s.gnr\n' "$stem"; fi
done >> "$tmp/files.txt"
n=$(($(wc -l < "$tmp/files.txt") - 1))
echo "phone packs: $(grep -c '\.npz$' "$tmp/phone_packs.txt"), with a side file on comrade: $n"
timeout 120 $SSH "$HOST" 'mkdir -p ~/.shader/genre_v1'
timeout 1800 rsync -a $DRY --stats --files-from="$tmp/files.txt" -e "$SSH" "$SRC/" "$HOST:.shader/genre_v1/" | grep -E "Number of (regular )?files transferred|Total transferred file size" || true
