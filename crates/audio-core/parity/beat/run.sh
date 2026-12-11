#!/bin/bash
# Parity: audio-core beat::BeatTracker vs ShaderEditor's BeatTracker.java on recorded band rows (60 rows/s, 108 bands).
#   run.sh <dir with *.f32 row files> [script]      (make the row files with make_rows.py)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../../.." && pwd)
SRC=${BEATTRACKER_JAVA:-$HOME/builds/android/ShaderEditor/app/src/main/java/com/termux/shadereditor/beat/BeatTracker.java}
BIN=${BEAT_RUN:-$ROOT/target-audio/release/beat-run}
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
javac -d "$W/cls" "$SRC" "$HERE/BeatRun.java"
SCRIPT=${2:-}
for f in "$1"/*.f32; do
  java -cp "$W/cls" com.termux.shadereditor.beat.BeatRun "$f" 60 "$SCRIPT" > "$W/java.txt"
  "$BIN" "$f" 60 "$SCRIPT" > "$W/rust.txt"
  python3 - "$W/java.txt" "$W/rust.txt" "$(basename "$f")" <<'PY'
import sys
a = [[float(x) for x in l.split()] for l in open(sys.argv[1])]; b = [[float(x) for x in l.split()] for l in open(sys.argv[2])]
assert len(a) == len(b) and a, (len(a), len(b))
worst = max(abs(x - y) for r, s in zip(a, b) for x, y in zip(r, s))
print(f"{sys.argv[3]:40s} rows {len(a):6d}  worst abs difference {worst:.3e}  final bpm {60 / a[-1][1]:.1f} / {60 / b[-1][1]:.1f}")
PY
done
