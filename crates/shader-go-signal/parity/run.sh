#!/usr/bin/env bash
# Parity: Rust shader-go-signal vs the Python original (reference/comrade/shader-go-signal + nowplaying.py).
# Nothing is written to the phone: --selftest and --replay are offline; --dry-run prints instead of sending;
# --once only asks the phone's clock (the remote loop writes only on "w ..." lines, --once never sends one).
#   1 --selftest                         output byte-identical
#   2 --replay (scripted, 3 seeds x 100 cases per kind): GoSignal messages go/pause/resume/seek/stop + start/resume
#     lines, NowPlaying._tick state machine, playerctl _parse/identity keys, PhoneClock.measure/write offset maths
#     over a scripted ssh shell + clock -> byte-identical JSON lines
#   3 live --dry-run, both at once for 12 s on whatever comrade plays: same lines; ms timestamps within 50 ms
#   4 live --once (phone clock offset), both: within 25 ms of each other (two separate measurements)
# Usage: parity/run.sh     (SKIP_LIVE=1 skips 3 + 4). Outputs: parity-out/comrade/shader-go-signal/<stamp>/
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../.." && pwd)"
PY="${PY:-python3}"   # needs numpy
REF="$WS/reference/comrade/shader-go-signal"
export CARGO_TARGET_DIR="$WS/target-comrade-tools"
BIN="$CARGO_TARGET_DIR/release/shader-go-signal"
O="$WS/parity-out/comrade/shader-go-signal/$(date +%Y%m%d-%H%M%S)"
mkdir -p -- "$O"
(cd "$WS" && cargo build --release -q -p shader-go-signal && cargo test --release -q -p shader-go-signal 2>&1 | tail -1)
fail=0

"$PY" "$REF" --selftest >"$O/selftest.py" 2>&1; a=$?
"$BIN" --selftest >"$O/selftest.rs" 2>&1; b=$?
if [ $a = $b ] && cmp -s "$O/selftest.py" "$O/selftest.rs"; then
  echo "OK   --selftest: byte-identical ($(wc -l <"$O/selftest.rs") lines, exit $a, $(tail -1 "$O/selftest.rs"))"
else echo "FAIL --selftest (exit py $a rs $b)"; diff "$O/selftest.py" "$O/selftest.rs"; fail=1; fi

for seed in 1 2 3; do
  "$PY" "$HERE/py_replay.py" gen $seed 100 >"$O/scen$seed.json"
  "$PY" "$HERE/py_replay.py" run "$O/scen$seed.json" >"$O/replay$seed.py"
  "$BIN" --replay "$O/scen$seed.json" >"$O/replay$seed.rs"
  if cmp -s "$O/replay$seed.py" "$O/replay$seed.rs"; then
    msgs=$(grep -o '"msg": "[a-z]*' "$O/replay$seed.py" | sed 's/.*"//' | sort | uniq -c | tr -s ' ' | tr '\n' ',')
    echo "OK   --replay seed $seed: byte-identical ($(wc -l <"$O/replay$seed.py") lines; messages:$msgs" \
         "resumes $(grep -c 'resume  ' "$O/replay$seed.py"), clock offsets $(grep -c '"printed": \["clock offset' "$O/replay$seed.py"))"
  else echo "FAIL --replay seed $seed"; diff "$O/replay$seed.py" "$O/replay$seed.rs" | head -20; fail=1; fi
done

if [ "${SKIP_LIVE:-0}" != 1 ]; then
  timeout 12 "$PY" -u "$REF" --dry-run >"$O/dry.py" 2>&1 &
  timeout 12 "$BIN" --dry-run >"$O/dry.rs" 2>&1
  wait
  "$PY" - "$O/dry.py" "$O/dry.rs" <<'EOF' || fail=1
import re, sys
a, b = (open(p).read().splitlines() for p in sys.argv[1:3])
num = re.compile(r"\b1[0-9]{12}\b")
same = [num.sub("<ms>", x) for x in a] == [num.sub("<ms>", x) for x in b]
diffs = [abs(int(x) - int(y)) for la, lb in zip(a, b) for x, y in zip(num.findall(la), num.findall(lb))]
ok = same and all(d <= 50 for d in diffs)
print(f"{'OK  ' if ok else 'FAIL'} live --dry-run 12 s: {len(a)}/{len(b)} lines, same text with ms masked: {same}, "
      f"max ms diff {max(diffs) if diffs else 0} (live timing)")
for x in b:
    print("       rs |", x)
sys.exit(0 if ok else 1)
EOF
  p=$("$PY" "$REF" --once); r=$("$BIN" --once)
  "$PY" - "$p" "$r" <<'EOF' || fail=1
import re, sys
f = lambda s: float(re.search(r"clock offset ([-+0-9.]+) ms", s).group(1)) if "clock offset" in s else None
a, b = f(sys.argv[1]), f(sys.argv[2])
ok = a is not None and b is not None and abs(a - b) <= 25
print(f"{'OK  ' if ok else 'FAIL'} live --once: py '{sys.argv[1]}' | rs '{sys.argv[2]}'")
sys.exit(0 if ok else 1)
EOF
fi
echo "outputs: $O"
[ $fail = 0 ] && echo "PARITY PASS shader-go-signal" || echo "PARITY FAIL shader-go-signal"
exit $fail
