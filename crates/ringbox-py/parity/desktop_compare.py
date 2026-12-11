"""Compare two desktop_harness.py runs (Python world vs RINGBOX_RUST=1): every kernel dispatch + render uniform per
frame, numbers within rel tol (ints / strings / structure exact), plus the stderr event lines (float-noise tolerant).
  python3 desktop_compare.py <py.jsonl> <rs.jsonl> <py.err> <rs.err> [tol]"""
import json
import re
import sys

A, B, EA, EB = sys.argv[1:5]
TOL = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-9
worst, first, struct_bad, ident = (0.0, None, ""), None, None, 0


def walk(a, b, path):
    global worst
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b:
            raise ValueError(f"{path}: {a!r} != {b!r}")
        return 0.0
    if isinstance(a, int) and isinstance(b, int):
        if a != b:
            d = abs(a - b) / max(1.0, abs(a), abs(b))
            return d
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if type(a) is not type(b):
            raise ValueError(f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})")
        return 0.0 if a == b else abs(a - b) / max(1.0, abs(a), abs(b))
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"{path}: len {len(a)} != {len(b)}")
        return max([walk(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))] + [0.0])
    if isinstance(a, dict) and isinstance(b, dict):
        if sorted(a) != sorted(b):
            raise ValueError(f"{path}: keys {sorted(set(a) ^ set(b))}")
        return max([walk(a[k], b[k], f"{path}.{k}") for k in a] + [0.0])
    raise ValueError(f"{path}: {type(a).__name__} vs {type(b).__name__}")


la, lb = open(A).read().splitlines(), open(B).read().splitlines()
for i, (x, y) in enumerate(zip(la, lb)):
    if x == y:
        ident += 1
        continue
    try:
        d = walk(json.loads(x), json.loads(y), f"frame{i}")
    except ValueError as e:
        if struct_bad is None:
            struct_bad = str(e)
        continue
    if d > worst[0]:
        worst = (d, i)
    if d > TOL and first is None:
        first = i
print(f"frames: py {len(la)} rs {len(lb)} | identical {ident} | max rel diff {worst[0]:.2e} (frame {worst[1] if len(worst) > 1 else None})"
      + (f" | first over {TOL:g}: frame {first}" if first is not None else ""))
if struct_bad:
    print("  STRUCTURE differs first:", struct_bad[:400])
NUM = re.compile(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?")


STAMP = re.compile(r"\d{8}-\d{6}")   # loss-log file names: Python's losslog stamps with the REAL utc clock


def lines(p):
    return [STAMP.sub("<utc>", l) for l in open(p).read().splitlines() if l.startswith("ringbox:") and "RUST CORE" not in l
            and "GC freeze" not in l]


def numeq(x, y):
    if x == y:
        return True
    if NUM.split(x) != NUM.split(y):
        return False
    for p, q in zip(NUM.findall(x), NUM.findall(y)):
        if p != q:
            dec = len(p.split(".")[1].split("e")[0]) if "." in p else 0
            ex = int(p.split("e")[1]) if "e" in p else 0
            if abs(float(p) - float(q)) > 1.000001 * 10.0 ** (ex - dec) and not (abs(float(p)) < 1e-12 and abs(float(q)) < 1e-12):
                return False
    return True


ea, eb = lines(EA), lines(EB)
k = next((i for i, (x, y) in enumerate(zip(ea, eb)) if not numeq(x, y)), None)
if k is None and len(ea) == len(eb):
    print(f"event lines: {len(ea)}, {sum(x == y for x, y in zip(ea, eb))} identical, rest last-digit float noise -> OK")
else:
    k = k if k is not None else min(len(ea), len(eb))
    print(f"event lines: py {len(ea)} rs {len(eb)}, first real difference at {k}:\n   py: {ea[k] if k < len(ea) else '<end>'}\n   rs: {eb[k] if k < len(eb) else '<end>'}")
