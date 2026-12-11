"""Write the universal-signature stubs (todo!() bodies) for every top-level function of the reference modules into
src/sim/<region>.rs. Run once; porting agents then replace the bodies in their own file."""
import ast, os, sys
REF = sys.argv[1]; OUT = sys.argv[2]
REGIONS = [("p01_top", 1, 1028), ("p02_ring", 1029, 1844), ("p03_world", 1845, 2582), ("p04_modes", 2583, 3465),
           ("p05_star", 3466, 4451), ("p06_tools", 4452, 5141), ("p07_feed", 5142, 6140), ("p08_ships", 6141, 6760),
           ("p09_state", 6761, 7123), ("p10_step", 7124, 99999)]
MODS = [("sim/ctrl_ringbox_v2.mp/sim.py", None), ("sim/_lib/hand.py", "hand"), ("sim/_lib/kepler.py", "kepler"),
        ("sim/ctrl_ringbox_v2.mp/gravskin.py", "gravskin"), ("sim/ctrl_ringbox_v2.mp/losslog.py", "losslog"),
        ("sim/ctrl_ringbox_v2.mp/ringbrain.py", "ringbrain")]
HEAD = ("#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]\nuse crate::rb::{Api, Rb};\n"
        "use crate::value::{V, V3};\nuse crate::consts::*;\nuse crate::np;\nuse crate::pyfmt;\nuse crate::{dict, list, tup};\n\n")
files = {}
for path, mod in MODS:
    src = open(os.path.join(REF, path)).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        name = node.name if mod is None else f"{mod}_{node.name}"
        if mod is None:
            region = next(r for r, a, b in REGIONS if a <= node.lineno <= b)
        else:
            region = mod
        a = node.args
        params = [x.arg for x in a.posonlyargs + a.args]
        sig = ["&mut self"]
        for p in params:
            sig.append("api: &mut dyn Api" if p == "api" else f"{p}: &V")
        if a.vararg: sig.append(f"{a.vararg.arg}: &V")
        for k in a.kwonlyargs: sig.append(f"{k.arg}: &V")
        if a.kwarg: sig.append(f"{a.kwarg.arg}: &V")
        defline = lines[node.lineno - 1].strip()
        j = node.lineno
        while not defline.rstrip().endswith(":") and j < len(lines):
            defline += " " + lines[j].strip(); j += 1
        doc = ast.get_docstring(node)
        d = f"    /// `{defline}`  (reference line {node.lineno})\n"
        if doc:
            d += "".join(f"    /// {l}\n" for l in doc.splitlines()[:3])
        files.setdefault(region, []).append(
            f"{d}    pub fn {name}({', '.join(sig)}) -> V {{\n        todo!(\"{name}\")\n    }}\n")
for region, fns in files.items():
    with open(os.path.join(OUT, region + ".rs"), "w") as f:
        f.write(HEAD + "impl Rb {\n" + "\n".join(fns) + "}\n")
    print(region, len(fns))
