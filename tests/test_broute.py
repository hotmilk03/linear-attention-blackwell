"""Decision-level check of the B > 1 router (kda_b200/broute.py) against the reference decisions in tests/ref/broute.json.gz: the
scoreboard rows, every B > 1 key of the measured tables, and 220 seeded random length profiles x H 4 / 8 / 16 / 32 / 64 / 96 x h0
random / zero / mixed / absent (B > 1 rows only); for the default rule (tail) and for brule='t0'.  Pure python, no GPU.
  python tests/test_broute.py [tests/ref/broute.json.gz]"""
import gzip
import importlib.util
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for k in ("KDA_BRULE", "KDA_BRULE_MR"):
    os.environ.pop(k, None)
_sp = importlib.util.spec_from_file_location("broute", ROOT / "kda_b200" / "broute.py")     # pure python: no torch import
BR = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(BR)

ref = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "tests" / "ref" / "broute.json.gz")
rows = [r for r in json.load(gzip.open(ref, "rt"))["rows"] if len(r["lens"]) > 1]     # B = 1 calls: routes.json / routes_wide.json
bad = 0
for r in rows:
    h0 = r["h0"] != "absent"
    a = BR.route(r["lens"], r["H"], h0)["arm"]
    t = BR.route(r["lens"], r["H"], h0, brule="t0")["arm"]
    if (a, t) != (r["arm"], r["t0"]):
        bad += 1
        if bad <= 10:
            print("DIFF", r["src"], r["lens"][:8], r["H"], r["h0"], "got", a, t, "want", r["arm"], r["t0"])
nprof = len({r["src"] for r in rows if r["src"].startswith("random")})
print(f"BROUTE {len(rows) - bad}/{len(rows)} B > 1 decisions equal ({nprof} random profiles x H {sorted({r['H'] for r in rows})})")
sys.exit(1 if bad else 0)
