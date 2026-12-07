"""Decision-level check of the B > 1 router (kda_b200/batch.py) against the reference decisions in tests/ref/batch.json.gz: the
scoreboard rows, every B > 1 key of the measured tables, and 220 seeded random length profiles x H 4 / 8 / 16 / 32 / 64 / 96 x h0
random / zero / mixed / absent (B > 1 rows only); for the default rule (tail) and for brule='t0'.  Pure python, no GPU.
  python tests/test_batch.py [tests/ref/batch.json.gz]"""
import gzip
import importlib.util
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for k in ("KDA_BRULE", "KDA_BRULE_MR", "KDA_PKH_HYB", "KDA_PKH_RA", "KDA_PKH_RA_H"):
    os.environ.pop(k, None)
os.environ["KDA_PKH"] = "0"   # the reference decisions predate PKH (default-on since pkh2): compare with it forced off
_sp = importlib.util.spec_from_file_location("batch", ROOT / "kda_b200" / "batch.py")     # pure python: no torch import
BR = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(BR)

ref = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "tests" / "ref" / "batch.json.gz")
rows = [r for r in json.load(gzip.open(ref, "rt"))["rows"] if len(r["lens"]) > 1]     # B = 1 calls: routes.json / routes_old.json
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
print(f"BATCH {len(rows) - bad}/{len(rows)} B > 1 decisions equal ({nprof} random profiles x H {sorted({r['H'] for r in rows})})")
# pkh3: KDA_PKH=0 turns the hybrid-domain extension off too (env KDA_PKH_HYB=1 / pkh_hyb=True cannot bring it back)
os.environ["KDA_PKH_HYB"] = "1"
bad_h = sum(1 for r in rows if (BR.route(r["lens"], r["H"], r["h0"] != "absent")["arm"],
                                BR.route(r["lens"], r["H"], r["h0"] != "absent", pkh_hyb=True)["arm"]) != (r["arm"], r["arm"]))
os.environ.pop("KDA_PKH_HYB")
print(f"BATCH KDA_PKH=0 with KDA_PKH_HYB=1 / pkh_hyb=True: {len(rows) - bad_h}/{len(rows)} decisions equal (PKH fully off)")
# pkh4: KDA_PKH=0 turns PKH-RAH off too (default-on since pkh4a1 / pkh4a2; env KDA_PKH_RA=1 / pkh_ra=True cannot bring it back)
os.environ["KDA_PKH_RA"] = "1"
bad_r = sum(1 for r in rows if (BR.route(r["lens"], r["H"], r["h0"] != "absent")["arm"],
                                BR.route(r["lens"], r["H"], r["h0"] != "absent", pkh_ra=True)["arm"]) != (r["arm"], r["arm"]))
os.environ.pop("KDA_PKH_RA")
print(f"BATCH KDA_PKH=0 with KDA_PKH_RA=1 / pkh_ra=True: {len(rows) - bad_r}/{len(rows)} decisions equal (PKH fully off)")
sys.exit(1 if bad or bad_h or bad_r else 0)
