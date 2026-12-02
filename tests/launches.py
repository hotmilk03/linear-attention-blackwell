"""Launch log of this package on every cell of a reference log (tests/ref/launches_<group>.json.gz), in the same order and with the
same number of calls per cell, dry mode (spoofed B200; CuTe kernels no-ops; raw-CUDA back ends real on this GPU: RTX 5090 or B200).
  CUTE_DSL_ARCH=sm_100a python tests/launches.py tests/ref/launches_sf.json.gz out.json      (groups sf / ph / cph / old)
  python tests/compare.py launches tests/ref/launches_sf.json.gz out.json"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))
import launchlog as LL  # noqa: E402
LL.install()
import torch  # noqa: E402
from kda_b200 import jit  # noqa: E402

ref_path, out = sys.argv[1:3]
import gzip  # noqa: E402
ref = json.load((gzip.open if ref_path.endswith('.gz') else open)(ref_path, 'rt'))
jit.spoof_b200()
torch.cuda.set_stream(torch.cuda.Stream())
jit.install_hook("check")
import inputs as IN  # noqa: E402
import kda_b200  # noqa: E402
res = []
for r in ref:
    H, T, spec = r["H"], r["T"], r["spec"]
    ncall = max(1, sum(1 for x in r["launches"] if x["kind"] == "fwd"))
    old_row = "lens" in r                                   # launches_old: B >= 1 rows with an h0 mode (random / zero / mixed / absent)
    if old_row:
        (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(r["lens"], H, r["h0"])
    else:
        (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_inputs(T, H, True)
    n0 = len(LL.LOG)
    err = c = None
    try:
        if old_row:
            c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if r["h0"] == "absent" else st0, spec=spec, cu_seqlens=r["lens"],
                                   h0=r["h0"] != "absent")
        else:
            c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, st0, spec=spec)
        for _ in range(ncall):
            c()
        torch.cuda.synchronize()
    except Exception as ex:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        err = f"{type(ex).__name__}: {ex}"[:300]
    res.append(dict(H=H, T=T, spec=spec, error=err, launches=LL.LOG[n0:]))
    if old_row:                                             # the scoreboard harness frees both modules' per-row workspaces after a row
        from kda_b200 import arms as AR
        for F in jit.loaded_forks():
            AR.reset_row(F)
        c = None
        torch.cuda.empty_cache()
json.dump(res, open(out, "w"))
print("EQUIV NEW", len(res), "cells", sum(1 for r in res if r["error"]), "errors", sum(len(r["launches"]) for r in res), "launches")
