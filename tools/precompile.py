"""Precompile every routed arm's CuTe-DSL kernels for sm_100a on any CUDA GPU (spoofed B200) and pack them for the box.
  CUTE_DSL_ARCH=sm_100a python tools/precompile.py <stage dir> [out.tgz] [--cells=all|routes|old|abl] [--ladders=bench/axes.json] [spec ...]
(routes = the B = 1 cells of routes.json, old = routes_old.json, abl = every arm of the ablation ladders bench/ladders.json with its
row's denominator and ctrl; all = routes + old; one stage dir can take several runs, the last packs every object)
The stage dir becomes FLASHINFER_WORKSPACE_BASE's JIT cache; out.tgz (default <stage>/kda_b200_cache.tgz) is installed on the B200 with
jit.cache_install(tgz) before the first call (that function checks sources, codegen stack and arch against the manifest)."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
stage = pathlib.Path(sys.argv[1]).resolve()
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(stage))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import torch  # noqa: E402
from kda_b200 import arms as AR, jit  # noqa: E402

out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else stage / "kda_b200_cache.tgz"
only = {x for x in sys.argv[3:] if not x.startswith("--cells=") and not x.startswith("--ladders=")}
LADDER_FILE = ([x.split("=", 1)[1] for x in sys.argv[3:] if x.startswith("--ladders=")] or [str(ROOT / "bench" / "ladders.json")])[0]
which = ([x.split("=", 1)[1] for x in sys.argv[3:] if x.startswith("--cells=")] or ["all"])[0]
assert which in ("all", "routes", "old", "abl"), which
jit.spoof_b200()
torch.cuda.set_stream(torch.cuda.Stream())
jit.install_hook("precompile")
import inputs as IN  # noqa: E402
import kda_b200  # noqa: E402
import specs as SPECS  # noqa: E402
errs = 0
cells = ([dict(c, lens=[c["T"]], h0="random") for c in AR.ROUTES] if which in ("all", "routes") else []) + \
    ([dict(c, T=sum(c["lens"])) for c in AR.ROUTES_OLD] if which in ("all", "old") else [])
if which == "abl":
    import json
    seen = set()
    for r in json.loads(pathlib.Path(LADDER_FILE).read_text())["rows"]:
        for spec in [r["denominator"]] + [s["spec"] for s in r["steps"]] + [r["ctrl"]]:
            k = (tuple(r["lens"]), r["H"], r["h0"], spec)
            if k not in seen:
                seen.add(k)
                cells.append(dict(lens=r["lens"], T=sum(r["lens"]), H=r["H"], h0=r["h0"], spec=spec))
for c in cells:
    if only and c["spec"] not in only:
        continue
    (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(c["lens"], c["H"], c["h0"])
    n0 = len(jit.CACHE_EV)
    try:
        kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if c["h0"] == "absent" else st0, spec=SPECS.resolve(c["spec"]), cu_seqlens=c["lens"],
                           h0=c["h0"] != "absent")()
        torch.cuda.synchronize()
        err = None
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"[:300]
        errs += 1
    ev = jit.CACHE_EV[n0:]
    for F in jit.loaded_forks():                     # per-shape workspaces freed after every cell (kernels stay cached)
        AR.reset_row(F)
    torch.cuda.empty_cache()
    shape = f"T{c['T']}" if len(c["lens"]) == 1 else "+".join(map(str, c["lens"]))
    print(f"H{c['H']} {shape} h0 {c['h0']} {c['spec']}: {len(ev)} kernels, {sum(not e['hit'] for e in ev)} compiled"
          f" {sum(e.get('s', 0) for e in ev):.0f} s" + (f"  ERROR {err}" if err else ""), flush=True)
kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
man = jit.cache_pack(stage, out, kern)
print(f"PRECOMPILE {len(kern)} kernels -> {out} (arch {man['arch']}); errors {errs}")
sys.exit(1 if errs else 0)
