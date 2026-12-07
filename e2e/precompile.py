"""Build every CuTe kernel the e2e sweep's 'ours' backend needs (e2e/sweep.py), on any CUDA GPU with a spoofed B200, and pack them.
  CUTE_DSL_ARCH=sm_100a python e2e/precompile.py <stage dir> [out.tgz]
The pack (default <stage>/kda_b200_e2e_cache.tgz) goes to the box next to the shipped cache; jit.cache_install(tgz) installs it."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
stage = pathlib.Path(sys.argv[1]).resolve()
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(stage))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "e2e"))
import torch  # noqa: E402
from kda_b200 import arms as AR, jit  # noqa: E402

out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else stage / "kda_b200_e2e_cache.tgz"
jit.spoof_b200()
torch.cuda.set_stream(torch.cuda.Stream())
jit.install_hook("precompile")
import inputs as IN  # noqa: E402
import kda_b200  # noqa: E402
import ops as OPS  # noqa: E402
import sweep as SW  # noqa: E402
from models import MODELS, CALLS  # noqa: E402

cells = set()
P64 = lambda L: tuple(-(-int(x) // 64) * 64 for x in L)      # noqa: E731  sweep g's ours:pad64 layout
for model, tps, calls in SW.SUBLAYER + SW.SUBLAYER_G:
    for tp in tps:
        H = MODELS[model]["H"] // tp
        for c in calls:
            small = H % 8 and len(CALLS[c]) == 1 and AR.route_batch(list(CALLS[c]), H, True) is not None
            cells.add((tuple(CALLS[c]), H if small else -(-H // 8) * 8, None))
            if (model, tps, calls) in SW.SUBLAYER_G:
                cells.add((P64(CALLS[c]), -(-H // 8) * 8, None))
for s in SW.G0:                                                # gdn-port: the G0 GDN points' routed arms (H = H_v)
    h, t = s.split(":")
    hv = int(h.split("/")[1])
    lens = [int(t.split("x")[0])] * int(t.split("x")[1]) if "x" in t else [int(t)]
    cells.add((tuple(lens), hv, None))
# VERIFY (12-05 rah u-scale fix, e2e19): only the cells the fix's verification box runs -- every shipped RAH B = 1 arm on its (H, T) cell
# (hybrid_diag), the k8 control, the vLLM whole-model shapes (plugin v3: padded routes) and sweep g3's pad64k cells at H 32 / 16 / 8
VERIFY_DIAG = [((2048,), 32, "route:SRQH_lzf5dx_rahWTME_x5rnq1_w4"), ((2048,), 32, "route:rah_x5rnq1_w3"), ((2048,), 32, "route:x5rnq1_w3"),
               ((2048,), 32, "route:k8dhs"), ((8192,), 32, "route:SRQH_lzf5dx_rahWTME_x5rnq1_w4"), ((16384,), 32, "route:SRQH_lzf5dx_rahWTME_x5rnq1_w3"),
               ((2048,), 16, "route:lzf5dx_rahWTME_x5rnq1_w4"), ((8192,), 16, "cp:cp2SJ_lzf5dx_rahWTME_x5rnq1_w4"), ((8192,), 16, "route:k8dhs"),
               ((2048,), 8, "sf:3:onF:base"), ((8192,), 8, "sf:4:onF:p3x"), ((16384,), 8, "sf:4:on:p3x"), ((8192,), 8, "route:k8dhs"),
               ((8192,), 4, "ph:6u:1:2:1:il"), ((16384,), 4, "ph:8:1:2:1:il")]
if os.environ.get("PRECOMPILE_VERIFY"):
    import pack_inputs as PK
    from vllm_model import SCEN
    cells = set(VERIFY_DIAG)
    for sc in ("chunk2k", "chunk8k", "one2000", "one8100", "mixu8k", "pack16u"):
        pl, sp = PK.padded_route(SCEN[sc], 32)
        cells.add((tuple(pl), 32, sp))
    for H in (32, 16, 8):
        for n in (8100, 16100):
            pl, sp = PK.padded_route([n], H)
            cells.add((tuple(pl), H, sp))
if os.environ.get("PRECOMPILE_DIAG"):                          # e2e/hybrid_diag.py's lever ladder on (B 1, H 32, T 2048)
    import hybrid_diag as HD
    for a in HD.LADDER:
        cells.add(((2048,), 32, a))
errs = 0
for lens, H, spec0 in sorted(cells, key=lambda c: (c[1], sum(c[0]), c[2] or "")):
    spec = spec0 or (AR.route_batch(list(lens), H, True) or OPS.resolve_spec(list(lens), H))
    (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(list(lens), H, "random")
    n0 = len(jit.CACHE_EV)
    try:
        kda_b200.make_call(q, k, v, g, beta, A_log, dt, st0, spec=spec, cu_seqlens=list(lens))()
        torch.cuda.synchronize()
        err = None
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"[:300]
        errs += 1
    ev = jit.CACHE_EV[n0:]
    for F in jit.loaded_forks():
        AR.reset_row(F)
    torch.cuda.empty_cache()
    print(f"H{H} B{len(lens)} T{sum(lens)} {spec}: {len(ev)} kernels, {sum(not e['hit'] for e in ev)} compiled"
          f" {sum(e.get('s', 0) for e in ev):.0f} s" + (f"  ERROR {err}" if err else ""), flush=True)
kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
man = jit.cache_pack(stage, out, kern)
print(f"PRECOMPILE_E2E {len(kern)} kernels -> {out} (arch {man['arch']}); errors {errs}")
sys.exit(1 if errs else 0)
