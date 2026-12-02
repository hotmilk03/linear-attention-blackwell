"""Precompile every routed arm's CuTe-DSL kernels for sm_100a on any CUDA GPU (spoofed B200) and pack them for the box.
  CUTE_DSL_ARCH=sm_100a python tools/precompile.py <stage dir> [out.tgz] [spec ...]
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
only = set(sys.argv[3:])
jit.spoof_b200()
torch.cuda.set_stream(torch.cuda.Stream())
jit.install_hook("precompile")
import inputs as IN  # noqa: E402
import kda_b200  # noqa: E402
errs = 0
for c in AR.ROUTES:
    if only and c["spec"] not in only:
        continue
    (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_inputs(c["T"], c["H"], True)
    n0 = len(jit.CACHE_EV)
    try:
        kda_b200.make_call(q, k, v, g, beta, A_log, dt, st0, spec=c["spec"])()
        torch.cuda.synchronize()
        err = None
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"[:300]
        errs += 1
    ev = jit.CACHE_EV[n0:]
    print(f"H{c['H']} T{c['T']} {c['spec']}: {len(ev)} kernels, {sum(not e['hit'] for e in ev)} compiled"
          f" {sum(e.get('s', 0) for e in ev):.0f} s" + (f"  ERROR {err}" if err else ""), flush=True)
kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
man = jit.cache_pack(stage, out, kern)
print(f"PRECOMPILE {len(kern)} kernels -> {out} (arch {man['arch']}); errors {errs}")
sys.exit(1 if errs else 0)
