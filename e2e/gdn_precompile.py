"""Build the CuTe kernels of the GDN points (e2e/sweep.py G0) for ours and the G1b knock-out arms (ours:ko, ours:koL), on any CUDA GPU
with a spoofed B200, and pack them (the GDN twin of e2e/precompile.py; a separate file so the KDA precompile stays as on e2e-kda).
  CUTE_DSL_ARCH=sm_100a python e2e/gdn_precompile.py <stage dir> <out.tgz> [--shapes ...] [--backends ours,ours:ko,ours:koL]
Any gdn_point 'ours*' backend builds (G2a: ours:sg, ours:sgs, ours:sg[s]=<spec> -- the P44_ SG / SG | SGS kernels of the same arms;
ours:gdn -- make_call's per-arm P44_ default, one of those two kernels; G2b: ours:gva -- the same + P44_ GVM / GVR = H_v / H_qk, one
kernel per (arm, rep); ours:gva:qkf, ours:sgkoQ -- the timing-only bounds)."""
import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("stage")
ap.add_argument("out")
ap.add_argument("--shapes", default="")
ap.add_argument("--backends", default="ours,ours:ko,ours:koL")
a = ap.parse_args()
stage = pathlib.Path(a.stage).resolve()
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(stage))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "e2e"))
import torch  # noqa: E402
from kda_b200 import arms as AR, jit  # noqa: E402

jit.spoof_b200()
torch.cuda.set_stream(torch.cuda.Stream())
jit.install_hook("precompile")
import gdn_point as GP  # noqa: E402
import sweep as SW  # noqa: E402

dev = torch.device("cuda")
errs = 0
for sh in (a.shapes.split(",") if a.shapes else SW.G0):
    hq, hv, lens = GP.parse(sh)
    q, k, v, z, bl = GP.inputs(hq, hv, lens, dev)
    for be in a.backends.split(","):
        st0 = torch.zeros(len(lens), hv, 128, 128, device=dev)
        n0 = len(jit.CACHE_EV)
        try:
            b0, _, force = be.partition("=")     # 'ours:ko=<spec>': a forced arm (gdn_point.py)
            op = GP.ours_call(b0, q, k, v, z, bl, hq, hv, lens, st0, force or None)
            op()
            torch.cuda.synchronize()
            spec, err = (op.spec if isinstance(op.spec, str) else op.spec.get("name")), None
        except Exception as ex:  # noqa: BLE001
            spec, err = None, f"{type(ex).__name__}: {ex}"[:300]
            errs += 0 if "Unsupported" in type(ex).__name__ else 1
        ev = jit.CACHE_EV[n0:]
        for F in jit.loaded_forks():
            AR.reset_row(F)
        torch.cuda.empty_cache()
        print(f"{sh} {be} {spec}: {len(ev)} kernels, {sum(not e['hit'] for e in ev)} compiled {sum(e.get('s', 0) for e in ev):.0f} s"
              + (f"  ERROR {err}" if err else "") + f"  [{' '.join(e['kernel'] for e in ev)}]", flush=True)
kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
man = jit.cache_pack(stage, pathlib.Path(a.out), kern)
print(f"GDN_PRECOMPILE {len(kern)} kernels -> {a.out} (arch {man['arch']}); errors {errs}")
sys.exit(1 if errs else 0)
