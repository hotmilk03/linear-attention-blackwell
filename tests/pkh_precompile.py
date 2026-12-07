"""PKH build driver (any CUDA GPU, spoofed B200): compile the CuTe kernels of a cell set, pack them, and record which kernel each
(row, arm) cell compiled to.
  CUTE_DSL_ARCH=sm_100a python tests/pkh_precompile.py <stage dir> <out.tgz> <set> [--round=pkh1|pkh2|pkh3] [--root TREE] [--shard i/n]
                                                    [--map out.json]
sets:
  round   a B200 round (--round, default pkh1: results/pkh1/PREREG_PKH1.md; pkh2: results/pkh2/PREREG_PKH2.md): every row x arm of the
          round's rows (tests/pkh_rows.py: PKH arms + today's route + k8 / k8dhs + the controls)
  off     the knob-off twins of the round's PKH cells (route:x5mnq1_w2 / k8 / k8dhs at every round H) -- base-vs-new cubin identity
  nonpkh  every non-PKH cell of the round (routes, k8 / k8dhs, controls; pkh3: the WS / RA hybrid routes) -- built with --root at the
          base commit, its cubins must equal the round cache's (no kernel change for those arms)
  cph     every persistent_cph cell of tools/precompile.py's sets (routes.json + routes_old.json + bench/ladders.json)
  twins   U2a: every PKH cell of the round followed by its persistent twin (route:pkh<m>_x5mnq1_w2@persistent), plus the knob-off
          control pair route:x5mnq1_w2 / route:x5mnq1_w2|module=persistent at a routable shape of every H 8 / 16 / 24 / 32
          (tests/pkh_cubins.py twins pairs them)
  rah     pkh4: every route:pkh<m>_rahWTME_x5mnq1_w3 arm (m 16..36: one kernel per H, m is host-only) and the unpacked
          route:rahWTME_x5mnq1_w3 on a routable shape (lens [6144, 2048, 1024]) of every H 8 / 16 / 24 / 32, the pair first
          (tests/pkh_cubins.py rah pairs them: the knob-on SASS diff)
--root TREE  import kda_b200 / bench from TREE (default: this checkout), e.g. an exported base commit
Rows are B > 1 batches at H % 8 == 0 (the e2e layout pads H 12 / 20 with zero heads to 16 / 24: the same kernels)."""
import json
import os
import pathlib
import sys

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
HERE = pathlib.Path(__file__).resolve().parents[1]
ROOT = pathlib.Path(OPT.get("--root") or HERE).resolve()
stage, out, which = pathlib.Path(ARGS[0]).resolve(), pathlib.Path(ARGS[1]), ARGS[2]
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(stage))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

sys.path.insert(0, str(HERE / "tests"))
from pkh_rows import ROUNDS  # noqa: E402
ROUND = ROUNDS[OPT.get("--round") or "pkh1"]


def cells(which):
    from kda_b200 import arms as AR
    if which == "round":
        return [dict(row=r, lens=l, H=H, h0=h0, spec=s) for r, l, H, h0, arms in ROUND for s in arms]
    if which == "nonpkh":
        return [dict(row=r, lens=l, H=H, h0=h0, spec=s) for r, l, H, h0, arms in ROUND for s in arms if "pkh" not in s]
    if which == "off":
        # + a ROUTABLE knob-off hybrid at every round H (B H <= 132): at H 24 / 32 the round rows' x5mnq1_w2 falls back to k8, so the
        # PKH-on vs knob-off SASS pair needs its own shape (pkh_cubins.py sass skips kernels whose call was not routed)
        out = [dict(row=f"pair:{H}", lens=[2048, 2048], H=H, h0="random", spec="route:x5mnq1_w2") for H in (8, 16, 24, 32)]
        for r, l, H, h0, arms in ROUND:
            if any("pkh" in s for s in arms):
                out += [dict(row=r, lens=l, H=H, h0=h0, spec=s) for s in ("route:x5mnq1_w2", "route:k8", "route:k8dhs")]
        return out
    if which == "twins":
        u3 = "route:x5mnq1_w2@cph" in AR.ARMS          # U3: the cph side is the '@cph' alias (tests/pkh_cubins.py twins: '@cph' = cph)
        out = [dict(row=f"pair:{H}", lens=[2048, 2048], H=H, h0="random", spec=s) for H in (8, 16, 24, 32)
               for s in ("route:x5mnq1_w2" + ("@cph" if u3 else ""), "route:x5mnq1_w2|module=persistent")]
        return out + [dict(row=r, lens=l, H=H, h0=h0, spec=t) for r, l, H, h0, arms in ROUND for s in arms if "pkh" in s
                      for t in ((s + "@cph") if u3 else s, s + "@persistent")]
    if which == "rah":
        out = []
        for H in (8, 16, 24, 32):
            lens = [6144, 2048, 1024]
            out.append(dict(row=f"rah:{H}", lens=lens, H=H, h0="mixed", spec="route:rahWTME_x5mnq1_w3"))
            out += [dict(row=f"rah:{H}", lens=lens, H=H, h0="mixed", spec=f"route:pkh{m}_rahWTME_x5mnq1_w3")
                    for m in (16, 20, 24, 28, 32, 36) if m < len(lens) * H]
        return out
    if which == "cph":
        cph = {k for k, a in AR.ARMS.items() if AR.module_of(a) == "persistent_cph" and "pkh" not in k}
        out = [dict(row="old", lens=c["lens"], H=c["H"], h0=c["h0"], spec=c["spec"]) for c in AR.ROUTES_OLD if c["spec"] in cph]
        seen = set()
        for r in json.loads((ROOT / "bench" / "ladders.json").read_text())["rows"]:
            for spec in [r["denominator"]] + [s["spec"] for s in r["steps"]] + [r["ctrl"]]:
                k = (tuple(r["lens"]), r["H"], r["h0"], spec)
                if spec in cph and k not in seen:
                    seen.add(k)
                    out.append(dict(row=r["row"], lens=r["lens"], H=r["H"], h0=r["h0"], spec=spec))
        # the B = 1 CP-H cells of routes.json last: as a process's FIRST cells they raise a bare AssertionError in kda_b200/cph.py on the
        # 5090 (base and new alike; tools/precompile.py reaches them after other cells and builds them)
        out += [dict(row=f"r{c['H']}x{c['T']}", lens=[c["T"]], H=c["H"], h0="random", spec=c["spec"]) for c in AR.ROUTES if c["spec"] in cph]
        return out
    raise ValueError(which)


def main():
    import torch
    from kda_b200 import arms as AR, jit
    jit.spoof_b200()
    torch.cuda.set_stream(torch.cuda.Stream())
    jit.install_hook("precompile")
    import inputs as IN
    import kda_b200
    import specs as SPECS
    C = cells(which)
    if "--shard" in OPT:
        i, n = map(int, str(OPT["--shard"]).split("/"))
        C = C[i::n]
    errs, kmap = 0, []
    import time
    for c in C:
        n0 = len(jit.CACHE_EV)
        for attempt in range(6):                           # GPU memory is shared with sibling build processes: retry an OOM
            try:
                (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(c["lens"], c["H"], c["h0"])
                kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if c["h0"] == "absent" else st0, spec=SPECS.resolve(c["spec"]),
                                   cu_seqlens=c["lens"], h0=c["h0"] != "absent")()
                torch.cuda.synchronize()
                err = None
                break
            except torch.OutOfMemoryError as ex:
                err = f"{type(ex).__name__}: {ex}"[:300]
                q = k = v = g = beta = st0 = None
                torch.cuda.empty_cache()
                time.sleep(20)
            except Exception as ex:  # noqa: BLE001
                err = f"{type(ex).__name__}: {ex}"[:300]
                break
        errs += err is not None
        ev = jit.CACHE_EV[n0:]
        routed = {}
        for F in jit.loaded_forks():
            routed.update({k_: v_ for k_, v_ in (F.HY.get("routed") or {}).items()})
            AR.reset_row(F)
        torch.cuda.empty_cache()
        a = AR.arm(SPECS.resolve(c["spec"]))
        rec = dict(c, kernels=[f"{e['module']}/{e['kernel']}" for e in ev], compiled=sum(not e["hit"] for e in ev),
                   s=round(sum(e.get("s", 0) for e in ev), 1), error=err, routed=routed.get(a["hy"]["key"]))
        kmap.append(rec)
        print(json.dumps({k_: rec[k_] for k_ in ("row", "H", "spec", "kernels", "compiled", "s", "error", "routed")}), flush=True)
    kern = sorted({k_ for r in kmap for k_ in r["kernels"]})
    man = jit.cache_pack(stage, out, kern)
    if "--map" in OPT:
        pathlib.Path(OPT["--map"]).write_text(json.dumps(kmap, indent=1))
    print(f"PKH PRECOMPILE {which}: {len(C)} cells, {len(kern)} kernels -> {out} (arch {man['arch']}); errors {errs}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
