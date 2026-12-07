"""cpreuse gate: a call object reused with new inputs == a fresh call on the same inputs (kda_b200.api: the reuse contract).

  CUTE_DSL_ARCH=sm_100a python tests/reuse.py [--cells H:T[=spec],...] [--no-plugin] [--out res.json]  dry (RTX 5090: spoofed B200)
  (a cell's arm: =spec if given, else routes.json, else arms.route_batch -- the routes_old.json B = 1 rows, e.g. 48:8192 x5rnq1_w3)
  python tests/reuse.py --real --cache stage/kda_b200_cache.tgz [--cells ...]                           B200: + outputs bitwise

Part A (package), per cell: c = make_call(X0 copies), c(); X1 written INTO c's input tensors (q k v g beta, A_log / dt_bias changed too,
h0) and c.refresh(); then the reused c() vs c2 = make_call(X1 copies), c2():
  - launch log (tests/launchlog.py, compared as tests/compare.py does): every fwd / fwd_cp call (knobs, HY, argument shapes / strides /
    dtypes / integer contents), every CuTe kernel call, every driver launch (kernel, grid, block, smem);
  - kernel inputs: sha of the CONTENTS of every tensor the persistent kernel reads (q k v g beta A_log dt_bias initial state; the integer
    tensors of cu / plan), taken at the fwd call (after ph_prep has run on the stream);
  - a CUDA graph of the reused c captured with X2 written in and replayed: capture succeeds, the captured kernel / launch sequence equals
    the eager one; PH: the replayed ph_prep's outputs (beta replica, piece initial states) and the re-laid A / dt equal a fresh call's on X2;
  - --real (B200, real kernels): out / st of the reused eager call and of the graph replay bitwise equal to the fresh calls' on X1 / X2.
Part B (plugin, e2e/vllm_kda._ours_v3, unless --no-plugin): strided vLLM-like tensors (q / k / v views of one projection, beta a column
slice), the Kimi remap gate and the bounded gate (A_log / dt_bias different per call: refresh through the plugin):
  - rule 'all': the second call of a shape is an eager reuse (GRAPH off) whose launches and kernel inputs equal a fresh call's on the same
    tensors; with GRAPH on, calls 2 and 3 are graph paths ('graph') with no plugin error; --real: outputs bitwise vs fresh;
  - rule 'route' (the old behaviour): non-route worlds are 'fresh' on every call.
Prints one line per check and 'REUSE <ok>/<n> checks passed'; exit 1 on any failure."""
import argparse
import hashlib
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "e2e"))
sys.path.insert(0, str(ROOT))
import launchlog as LL  # noqa: E402
LL.install()
import torch  # noqa: E402

CELLS = {                        # H:T -> what it covers (the routed arm of the cell; tests use routes.json)
    "16:8192": "cp2SJ (Kimi TP2 chunk8k)", "16:16384": "cp2SJ (TP2 chunk16k)", "8:16384": "sf:4:on:p3x (TP4 16K)",
    "8:8192": "sf:4:onF:p3x (TP4 chunk8k)", "4:8192": "ph:6u:1:2:1:il (TP8 8K, unequal pieces)", "4:16384": "ph:8:1:2:1:il (TP8 16K)",
    "16:2048": "route control", "4:2048": "cph (not reusable: plugin rebuilds; negative control)",
}
OUT_ARG = {"fwd": {6}, "fwd_cp": {6, 11}}          # positional outputs (out / out_ext, fin3); kw 'final_state' is the fwd output
SNAP = []


def _h(x, floats):
    if isinstance(x, torch.Tensor):
        if x.is_floating_point() and not floats:
            return dict(t=list(x.shape))
        return hashlib.sha1(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
    if isinstance(x, (list, tuple)):
        return [_h(y, False) for y in x]              # plan: integer tensors by content (mid: scratch, shape only)
    return x if isinstance(x, (int, float, bool, str)) or x is None else type(x).__name__


def wrap_snap(mod):
    """outermost wrapper of a forward module's fwd / fwd_cp: hash the contents of every tensor the kernel reads"""
    if getattr(mod, "_snap", False):
        return
    mod._snap = True
    for fname in ("fwd", "fwd_cp"):
        f = getattr(mod, fname, None)
        if f is None:
            continue

        def w(*a, _f=f, _n=fname, **k):
            if not torch.cuda.is_current_stream_capturing():
                SNAP.append(dict(fn=_n, args=[_h(x, True) if i not in OUT_ARG[_n] else "out" for i, x in enumerate(a)],
                                 kw={kk: (_h(v, True) if kk in ("initial_state", "cu_seqlens") else _h(v, False))
                                     for kk, v in sorted(k.items()) if kk != "final_state"}))
            return _f(*a, **k)
        setattr(mod, fname, w)


def snap_forks(jit):
    for F in jit.loaded_forks():
        wrap_snap(F)


def cph_refresh_sketch(self):
    """the CPHCall.refresh proposed for kda_b200/cph.py (owned by another session; ksc/plan/e2e/CP_REUSE.md §4): --cph-sketch installs it at
    run time so this gate can check it without touching cph.py.  q / k / v / g are read in place by fwd; beta per call (HF: cat into beta_k
    in main(); SF: beta_k IS beta); h0 per call (st_h0 = a view of st0, copied into init[0] in main()); A_log / dt_bias: SF passes them
    through, HF lays them out per kernel head [main | transfer] with torch.cat at construction -> re-lay in place"""
    lay = self.lay
    if lay["hf"]:
        H, DK = lay["H"], 128
        A_log, dt = self.inp[5], self.inp[6]
        lay["A"].view(2, H).copy_(A_log.reshape(1, H).expand(2, H))
        lay["dt"].view(2, H, DK).copy_(dt.reshape(1, H, DK).expand(2, H, DK))


def norm(x):
    sys.path.insert(0, str(ROOT / "tests"))
    from compare import norm as cn
    return cn(x)


def seq_of(log):
    """the kernel / launch sequence of a log (eager or captured): CuTe kernel calls and driver launches"""
    return [(x["kind"].replace("_cap", ""), x.get("fn"), x.get("grid"), x.get("block"), x.get("smem")) for x in log if x["kind"] != "fwd"]


def inputs(H, T, seed):
    """X_seed: q k v g beta (seeded), A_log / dt_bias of Kimi layer 5 shifted by the seed, h0 seeded"""
    import inputs as IN
    q, k, v, g, beta, A, dt, cu = IN.make([T], H, seed=seed)
    A = A + 0.05 * seed
    dt = dt - 0.1 * seed
    st = IN.make_state(1, H, "fp32", seed=100 + seed).contiguous()
    return [q, k, v, g, beta, A, dt], st


class Res:
    def __init__(s):
        s.rows, s.bad = [], 0

    def check(s, name, ok, info=""):
        s.rows.append(dict(check=name, ok=bool(ok), info=str(info)[:300]))
        s.bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}"[:400], flush=True)


def run_cell(R, kda_b200, AR, jit, H, T, real, S, spec=None):
    spec = spec or AR.route_of(H, T) or AR.route_batch([T], H, True)      # U3: a forced arm, or a routes_old.json B = 1 row (H48 / 64 / 72 / 96)
    world = AR.arm(spec)["world"]
    tag = f"A H{H} T{T} {spec}"
    X0, s0 = inputs(H, T, 0)
    X1, s1 = inputs(H, T, 1)
    X2, s2 = inputs(H, T, 2)
    own = [x.clone() for x in X0]
    own_st = s0.clone()
    c = kda_b200.make_call(*own, initial_state=own_st, spec=spec)
    snap_forks(jit)
    c()
    torch.cuda.synchronize()
    if not kda_b200.reusable(c):
        R.check(f"{tag} not reusable (world {world}): the plugin rebuilds it", world in ("cph", "cph0", "pad"), world)
        return

    def write(X, st):
        for d_, s_ in zip(own, X):
            d_.copy_(s_)
        own_st.copy_(st)
        c.refresh()

    write(X1, s1)
    n0, m0 = len(LL.LOG), len(SNAP)
    c()
    torch.cuda.synchronize()
    L_re, S_re = LL.LOG[n0:], SNAP[m0:]
    out_re = (c.out.clone(), c.st.clone()) if real else None
    c2 = kda_b200.make_call(*[x.clone() for x in X1], initial_state=s1.clone(), spec=spec)
    n0, m0 = len(LL.LOG), len(SNAP)
    c2()
    torch.cuda.synchronize()
    L_fr, S_fr = LL.LOG[n0:], SNAP[m0:]
    same = [norm(x) for x in L_re] == [norm(x) for x in L_fr]
    R.check(f"{tag} launch log reused == fresh", same and len(L_re) > 0, f"{len(L_re)} vs {len(L_fr)} entries")
    R.check(f"{tag} kernel inputs (contents) reused == fresh", S_re == S_fr and len(S_re) > 0, f"{len(S_re)} fwd calls")
    if real:
        R.check(f"{tag} out / st bitwise reused == fresh (X1)", torch.equal(out_re[0], c2.out) and torch.equal(out_re[1], c2.st))
    write(X2, s2)
    n0 = len(LL.LOG)
    gr = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(gr, stream=S):
            c()
        gr.replay()
        torch.cuda.synchronize()
        err = None
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"
    L_cap = LL.LOG[n0:]
    R.check(f"{tag} graph capture + replay of the reused call", err is None, err or f"{len(seq_of(L_cap))} captured launches")
    if err is None:
        R.check(f"{tag} captured sequence == eager sequence", seq_of(L_cap) == seq_of(L_re), f"{seq_of(L_cap)[:2]}")
    c3 = kda_b200.make_call(*[x.clone() for x in X2], initial_state=s2.clone(), spec=spec)
    c3()
    torch.cuda.synchronize()
    if world == "ph" and err is None:
        same = all(torch.equal(getattr(c.mp, n), getattr(c3.mp, n)) for n in ("bk", "init", "A", "dt"))
        R.check(f"{tag} replayed ph_prep + refreshed A / dt == fresh (X2)", same)
    if real and err is None:
        R.check(f"{tag} out / st bitwise graph replay == fresh (X2)", torch.equal(c.out, c3.out) and torch.equal(c.st, c3.st))
    del gr, c, c2, c3
    for F in jit.loaded_forks():
        AR.reset_row(F)
    torch.cuda.empty_cache()


def vllm_like(H, T, seed, A_shift=0.0):
    """q / k / v strided views of one projection, beta a column slice (as vLLM's), raw gate, A_log, dt_bias, state"""
    g_ = torch.Generator(device="cuda").manual_seed(1000 + seed)
    D = 128
    big = torch.randn(1, T, 3 * H * D + H, device="cuda", generator=g_).bfloat16()
    q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
    beta = big[..., 3 * H * D:]
    graw = torch.randn(1, T, H, D, device="cuda", generator=g_).bfloat16()
    A = torch.log(torch.linspace(1, 16, H, device="cuda")) + A_shift * seed
    dt = torch.linspace(-4, 1, H * D, device="cuda") - 0.1 * A_shift * seed
    st = 0.1 * torch.randn(1, H, D, D, device="cuda", generator=g_)
    return q, k, v, graw, beta, A, dt, st


def plugin_call(VK, X, rule, bounded):
    q, k, v, graw, beta, A, dt, st = X
    T, H = q.shape[1], q.shape[2]
    lens = [T]
    if bounded:                                    # the bounded-gate path: g in as is, A_log / dt_bias per call (refresh)
        o, fin = VK._ours_v3(q, k, v, graw, beta, A, dt, st, lens, None, VK.PAD, rule)
    else:                                          # Kimi: the remap inside the pack (A = dt = 0 in the call)
        o, fin = VK._ours_v3(q, k, v, None, beta, A, dt, st, lens, (graw, A, dt), VK.PAD, rule)
    torch.cuda.synchronize()
    return o.clone(), fin.clone(), VK.STATS.get("path")


def run_plugin(R, VK, AR, jit, H, T, real, bounded):
    spec = AR.route_of(H, T) or AR.route_batch([T], H, True)       # the plugin routes through arms.route_batch (routes_old.json B = 1 rows too)
    world = AR.arm(spec)["world"]
    gate = "bounded" if bounded else "remap"
    tag = f"B H{H} T{T} {spec} {gate}"
    X = [vllm_like(H, T, i, A_shift=0.05 if bounded else 0.0) for i in range(3)]
    errs0 = len(VK.STATS["errors"])
    # eager reuse (GRAPH off) vs fresh, rule 'all'
    VK.reset()
    VK.GRAPH = False
    plugin_call(VK, X[0], "all", bounded)
    n0, m0 = len(LL.LOG), len(SNAP)
    o_re, f_re, p_re = plugin_call(VK, X[1], "all", bounded)
    L_re, S_re = LL.LOG[n0:], SNAP[m0:]
    VK.reset()
    n0, m0 = len(LL.LOG), len(SNAP)
    o_fr, f_fr, p_fr = plugin_call(VK, X[1], "all", bounded)
    L_fr, S_fr = LL.LOG[n0:], SNAP[m0:]
    from kda_b200.api import _call_class
    reusable = callable(getattr(_call_class(world), "refresh", None))     # cph / cph0 / pad: none today (cph.py sketch: CP_REUSE.md)
    R.check(f"{tag} rule all: 2nd call path", p_re == ("eager-reuse" if reusable else "fresh") and p_fr == "fresh", f"{p_re} / {p_fr}")
    R.check(f"{tag} rule all: eager reuse launch log == fresh", [norm(x) for x in L_re] == [norm(x) for x in L_fr] and len(L_re) > 0,
            f"{len(L_re)} vs {len(L_fr)}")
    R.check(f"{tag} rule all: eager reuse kernel inputs == fresh", S_re == S_fr and len(S_re) > 0, f"{len(S_re)} fwd calls")
    if real:
        R.check(f"{tag} rule all: eager reuse out / state bitwise == fresh", torch.equal(o_re, o_fr) and torch.equal(f_re, f_fr))
    # graph path, rule 'all': fresh, capture + replay, replay
    VK.reset()
    VK.GRAPH = True
    paths, outs = [], []
    for i in range(3):
        o, f, p = plugin_call(VK, X[i], "all", bounded)
        paths.append(p)
        outs.append((o, f))
    want = ["fresh", "graph", "graph"] if reusable else ["fresh"] * 3
    errs = VK.STATS["errors"][errs0:]
    R.check(f"{tag} rule all: paths (graph from the 2nd call)", paths == want and not errs, f"{paths} errors {errs[:2]}")
    if real:
        VK.reset()
        ref = [plugin_call(VK, X[i], "route", bounded)[:2] for i in range(3)]       # 'route' rule: cp / sf / ph fresh every call
        same = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(outs, ref))
        R.check(f"{tag} rule all (graph) out / state bitwise == rule route", same)
    # rule 'route' (the old behaviour)
    VK.reset()
    paths = [plugin_call(VK, X[i], "route", bounded)[2] for i in range(3)]
    want = ["fresh", "graph", "graph"] if world == "route" else ["fresh"] * 3
    R.check(f"{tag} rule route (old): paths", paths == want, f"{paths}")
    VK.reset()
    for F in jit.loaded_forks():
        AR.reset_row(F)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--real", action="store_true", help="B200: real kernels (hook run) + bitwise output checks")
    ap.add_argument("--cache", default="")
    ap.add_argument("--no-plugin", action="store_true")
    ap.add_argument("--plugin-cells", default="16:8192,8:16384,4:8192,16:2048,4:2048")
    ap.add_argument("--out", default=None)
    ap.add_argument("--break-refresh", action="store_true", help="negative control: PHCall.refresh a no-op (the ph checks must FAIL)")
    ap.add_argument("--cph-sketch", action="store_true", help="install the proposed CPHCall.refresh (cph_refresh_sketch) at run time")
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    for c in a.cache.split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    if not a.real:
        if not a.no_plugin:             # the plugin's Triton pack must build for the real GPU (torch's capability call reads the spoofed
            from triton.runtime import driver   # get_device_properties at call time): pin Triton's capability to the real one
            cap = tuple(torch.cuda.get_device_capability())
            driver.active.get_device_capability = lambda d=None, _c=cap: _c
        jit.spoof_b200()
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    jit.install_hook("run" if a.real else "check")
    import kda_b200
    from kda_b200 import arms as AR
    if a.break_refresh:
        from kda_b200.ph import PHCall
        PHCall.refresh = lambda s: None
    if a.cph_sketch:
        from kda_b200.cph import CPHCall
        CPHCall.refresh = cph_refresh_sketch
    R = Res()
    for cell in a.cells.split(","):
        cell, _, force = cell.partition("=")          # 'H:T=<arms.json key>': that arm on the cell (e.g. a pad / ladder arm)
        H, T = (int(x) for x in cell.split(":"))
        try:
            run_cell(R, kda_b200, AR, jit, H, T, a.real, S, force or None)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            R.check(f"A H{H} T{T} ran", False, f"{type(ex).__name__}: {ex}")
    if not a.no_plugin:
        import vllm_kda as VK
        VK.MODE = "ours"
        for cell in a.plugin_cells.split(","):
            H, T = (int(x) for x in cell.split(":"))
            for bounded in (False, True):
                try:
                    with torch.inference_mode():          # vLLM runs the model in inference mode
                        run_plugin(R, VK, AR, jit, H, T, a.real, bounded)
                except Exception as ex:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    R.check(f"B H{H} T{T} {'bounded' if bounded else 'remap'} ran", False, f"{type(ex).__name__}: {ex}")
    print(f"REUSE {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    if a.out:
        json.dump(R.rows, open(a.out, "w"), indent=1)
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
