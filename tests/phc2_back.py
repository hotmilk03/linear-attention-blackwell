"""phc2 $0 gate (U2b candidate c, kda_b200/ph_cp2.py): the PH back end 'cp2' / 'cp2m' (cp_compose2 on the PH layout + a correction-only
r5a_fused3x) vs the current r5a fused3 back end on the SAME pass outputs.  Dry mode (RTX 5090, spoofed B200): CuTe kernels are no-ops,
the raw-CUDA back ends really run.
  CUTE_DSL_ARCH=sm_100a python tests/phc2_back.py [--cases A,A4,B,C,D,E,W,W2,WD] [--no-reuse] [--out res.json]
Cases: H4 2K N4 / 4K N6u / N5u (the phc2 cells), H1 16K N16 and H2 8K N8 (routed arms), and W / W2 / WD with slow gates (dt_bias shift) so
that the transfer matrices carry weight (with Kimi layer-5 gates M_p over >= 512 tokens is ~0 and the compose is nearly trivial).
Per case (H, T, current arm, new arms): the PH pass outputs are made by the fp64 token loop (tests/reference.MockChain; per piece: main
from h0 / 0 with v, transfer from I with v = 0), stored as the kernel stores them (out bf16 [L][2HN][128], final states fp32 [2HN][128][128])
and written into BOTH call objects' pass buffers (c.mp.out, c.mp.fin) after one full dry call; then only c.correct() runs.
  (1) correction-only path: new compose, then the current back end's X images copied into the new x16 -> out bitwise == current
      (current arms with xh only)
  (2) rows of pieces 0 / 1 bitwise == current; rows of pieces >= 2: bf16 values that differ, max |diff|; final state rel diff;
      X images: fp16 values that differ; compose error of each back end vs the fp64 compose of the same fp32 pool
  (3) FP64: tests/reference.precision of both vs the fp64 truth (tests/reference.truth); gate: o_max new <= 1.5 x current and s_max new
      <= max(4 x current, 4 x the fused3x FSTEP 4 back end on the same data, 2^-11 = TF32 unit roundoff).  cp_compose2 is TF32 with B_p
      seeded in the accumulator (= CP-H's compose); on exact fp64-made pass outputs the fused3 composes reach ~1e-8 (F4 adds B_p in
      IEEE fp32 after the MMAs, F2 is split fp16), so a pure ratio would gate fp32-ulp effects; the B200 gate (pass included: k8 s_max
      ~4e-3 at H4) is the precision verdict.  The 5090 gate catches layout / flag errors (O(1)) and anything beyond TF32 rounding
  (4) a CUDA graph of c.correct() replayed 3x: out / st bitwise == eager each time (flags rewritten / reset per replay; no hang)
  (5) reuse contract with the option on (tests/reuse.run_cell on the arm: launch log reused == fresh, kernel inputs, graph capture)
Kinds cp2x / cp2x2 / cp2x4 (the cpx TMA correction, ksc/plan/e2e/CORR_KERNEL.md; run them after cp2) add
  (1b) out and st bitwise == the cp2 kind's on the same pass outputs (same compose, same images, fused3x's correction arithmetic)
  (1c) the same with a small grid (7 CTAs: many tiles per CTA, X re-staging, stage reuse, copy tiles between X tiles) -> bitwise
A kind whose cpx shape does not fit the part (cp2x2 / cp2x4 need > 99 KB of smem: sm_100a) is reported as SKIP.
Prints PASS / FAIL lines and 'PHC2 <ok>/<n> checks passed'; exit 1 on any failure."""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "bench"), str(ROOT)]
import reuse as RU  # noqa: E402  (installs the launch log first, as tests/reuse.py does)
import torch  # noqa: E402

D = 128
CASES = {   # id: (H, T, current arm spec, host fields of the current arm, new-arm extra fields)
    "A": (4, 2048, "ph:4:0:2:0:il|base=route:x5rnq1_w3", dict(xh=True), "2K N4 vs xh F2 (phc best PH)"),
    "A4": (4, 2048, "ph:4:0:2:0:il|base=route:x5rnq1_w3,dedup=true,fstep=4", dict(xh=True), "2K N4 vs xh F4"),
    "B": (4, 4096, "ph:6u:1:4:1:il|base=route:x5mnq1_w2", {}, "4K N6u vs xh F4"),
    "C": (4, 4096, "ph:6u:1:4:1:il|base=route:x5mnq1_w2,N=5", {}, "4K N5u vs xh F4"),
    "D": (1, 16384, "ph:16:0:4:1:il", {}, "H1 16K N16 (tree compose program) vs xh F4"),
    "E": (2, 8192, "ph:8:0:2:0:ls", {}, "H2 8K N8 vs xh0 F2 ls (routed arm)"),
    "W": (4, 2048, "ph:4:0:2:0:il|base=route:x5rnq1_w3,fstep=4", dict(xh=True), "2K N4 vs xh F4, slow gates (dt_bias - 8: M_p not ~0)"),
    "W2": (4, 2048, "ph:4:0:2:0:il|base=route:x5rnq1_w3", dict(xh=True), "2K N4 vs xh F2, slow gates"),
    "WD": (1, 4096, "ph:16:0:4:1:il", {}, "H1 4K N16 (tree compose program) vs xh F4, slow gates (dt_bias - 30)"),
}
U_TF32 = 2.0 ** -11                       # TF32 unit roundoff: the compose class CP-H and the routed FSTEP 4 PH arms ship
SLOW = {"W": 8.0, "W2": 8.0, "WD": 30.0}   # dt_bias shift: per-token log decay -5 sigmoid(a (g + dt - shift)) -> the transfer matrices
                                          # carry weight (Kimi layer 5: head 0 -1.9 / -0.26 / -3.7e-4 at shift 0 / 8 / 30)


class Named(dict):
    """an arm dict that formats as its spec string (tests/reuse.run_cell prints the spec)"""
    label = "arm"

    def __format__(s, fmt):
        return s.label


def arm_of(spec, **fields):
    import specs as SPECS
    from kda_b200 import arms as AR
    import copy
    a = copy.deepcopy(AR.arm(SPECS.resolve(spec)))
    a["knobs"]["p43"] = int(a["N"])
    a.update(fields)
    if fields:
        tag = ",".join(f"{k}={v}" for k, v in sorted(fields.items()))
        a["hy"]["key"] = f"{a['hy']['key']}|{tag}"
    return a


def pass_outputs(c, inp, st0):
    """the PH pass outputs of call c in fp64 (MockChain per piece), stored as the kernel stores them -> (osrc bf16, pool fp32)"""
    from reference import MockChain
    q, k, v, g, beta, A_log, dt, _ = inp
    H, N, T = c.H, c.N, c.T
    HN, L = H * N, c.mp.L
    bases = list(c.mp.bases) if hasattr(c.mp, "bases") else [p * L for p in range(N + 1)]
    m = MockChain(q, k, g, beta, A_log, dt, D ** -0.5)
    cu = torch.tensor(bases, device=q.device)
    out_m = torch.zeros(1, T, H, D, dtype=torch.float64, device=q.device)
    out_t = torch.zeros_like(out_m)
    fin_m = torch.zeros(N, H, D, D, dtype=torch.float32, device=q.device)
    fin_t = torch.zeros_like(fin_m)
    init = torch.zeros(N, H, D, D, dtype=torch.float32, device=q.device)
    init[0] = st0.reshape(H, D, D)
    m(v, cu, init, out_m, fin_m)
    init = torch.eye(D, device=q.device).expand(N, H, D, D).contiguous()
    m(torch.zeros_like(v), cu, init, out_t, fin_t)
    osrc = torch.zeros(1, L, 2 * HN, D, dtype=torch.bfloat16, device=q.device)
    pool = torch.zeros(1, 2 * HN, D, D, dtype=torch.float32, device=q.device)
    for p in range(N):
        a, b = bases[p], bases[p + 1]
        osrc[0, :b - a, p:HN:N] = out_m[0, a:b].to(torch.bfloat16)
        osrc[0, :b - a, HN + p::N] = out_t[0, a:b].to(torch.bfloat16)
        pool[0, p:HN:N] = fin_m[p]
        pool[0, HN + p::N] = fin_t[p]
    return osrc, pool, bases


def compose64(pool, H, N):
    """the fp64 compose of the fp32 pool: X_1 = B_0, X_{p+1} = X_p M_p + B_p -> X_N [H][128][128]"""
    P = pool[0].double()
    HN = H * N
    out = []
    for h in range(H):
        X = P[h * N]
        for p in range(1, N):
            X = X @ P[HN + h * N + p] + P[h * N + p]
        out.append(X)
    return torch.stack(out)


def rel(x, ref):
    x, ref = x.double(), ref.double()
    return float(((x - ref).norm() / ref.norm().clamp_min(1e-300)))


def feed(c, osrc, pool):
    c.mp.out.copy_(osrc)
    c.mp.fin.copy_(pool)


def run_case(R, cid, kda_b200, IN, REF, S, kinds):
    H, T, spec, cur_fields, note = CASES[cid]
    tag = f"{cid} H{H} T{T}"
    print(f"## {tag}: {note}", flush=True)
    inp, st0 = IN.make_batch([T], H, "random")
    if cid in SLOW:
        inp = inp[:6] + (inp[6] - SLOW[cid],) + inp[7:]
    a_cur = arm_of(spec, **cur_fields)
    c_cur = kda_b200.make_call(*inp[:7], st0, spec=a_cur, cu_seqlens=[T], h0=True)
    c_cur()
    torch.cuda.synchronize()
    osrc, pool, bases = pass_outputs(c_cur, inp, st0)
    N = c_cur.N
    feed(c_cur, osrc, pool)
    c_cur.correct()
    torch.cuda.synchronize()
    out_cur, st_cur = c_cur.out.clone(), c_cur.st.clone()
    ref = REF.truth(torch, inp, st0, [T])
    p_cur = REF.precision(torch, out_cur, st_cur, ref)
    p_f4 = p_cur                                        # the TF32 compose class (FSTEP 4, routed on several PH arms) on the same data
    if a_cur["fstep"] != 4:
        c_f4 = kda_b200.make_call(*inp[:7], st0, spec=arm_of(spec, **dict(cur_fields, xh=True, fstep=4)), cu_seqlens=[T], h0=True)
        c_f4()
        feed(c_f4, osrc, pool)
        c_f4.correct()
        torch.cuda.synchronize()
        p_f4 = REF.precision(torch, c_f4.out, c_f4.st, ref)
        del c_f4
    X64 = compose64(pool, H, N)
    xh_cur = c_cur.c.plan3(H, T, N, c_cur.pa).get("xh") if a_cur["xh"] else None
    res = dict(case=cid, H=H, T=T, N=N, spec=spec, prec_f4=p_f4, cur=dict(fields={k: str(v) for k, v in cur_fields.items()}, prec=p_cur,
                                                            compose_err=rel(st_cur[0], X64)))
    p1 = bases[2] if N > 2 else T
    got = {}
    for kind in kinds:
        a_new = arm_of(spec, **cur_fields, back=kind)
        try:
            c = kda_b200.make_call(*inp[:7], st0, spec=a_new, cu_seqlens=[T], h0=True)
        except AssertionError as ex:
            if "do not fit" in str(ex):
                print(f"SKIP {tag} {kind}: {ex}", flush=True)
                continue
            raise
        c()
        torch.cuda.synchronize()
        assert c.mp.fin.data_ptr() == c.b2.ws.data_ptr(), "pass final states != the compose pool prefix"
        feed(c, osrc, pool)
        st = torch.cuda.current_stream().cuda_stream
        k = f"{tag} {kind}"
        if xh_cur is not None and N > 2:                   # (1) the correction-only path on the current back end's X images
            c.b2.compose(st)
            n = (N - 2) * H * 128 * 136
            c.b2.x16[c.b2.xslot(2):c.b2.xslot(2) + n].copy_(xh_cur[:n])
            c.b2.correct(c.mp.out, c.out, st)
            torch.cuda.synchronize()
            R.check(f"{k} (1) correction-only on the current X images: out bitwise == current", torch.equal(c.out, out_cur))
        c.out.zero_()
        c.correct()
        torch.cuda.synchronize()
        out, stn = c.out.clone(), c.st.clone()
        same01 = torch.equal(out[0, :p1], out_cur[0, :p1])
        d = (out[0, p1:].float() - out_cur[0, p1:].float()).abs()
        ndiff = int((out[0, p1:] != out_cur[0, p1:]).sum())
        R.check(f"{k} (2) rows of pieces 0 / 1 bitwise == current", same01,
                f"rows >= {p1}: {ndiff} / {out[0, p1:].numel()} bf16 differ, max |d| {float(d.max()) if d.numel() else 0:.3e}; "
                f"state rel diff {rel(stn, st_cur):.2e}")
        got[kind] = (out, stn)
        if getattr(c.b2, "cpx", None) is not None and "cp2" in got:
            o2, s2 = got["cp2"]
            nd = int((out != o2).sum())
            R.check(f"{k} (1b) out and st bitwise == cp2 (same compose + images, cpx correction)", nd == 0 and torch.equal(stn, s2),
                    f"{nd} bf16 differ; info {c.b2.info()}")
            tab0, pc0 = c.b2.tab, c.b2.Pc
            c.b2.tab, c.b2.Pc = c.b2.cpx.plan(c.b2.segs, c.b2.tiles, grid=7)
            c.out.zero_()
            c.correct()
            torch.cuda.synchronize()
            R.check(f"{k} (1c) grid 7 ({-(-c.b2.tiles // 7)} tiles / CTA): out bitwise == cp2", torch.equal(c.out, o2),
                    f"{int((c.out != o2).sum())} bf16 differ")
            c.b2.tab, c.b2.Pc = tab0, pc0
            c.out.zero_()
            c.correct()
            torch.cuda.synchronize()
        x16 = c.b2.x16[c.b2.xslot(2):c.b2.xslot(N)] if N > 2 else None
        img = dict(differ=int((x16 != xh_cur[:x16.numel()]).sum()), n=x16.numel()) if (x16 is not None and xh_cur is not None) else None
        p_new = REF.precision(torch, out, stn, ref)
        ro, rs = p_new["o_max"] / p_cur["o_max"], p_new["s_max"] / p_cur["s_max"]
        s_ref = max(4.0 * p_cur["s_max"], 4.0 * p_f4["s_max"], U_TF32)
        R.check(f"{k} (3) FP64: o_max <= 1.5 x current, s_max <= max(4 x current, 4 x F4, 2^-11)",
                ro <= 1.5 and p_new["s_max"] <= s_ref and p_new["finite"],
                f"o_max {p_new['o_max']:.3e} vs {p_cur['o_max']:.3e} ({ro:.4f}), s_max {p_new['s_max']:.3e} vs {p_cur['s_max']:.3e} ({rs:.4f}) "
                f"/ F4 {p_f4['s_max']:.3e} ({p_new['s_max'] / p_f4['s_max']:.4f}); "
                f"compose err vs fp64 compose: new {rel(stn[0], X64):.2e} current {res['cur']['compose_err']:.2e}; "
                f"X images: {img['differ'] if img else '-'} / {img['n'] if img else '-'} fp16 differ")
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=S):
            c.correct()
        ok = True
        for _ in range(3):
            c.out.zero_()
            gr.replay()
            torch.cuda.synchronize()
            ok &= torch.equal(c.out, out) and torch.equal(c.st, stn)
        R.check(f"{k} (4) graph of correct() replayed 3x == eager (bitwise)", ok)
        res[kind] = dict(prec=p_new, ratio_o=ro, ratio_s=rs, rows01_bitwise=same01, rows2_differ=ndiff,
                         rows2_maxabs=float(d.max()) if d.numel() else 0.0, state_rel_vs_cur=rel(stn, st_cur), compose_err=rel(stn[0], X64),
                         images=img, info=c.b2.info())
        del gr, c
    del c_cur
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="A,A4,B,C,D,E,W,W2,WD")
    ap.add_argument("--kinds", default="cp2,cp2m,cp2x,cp2x2,cp2x4")
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--reuse-cells", default="A,B")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    jit.spoof_b200()
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    jit.install_hook("check")
    import kda_b200
    from kda_b200 import arms as AR
    import inputs as IN
    import reference as REF
    torch.backends.cuda.matmul.allow_tf32 = False
    R = RU.Res()
    out = []
    for cid in a.cases.split(","):
        try:
            out.append(run_case(R, cid, kda_b200, IN, REF, S, a.kinds.split(",")))
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            R.check(f"{cid} ran", False, f"{type(ex).__name__}: {ex}")
        for F in jit.loaded_forks():
            AR.reset_row(F)
        torch.cuda.empty_cache()
    if not a.no_reuse:                                  # (5) the reuse contract with the option on
        from kda_b200 import corr as R5
        from kda_b200.ph_cp2 import CPX

        def fits(kind):
            try:
                return kind not in CPX or R5.CpxCorr(torch.device("cuda"), CPX[kind]) is not None
            except AssertionError:
                return False
        for cid in a.reuse_cells.split(","):
            H, T, spec, cur_fields, _ = CASES[cid]
            for kind in [k for k in a.kinds.split(",") if fits(k)]:
                arm_ = Named(arm_of(spec, **cur_fields, back=kind))
                arm_.label = f"{spec}|back={kind}"

                class Shim:
                    route_of = staticmethod(lambda H_, T_, _a=arm_: _a)
                    arm = staticmethod(AR.arm)
                    reset_row = staticmethod(AR.reset_row)
                n0 = len(R.rows)
                try:
                    RU.run_cell(R, kda_b200, Shim, jit, H, T, False, S)
                except Exception as ex:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    R.check(f"(5) reuse {cid} {kind} ran", False, f"{type(ex).__name__}: {ex}")
                for r in R.rows[n0:]:
                    r["check"] = f"(5) {kind} {r['check']}"
    print(f"PHC2 {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    if a.out:
        json.dump(dict(checks=R.rows, cases=out), open(a.out, "w"), indent=1, default=str)
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
