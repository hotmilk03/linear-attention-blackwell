"""cp2x / sfx $0 gate (ksc/plan/e2e/CORR_KERNEL.md section 6): the CP world's new back ends vs the shipped ones on the SAME pass outputs.
  cp2SJ arms: back = 'cp2x' / 'cp2x2' (corr.Cp2xCorr: cpx rows with the X_1 image made in the kernel + cp2_correct's X_end slabs, one
              launch) vs Corr2 (cp2_correct rows + slabs)
  sf arms:    back dict cpx = 's1x1' / 's2x1' (kinds 'sfx' / 'sfx2'; sf_cpx.SFBackX: cp_compose2 on the SF layout + cpx) vs the arm's
              r5a fused3x back end
Dry mode (RTX 5090, spoofed B200): CuTe kernels are no-ops, the raw-CUDA back ends really run.
  CUTE_DSL_ARCH=sm_100a python tests/cp2x_back.py [--cases A,B,C,D,W,WD,S,S3,SW] [--no-reuse] [--out res.json]
Per case the pass outputs are made by the fp64 token loop (tests/reference.MockChain: piece 0 from h0 with v, pieces >= 1 from 0 with v,
their transfers from I with v = 0), stored as the kernel stores them (out_ext bf16 rows [0, T) + the Phi rows, fin3 = [X_1, B_1 ..,
M_1 ..] fp32) and written into every call object (c.out_ext, c.fin3) after one full dry call; then only c.correct() runs.
  cp2x (1) out_ext and st bitwise == shipped; (2) the same with grid 7 and slab weights w 0 / 1.5 (other partitions)
  sfx  (1) rows of pieces 0 / 1 bitwise == shipped; rows >= piece 2 and the state: TF32 compose class (count / max |d| reported);
       (2) grid 7 bitwise == the default grid
  both (3) FP64 (tests/reference.precision vs tests/reference.truth): o_max new <= 1.5 x shipped; s_max new <= 4 x shipped (cp2x) or
       <= max(4 x shipped, 4 x the FSTEP 4 back end on the same data, 2^-11) (sfx: the TF32 compose class, as tests/phc2_back.py)
       (4) a CUDA graph of c.correct() replayed 3x: out_ext / st bitwise == eager each time
       (5) reuse contract with the option on (tests/reuse.run_cell on the arm: launch log reused == fresh, kernel inputs, graph capture)
Prints PASS / FAIL lines and 'CP2X <ok>/<n> checks passed'; exit 1 on any failure."""
import argparse
import copy
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "bench"), str(ROOT)]
import reuse as RU  # noqa: E402  (installs the launch log first, as tests/reuse.py does)
import torch  # noqa: E402

D = 128
CP2SJ = "cp:cp2SJ_lzf5dx_rahWTME_x5rnq1_w4"
CASES = {   # id: (H, T, shipped arm, kinds, note)
    "A": (16, 4096, CP2SJ, ("cp2x", "cp2x2"), "H16 4K (routed cp2SJ cell)"),
    "B": (16, 8192, CP2SJ, ("cp2x", "cp2x2"), "H16 8K (routed)"),
    "C": (8, 8192, CP2SJ, ("cp2x", "cp2x2"), "H8 8K (cp2SJ, not routed: 504 tiles, 64 slabs)"),
    "D": (32, 2048, CP2SJ, ("cp2x", "cp2x2"), "H32 2K (256 slabs ~ the grid)"),
    "W": (16, 4096, CP2SJ, ("cp2x", "cp2x2"), "H16 4K, slow gates (dt_bias - 8: M_1 not ~0)"),
    "WD": (8, 2048, CP2SJ, ("cp2x", "cp2x2"), "H8 2K, slow gates (dt_bias - 30)"),
    "S": (8, 8192, "sf:4:onF:p3x", ("sfx", "sfx2"), "H8 8K sf:4 (routed arm), N 4"),
    "S3": (8, 4096, "sf:3:on:p3x4", ("sfx", "sfx2"), "H8 4K sf:3 FSTEP 4 (routed arm), N 3"),
    "SW": (8, 4096, "sf:4:on:p3x", ("sfx", "sfx2"), "H8 4K sf:4, slow gates (dt_bias - 8)"),
}
SLOW = {"W": 8.0, "WD": 30.0, "SW": 8.0}
SFX = {"sfx": "s1x1", "sfx2": "s2x1"}
U_TF32 = 2.0 ** -11


class Named(dict):
    label = "arm"

    def __format__(s, fmt):
        return s.label


def arm_of(spec, kind=None, back=None):
    """the arm `spec` with the new back end `kind` (cp2x* on cp2SJ, sfx* on sf arms) or with the sf back dict replaced by `back`"""
    from kda_b200 import arms as AR
    a = copy.deepcopy(AR.arm(spec))
    if kind in SFX:
        a["back"] = dict(a["back"], cpx=SFX[kind])
    elif kind:
        a["back"] = kind
    if back is not None:
        a["back"] = dict(back)
    tag = kind or (",".join(f"{k}={v}" for k, v in sorted(back.items())) if back else "")
    if tag:
        a["hy"]["key"] = f"{a['hy']['key']}|back={tag}"
    return a


def pass_outputs(c, inp, st0):
    """the CP pass outputs of call c (cu = c.cu_cp, N pieces) in fp64 (MockChain), stored as the kernel stores them -> (out_ext, fin3)"""
    from reference import MockChain
    q, k, v, g, beta, A_log, dt, _ = inp
    H, T, N, cu = c.H, c.T, c.N, list(c.cu_cp)
    cuts = cu[:N] + [T]
    m = MockChain(q, k, g, beta, A_log, dt, D ** -0.5)
    out_m = torch.zeros(1, T, H, D, dtype=torch.float64, device=q.device)
    fin_m = torch.zeros(N, H, D, D, dtype=torch.float32, device=q.device)
    init = torch.zeros(N, H, D, D, dtype=torch.float32, device=q.device)
    init[0] = st0.reshape(H, D, D)
    m(v, torch.tensor(cuts, device=q.device), init, out_m, fin_m)                 # piece 0 from h0, pieces >= 1 from 0 (v)
    out_t = torch.zeros_like(out_m)
    fin_t = torch.zeros(N - 1, H, D, D, dtype=torch.float32, device=q.device)
    m(torch.zeros_like(v), torch.tensor(cuts[1:], device=q.device), torch.eye(D, device=q.device).expand(N - 1, H, D, D).contiguous(),
      out_t, fin_t)                                                               # transfers of pieces >= 1 from I (v = 0)
    out_ext = torch.zeros(1, cu[-1], H, D, dtype=torch.bfloat16, device=q.device)
    out_ext[0, :T] = out_m[0].to(torch.bfloat16)
    for p in range(1, N):
        out_ext[0, cu[N - 1 + p]:cu[N + p]] = out_t[0, cuts[p]:cuts[p + 1]].to(torch.bfloat16)
    fin3 = torch.cat([fin_m, fin_t]).contiguous()
    return out_ext, fin3


def run_case(R, cid, kda_b200, IN, REF, S):
    H, T, spec, kinds, note = CASES[cid]
    tag = f"{cid} H{H} T{T}"
    print(f"## {tag}: {note}", flush=True)
    inp, st0 = IN.make_batch([T], H, "random")
    if cid in SLOW:
        inp = inp[:6] + (inp[6] - SLOW[cid],) + inp[7:]
    c_cur = kda_b200.make_call(*inp[:7], st0, spec=arm_of(spec), cu_seqlens=[T], h0=True)
    c_cur()
    torch.cuda.synchronize()
    out_ext, fin3 = pass_outputs(c_cur, inp, st0)
    N, cu = c_cur.N, list(c_cur.cu_cp)

    def feed(c):
        c.out_ext.copy_(out_ext)
        c.fin3.copy_(fin3)

    def run(c):
        feed(c)
        c.correct()
        torch.cuda.synchronize()
        return c.out_ext.clone(), c.st.clone()
    out_cur, st_cur = run(c_cur)
    R.check(f"{tag} shipped: piece-0 rows untouched, pieces >= 1 corrected", torch.equal(out_cur[0, :cu[1]], out_ext[0, :cu[1]])
            and not torch.equal(out_cur[0, cu[1]:T], out_ext[0, cu[1]:T]))
    ref = REF.truth(torch, inp, st0, [T])
    p_cur = REF.precision(torch, out_cur[:, :T], st_cur, ref)
    p_f4 = p_cur
    if kinds[0] in SFX and c_cur.a["back"].get("fstep") != 4:       # the TF32 compose class (FSTEP 4) on the same data
        c_f4 = kda_b200.make_call(*inp[:7], st0, spec=arm_of(spec, back=dict(fstep=4, p3=True, xh=True)), cu_seqlens=[T], h0=True)
        c_f4()
        o4, s4 = run(c_f4)
        p_f4 = REF.precision(torch, o4[:, :T], s4, ref)
        del c_f4
    res = dict(case=cid, H=H, T=T, N=N, cu=cu, spec=spec, cur=dict(prec=p_cur), prec_f4=p_f4)
    p2 = cu[2] if N > 2 else T
    for kind in kinds:
        k = f"{tag} {kind}"
        try:
            c = kda_b200.make_call(*inp[:7], st0, spec=arm_of(spec, kind), cu_seqlens=[T], h0=True)
        except AssertionError as ex:
            if "do not fit" in str(ex):
                print(f"SKIP {k}: {ex}", flush=True)
                continue
            raise
        c()
        torch.cuda.synchronize()
        out, stn = run(c)
        info = c.corr.info(c.cx) if kind not in SFX else c.corr.info()
        if kind in SFX:
            assert c.fin3.data_ptr() == c.corr.ws.data_ptr() and c.st.data_ptr() == c.corr.st.data_ptr(), "sfx views"
            same01 = torch.equal(out[0, :p2], out_cur[0, :p2]) and torch.equal(out[0, T:cu[N]], out_cur[0, T:cu[N]])
            nd = int((out[0, p2:T] != out_cur[0, p2:T]).sum())
            dmax = float((out[0, p2:T].float() - out_cur[0, p2:T].float()).abs().max()) if p2 < T else 0.0
            srel = float((stn - st_cur).double().norm() / st_cur.double().norm())
            R.check(f"{k} (1) rows of pieces 0 / 1 bitwise == shipped", same01,
                    f"rows >= {p2}: {nd} / {out[0, p2:T].numel()} bf16 differ, max |d| {dmax:.3e}; state rel diff {srel:.2e}; {info}")
            tab0, pc0 = c.corr.tab, c.corr.Pc
            c.corr.tab, c.corr.Pc = c.corr.cpx.plan(c.corr.segs, c.corr.tiles, grid=7)
            o7, s7 = run(c)
            R.check(f"{k} (2) grid 7 ({-(-c.corr.tiles // 7)} tiles / CTA, 3 X images per range): bitwise == default grid",
                    torch.equal(o7, out) and torch.equal(s7, stn), f"{int((o7 != out).sum())} bf16 differ")
            c.corr.tab, c.corr.Pc = tab0, pc0
        else:
            nd = int((out != out_cur).sum())
            R.check(f"{k} (1) out_ext and st bitwise == shipped cp2 (cp2_correct rows + slabs)", nd == 0 and torch.equal(stn, st_cur),
                    f"{nd} bf16 differ, st max |d| {float((stn - st_cur).abs().max()):.3e}; {info}")
            cx0 = c.cx
            for grid, w in ((7, None), (None, 0.0), (None, 1.5), (7, 1.5)):
                c.cx = c.corr.plan(H, c.r0, T, c.n1, grid=grid, w=w)
                c.st.zero_()
                o2, s2 = run(c)
                nd = int((o2 != out_cur).sum())
                R.check(f"{k} (2) grid {c.cx['grid']} w {c.cx['w']} (max {c.cx['max_tiles']} tiles / CTA): bitwise == shipped",
                        nd == 0 and torch.equal(s2, st_cur), f"{nd} bf16 differ")
            c.cx = cx0
        p_new = REF.precision(torch, out[:, :T], stn, ref)
        ro, rs = p_new["o_max"] / p_cur["o_max"], p_new["s_max"] / max(p_cur["s_max"], 1e-300)
        s_ref = 4.0 * p_cur["s_max"] if kind not in SFX else max(4.0 * p_cur["s_max"], 4.0 * p_f4["s_max"], U_TF32)
        R.check(f"{k} (3) FP64: o_max <= 1.5 x shipped, s_max <= " + ("4 x shipped" if kind not in SFX else "max(4 x shipped, 4 x F4, 2^-11)"),
                ro <= 1.5 and p_new["s_max"] <= s_ref and p_new["finite"],
                f"o_max {p_new['o_max']:.3e} vs {p_cur['o_max']:.3e} ({ro:.4f}), s_max {p_new['s_max']:.3e} vs {p_cur['s_max']:.3e} ({rs:.4f})"
                f" / F4 {p_f4['s_max']:.3e}")
        gr = torch.cuda.CUDAGraph()
        feed(c)
        with torch.cuda.graph(gr, stream=S):
            c.correct()
        ok = True
        for _ in range(3):
            feed(c)
            c.st.zero_()
            gr.replay()
            torch.cuda.synchronize()
            ok &= torch.equal(c.out_ext, out) and torch.equal(c.st, stn)
        R.check(f"{k} (4) graph of correct() replayed 3x == eager (bitwise)", ok)
        res[kind] = dict(prec=p_new, ratio_o=ro, ratio_s=rs, info=info)
        del gr, c
    del c_cur
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--reuse-cells", default="A,S")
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
            out.append(run_case(R, cid, kda_b200, IN, REF, S))
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            R.check(f"{cid} ran", False, f"{type(ex).__name__}: {ex}")
        for F in jit.loaded_forks():
            AR.reset_row(F)
        torch.cuda.empty_cache()
    if not a.no_reuse:                                  # (5) the reuse contract with the option on
        for cid in a.reuse_cells.split(","):
            H, T, spec, kinds, _ = CASES[cid]
            for kind in kinds:
                arm_ = Named(arm_of(spec, kind))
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
    print(f"CP2X {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    if a.out:
        json.dump(dict(checks=R.rows, cases=out), open(a.out, "w"), indent=1, default=str)
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
