"""sf back end 'cpx' (ksc/plan/e2e/CORR_KERNEL.md section 6.4, default off): CP-H's compose kernel cp_compose2 (csrc/cp_kernels2.cu) on
the SF CP layout, then the TMA correction cpx (csrc/cpx_corr.cu) over the pieces >= 1.  Host only: no kernel source or cubin change.
Selected by the sf arm's back dict key cpx = 's1x1' | 's2x1' (cp.CPCall; absent = the r5a fused back end, unchanged).

  ws       the compose workspace of LayoutSF = cph.Layout21 with B(p, h) = (p H + h) DD (fin3 slot p: X_1 for p = 0, B_p for p >= 1) and
           M(p, h) = ((N - 1 + p) H + h) DD (fin3 slot N - 1 + p): the pass's final states fin3 [2N - 1][H][128][128] are the prefix of ws
           (CPCall.fin3 = a view), so cph's HF compose programs run unchanged (sequential for N <= 4, prog_tree when it is shorter):
           X_1 = B_0, X_{p+1} = X_p M_p + B_p, X_N -> F(h) = the call's final state (CPCall.st = a view of ws); OP_STOREH writes the fp16
           images X16(p, h) = (p H + h) X16E halfs of X_1 .. X_{N-1}
  correct  cpx_<shape> over sf_segments: piece p >= 1 = one segment (Phi rows p0 = cu[N - 1 + p] .., o rows r0 = cu[p] .. in place,
           X slot p H + h), tiles head-major per piece, grid = min(tiles, co-resident CTAs); no flags (the kernel boundary orders compose
           before the correction)
Numerics: rows of pieces 0 / 1 bitwise == the r5a fused3x back ends (the image of X_1 is the fp16 RN of the fp32 B_0 = fused3x's fp32
staging; same correction arithmetic).  X_p (p >= 2) and the final state come from cp_compose2's tf32 (RNA) step with B_p seeded in the
accumulator (CP-H's compose; the PH back=cp2 class): not bitwise vs fused3's FSTEP 1 / 2 composes; FP64 gate (tests/cp2x_back.py)."""
from . import cph as CPH
from . import corr as R5
from .ph_cp2 import program

D = 128
DD = D * D
SHAPES = ("s1x1", "s2x1")


class LayoutSF(CPH.Layout21):
    """cph.Layout21 on the SF CP final states fin3 = [X_1, B_1 .. B_{N-1}, M_1 .. M_{N-1}] x H heads"""

    def B(s, p, h, r=0):
        return (p * s.H + h) * DD + r * CPH.SLAB

    def M(s, p, h, r=0):
        return ((s.N - 1 + p) * s.H + h) * DD + r * CPH.SLAB


def sf_segments(H, cu, T):
    """cpx segments of an SF CP call (out_ext [rows][H][128]; cu = [0, c1 .. c_{N-1}, T, T + L1, ..]): piece p >= 1 = one segment, X_p of
    head h at image slot p H + h (cp_compose2's X16(p, h)).  -> (segments, tiles)"""
    _, pcs = R5.pieces_of(list(cu), T)
    segs, t0 = [], 0
    for p, (r0, p0, n) in enumerate(pcs, start=1):
        assert n > 0 and n % 16 == 0, (p, n)
        ntpr = -(-n // R5.CPX_CT)
        segs.append(dict(t0=t0, ntpr=ntpr, nrows=n, xo=p * H, xs=1, ac=0, ar=p0, cc=0, cr=r0, sc=0, ss=1, sr=r0, **{"as": 1, "cs": 1}))
        t0 += H * ntpr
    assert len(segs) <= R5.CPX_NSEG, len(segs)
    return segs, t0


class SFBackX:
    """one SF CP call's back end (T, H, N, cu): launch(out_ext, ...) = compose(stream) + correct(out_ext, stream).  fin3 / st: the views
    CPCall uses for the pass's final states and the call's final state"""

    def __init__(s, torch, dev, H, T, N, cu, shape="s2x1", mode="auto"):
        assert shape in SHAPES, shape
        s.H, s.T, s.N, s.cu, s.shape = H, T, N, list(cu), shape
        s.lay = L = LayoutSF(N, H)
        s.ws = torch.zeros(L.total, dtype=torch.float32, device=dev)
        s.fin3 = s.ws[:(2 * N - 1) * L.slot].view(2 * N - 1, H, D, D)
        s.st = s.ws[L.fin:L.fin + L.slot].view(1, H, D, D)
        s.x16 = torch.zeros(N * H * CPH.X16E, dtype=torch.float16, device=dev)
        s.k2v = CPH.CPKernels2()
        s.cpx = R5.CpxCorr(dev, shape)
        progs, s.prog_info = program(L, s.cpx.n_sm, mode)
        t, s.max_ops = CPH._pack(progs)
        s.prog = t.to(dev)
        s.segs, s.tiles = sf_segments(H, cu, T)
        s.tab, s.Pc = s.cpx.plan(s.segs, s.tiles)
        s.maps = None

    def compose(s, stream):
        s.k2v.compose(s.ws, s.prog, s.max_ops, stream, h16=s.x16)

    def correct(s, out_ext, stream):
        if s.maps is None or s.maps[0] != out_ext.data_ptr():
            rows, cols = out_ext.shape[1], out_ext.shape[2] * D
            s.maps = (out_ext.data_ptr(), R5.bf16_map(s.cpx.cu, out_ext, rows, cols, 64), R5.bf16_map(s.cpx.cu, out_ext, rows, cols, 16))
        s.cpx.launch(s.maps[1], s.maps[1], s.maps[2], s.x16, s.tab, s.Pc, stream)

    def launch(s, out, fin, sbuf, st_out, H, cu, T, stream):
        """R5Corr.launch's signature (CPCall.correct): fin / st_out are this back end's own views, sbuf unused"""
        assert fin.data_ptr() == s.ws.data_ptr() and st_out.data_ptr() == s.st.data_ptr()
        s.compose(stream)
        s.correct(out, stream)

    def info(s):
        return dict(back=f"sfx_{s.shape}", compose=dict(s.prog_info, ctas=int(s.prog.shape[0]), tag=s.k2v.tag), corr=f"cpx_{s.shape}",
                    Pc=s.Pc, tiles=s.tiles, segs=len(s.segs), n_sm=s.cpx.n_sm, resident=s.cpx.resident, smem=s.cpx.smem)
