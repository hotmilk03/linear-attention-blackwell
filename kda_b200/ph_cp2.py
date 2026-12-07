"""PH back end 'cp2' (U2b candidate c, ksc/plan/unify/U2B_C.md): CP-H's compose kernel cp_compose2 (csrc/cp_kernels2.cu) on the PH layout,
then a correction-only r5a_fused3x launch (csrc/r5a_corr.cu, n_comp 0).  Host only: no kernel source, persistent kernel or P41_ change.
Selected by the ph arm field back = 'cp2' | 'cp2m' (absent / '' = the r5a fused3 back end, unchanged).

  pool     the PH pass's final states [2HN][128][128] (kernel head j = r HN + h N + p) are the prefix of the compose workspace ws: the pass
           writes straight into it (PHCall sets MapPass.fin to this view).  LayoutPH = cph.Layout21 with B(p, h) = (h N + p) DD and
           M(p, h) = (HN + h N + p) DD, so cph's HF compose programs run unchanged (sequential for N <= 4, prog_tree when it is shorter):
           X_1 = B_0, X_{p+1} = X_p M_p + B_p, X_N -> F(h) = the call's final state; OP_STOREH writes the fp16 image of X_p, p = 1 .. N - 1,
           at X16(p, h) = (p H + h) X16E halfs, [128][136] row-major = the r5a xh layout
  correct  r5a_fused3x_s2 with n_comp 0 (no compose CTA; every FSTEP's correction role is the same code) over the PH tile plan of
           corr.R5Corr.plan3 (the current back end's pinfo / strides) with one empty piece label inserted (x1img: piece p >= 1 = label
           p + 1, kernel N = N + 1), so every piece >= 1 stages its X from the fp16 image (fused3x: label >= 2 reads xh at
           ((label - 2) H + h) X16E; xh = X16(1, 0)) instead of X_1 from the fp32 pool; tiles in their natural order, an even split
           over min(ceil(tiles / tpc), co-resident) CTAs (tpc 1)
  flags    fused3x's tiles of label p >= 2 wait for cnt[p H + h] >= 8; its last CTA zeroes cnt[0 .. Nk H) and done = cnt[Nk H].
           'cp2':  cnt lives in ws; CTA 0's compose program starts with LOADZ <16 x 128 block of 1.0f> ; STOREZ <window [cnt + Nk H - 2048,
                   cnt + Nk H)> (fp32 1.0 = int 0x3F800000 >= 8; done is past the window) -> no extra graph node.  The kernel boundary
                   orders the flags after every image.
           'cp2m': cnt is its own tensor; a cuMemsetD32Async node sets cnt[2H .. Nk H) = 8 before the correction.
Numerics: rows of pieces 0 / 1 = the fused3 back end bit for bit (same correction code; the image of X_1 = fp16 RN of the fp32 B_0, the
values fused3x's fp32 staging makes).  X_p (p >= 2) and the final state come from cp_compose2's tf32 (RNA) step with B_p seeded in the
accumulator = CP-H's compose, vs fused3's split fp16 (FSTEP 2) / tf32 with B_p added after the MMAs (FSTEP 4): not bitwise; FP64 gate
(TF32 class).  Given the same X images the correction is bitwise (tests/phc2_back.py).
'cp2x' / 'cp2x2' / 'cp2x4' (CORR_KERNEL.md, default off): the same cp_compose2 program (no flag ops: nothing waits) + the TMA correction
cpx_s1x1 / cpx_s2x1 / cpx_s4x2 (csrc/cpx_corr.cu, corr.CpxCorr) over corr.ph_segments: piece p >= 1 reads X16(p, h) = the image 'cp2'
reads, with fused3x's correction arithmetic -> out and st bitwise == 'cp2' on the same pass outputs."""
import ctypes

from . import cph as CPH
from . import corr as R5

D = 128
DD = D * D
KINDS = ("cp2", "cp2m", "cp2x", "cp2x2", "cp2x4")
CPX = {"cp2x": "s1x1", "cp2x2": "s2x1", "cp2x4": "s4x2"}     # back kind -> cpx shape
CORR_K = "r5a_fused3x_s2"
WIN = 16 * D                      # one compose slab (LOADZ / STOREZ move 16 rows x 128 fp32)


class LayoutPH(CPH.Layout21):
    """cph.Layout21 (HF) on the PH pass's final states: B_p / M_p of head h = kernel heads h N + p / HN + h N + p"""

    def B(s, p, h, r=0):
        return (h * s.N + p) * DD + r * CPH.SLAB

    def M(s, p, h, r=0):
        return (s.N * s.H + h * s.N + p) * DD + r * CPH.SLAB


def program(L, n_sm, mode="auto"):
    """cph.best_program_cph on a Layout21 subclass (LayoutPH, sf_cpx.LayoutSF): sequential for N <= 4 (or mode 'seq'), else prog_tree
    when its depth + 2 is shorter"""
    seq = CPH.prog_sequential_hf(L)
    if L.N <= 4 or mode == "seq":
        return seq
    best = None
    for G in range(2, L.N):
        pr, info = CPH.prog_tree(L.N, L.H, G, n_sm, fin=True, h16=True, layout=type(L))     # LayoutPH (PH) / sf_cpx.LayoutSF (SF)
        if pr is not None and (best is None or info["depth"] < best[1]["depth"]):
            best = (pr, info)
    return best if best and best[1]["depth"] + 2 < seq[1]["depth"] else seq


class PHBackCP2:
    """one (T, H, N, pieces) PH call's back end: compose(stream) then correct(osrc, odst, stream); launch = both.
    x1img (default): the correction stages X_1 from its fp16 image too (cp_compose2 writes X16(1, h); same fp16 RN values as fused3x's
    fp32 -> fp16 staging, so the output is the same bits): the tile plan gets an empty piece label 1, real piece p >= 1 is label p + 1
    (kernel N = N + 1, xh = X16(1, 0)).  tpc: tiles per correction CTA (CTAs = min(ceil(tiles / tpc), co-resident)).
    kind cp2x*: x1img / tpc unused (cpx reads X16(p, h) for every piece p >= 1; grid = min(tiles, the shape's co-resident CTAs))."""
    _r5 = {}
    _cu = None

    def __init__(s, torch, dev, H, T, N, pa, kind="cp2", mode="auto", x1img=True, tpc=1):
        assert kind in KINDS, f"PH back end {kind!r}: one of {KINDS}"
        Nk = N + 1 if x1img else N                             # piece labels of the correction launch
        assert N >= 2 and Nk * H < WIN, (N, H)
        s.torch, s.H, s.T, s.N, s.pa, s.kind, s.x1img, s.tpc, s.Nk = torch, H, T, N, pa, kind, bool(x1img), int(tpc), Nk
        if dev not in PHBackCP2._r5:                           # the fused3x module + occupancy (k3 = r5a_fused3x_s2)
            PHBackCP2._r5[dev] = R5.R5Corr(dev, compose=2, fused=True, il=False, fstep=2, xh=True)
        s.r5 = r5 = PHBackCP2._r5[dev]
        assert r5.k3 == CORR_K, r5.k3
        s.k2v = CPH.CPKernels2()                               # the arch's default compose variant (B200: n2s1x0 = CP-H's)
        s.n_sm = r5.n_sm                                       # the REAL SM count (prog_tree's co-residency)
        s.lay = L = LayoutPH(N, H)
        HN = H * N
        s.one = L.total                                        # 16 x 128 fp32 1.0 (the flag source of 'cp2')
        s.win = s.one + WIN                                    # the flag window; cnt = its last Nk H words, done = the word after it
        s.cnt_off = s.win + WIN - Nk * H
        s.ws = torch.zeros(s.win + WIN + D, dtype=torch.float32, device=dev)
        s.ws[s.one:s.one + WIN] = 1.0
        s.pool = s.ws[:2 * HN * DD].view(1, 2 * HN, D, D)      # = MapPass.fin
        s.st = s.ws[L.fin:L.fin + L.slot].view(1, H, D, D)     # X_N, the call's final state
        s.x16 = torch.zeros((HN + 1) * CPH.X16E, dtype=torch.float16, device=dev)
        s.xh = s.x16[(1 if x1img else 2) * H * CPH.X16E:]      # fused3x reads label p >= 2 at ((p - 2) H + h) X16E
        progs, s.prog_info = program(L, s.n_sm, mode)
        s.cpx = None
        if kind in CPX:                                        # cp2x*: no flag ops (nothing waits); the cpx correction over the PH segments
            t, s.max_ops = CPH._pack(progs)
            s.prog = t.to(dev)
            s.cpx = R5.CpxCorr(dev, CPX[kind])
            bases = list(pa[2]) if len(pa) == 3 else [p * (T // N) for p in range(N + 1)]
            s.segs, s.tiles = R5.ph_segments(H, N, bases)
            s.tab, s.Pc = s.cpx.plan(s.segs, s.tiles)
            s.maps = None
            return
        if kind == "cp2":
            progs = [list(pr) for pr in progs]
            progs[0] = [(CPH.OP_LOADZ, s.one, -1, -1), (CPH.OP_STOREZ, s.win, -1, -1)] + progs[0]
            s.cnt = s.ws[s.cnt_off:]                           # an fp32 view: the kernel takes the pointer as int*
        else:
            s.cnt = torch.zeros(Nk * H + 1, dtype=torch.int32, device=dev)
        t, s.max_ops = CPH._pack(progs)
        s.prog = t.to(dev)
        s.pl = pl = r5.plan3(H, T, N, pa)                      # the current back end's tile plan (pinfo / strides); Pf / ord / fb unused
        info = [int(x) for x in pl["pinfo"].tolist()]          # 8 per piece p = 0 .. N - 1 (PF 0): tile base, r0, p0, nrows, ntpr, o0, ob, phb
        if x1img:                                              # label 1 = an empty piece at piece 1's tile base
            info = info[:8] + [info[8], info[9], info[10], 0, 0, info[13], info[14], info[15]] + info[8:]
        s.pinfo = torch.tensor(info, dtype=torch.int32, device=dev)
        tb = pl["tiles"]
        s.Pc = max(1, min(-(-tb // s.tpc), 2 * r5.n_sm, r5.resident3 or 2 * r5.n_sm))
        s.parti = torch.tensor([round(c * tb / s.Pc) for c in range(s.Pc + 1)], dtype=torch.int32, device=dev)
        s.ord = torch.arange(tb, dtype=torch.int32, device=dev)
        if kind == "cp2m" and PHBackCP2._cu is None:
            cu = ctypes.CDLL("libcuda.so.1")
            f = cu.cuMemsetD32Async
            f.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
            PHBackCP2._cu = cu

    def xslot(s, p):
        """offset (halfs) of X_p's fp16 image of head 0 in x16"""
        return p * s.H * CPH.X16E

    def compose(s, stream):
        s.k2v.compose(s.ws, s.prog, s.max_ops, stream, h16=s.x16)

    def correct(s, osrc, odst, stream):
        if s.cpx is not None:
            key = (osrc.data_ptr(), odst.data_ptr())
            if s.maps is None or s.maps[0] != key:             # osrc [1, L, 2HN, 128] (A and C boxes 64 x 64), odst [1, T, H, 128] (S 64 x 16)
                L, cs, T, cd = osrc.shape[1], osrc.shape[2] * D, odst.shape[1], odst.shape[2] * D
                c = s.cpx
                s.maps = (key, c.bf16_map(osrc, L, cs, 64), c.bf16_map(odst, T, cd, 16))
            return s.cpx.launch(s.maps[1], s.maps[1], s.maps[2], s.x16, s.tab, s.Pc, stream)
        H, Nk, pl = s.H, s.Nk, s.pl
        if s.kind == "cp2m" and Nk > 2:
            rc = PHBackCP2._cu.cuMemsetD32Async(ctypes.c_uint64(s.cnt.data_ptr() + 4 * 2 * H), 8, (Nk - 2) * H, ctypes.c_void_p(stream))
            assert rc == 0, f"cuMemsetD32Async {rc}"
        s.r5._raw(s.r5.fns[CORR_K], s.Pc, 128, s.r5.smem,
                  [osrc, odst, s.pool, pl["fb"], ("ll", pl["FHS"]), ("ll", pl["RS"]), ("ll", pl["DS"]), ("ll", pl["HS"]), pl["PF"],
                   s.pool, s.pool, s.parti, s.ord, s.pinfo, s.cnt, H, Nk, 0, s.xh], stream)

    def launch(s, osrc, odst, stream):
        s.compose(stream)
        s.correct(osrc, odst, stream)

    def info(s):
        if s.cpx is not None:
            return dict(back=s.kind, compose=dict(s.prog_info, ctas=int(s.prog.shape[0]), tag=s.k2v.tag), corr=f"cpx_{s.cpx.shape}",
                        Pc=s.Pc, tiles=s.tiles, segs=len(s.segs), n_sm=s.n_sm, resident=s.cpx.resident, smem=s.cpx.smem, arch=s.k2v.arch)
        return dict(back=s.kind, compose=dict(s.prog_info, ctas=int(s.prog.shape[0]), tag=s.k2v.tag), corr=CORR_K, Pc=s.Pc, x1img=s.x1img,
                    tiles=s.pl["tiles"], n_sm=s.n_sm, resident3=s.r5.resident3, arch=s.k2v.arch)
