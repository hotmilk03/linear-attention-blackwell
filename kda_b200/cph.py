"""CP-H world (short H, short T): N pieces per head in HF layout (H % 8 != 0: 2H kernel heads) or SF layout (2N - 1 sequences) on the
older generator line (persistent_cph, knob P41_ CPMAP-SF / CPMAP-HF / O16), then a tensor-core compose (cp_compose2) and correction
(cp_correct3h) from csrc/cp_kernels2.cu (+ cp21_new.cu), or both fused in one launch (CF arms, N <= 4: cp_corrfuse).
CPKernels2 (compose programs), CP21 (the runner), CPHCall (the routed v1a arm)."""
import ctypes

from . import arms as AR
from ._drv import CUBIN, arch_of

D = DK = 128
LB = -5.0
SLAB = 16 * 128
VARIANTS = {"n2s1x0": dict(NST=2, SPLIT=1, XMODE=0, TMAP=1), "n3s1x0": dict(NST=3, SPLIT=1, XMODE=0, TMAP=1),
            "n2s1x2": dict(NST=2, SPLIT=1, XMODE=2, TMAP=1), "n2s3x0": dict(NST=2, SPLIT=3, XMODE=0, TMAP=1),
            "r2s1x0": dict(NST=2, SPLIT=1, XMODE=0, TMAP=0),                       # row bulk copies (reference)
            "n1s1x0": dict(NST=1, SPLIT=1, XMODE=0, TMAP=1), "n1s1x2": dict(NST=1, SPLIT=1, XMODE=2, TMAP=1),
            "n1s3x0": dict(NST=1, SPLIT=3, XMODE=0, TMAP=1), "r1s1x0": dict(NST=1, SPLIT=1, XMODE=0, TMAP=0)}
for _t, _c in VARIANTS.items():                           # correct3 pipeline: B200 4 stages + 2 X buffers; 5090 1 + 1
    _c.setdefault("CNST", 4 if _t[1] != "1" else 1)
    _c.setdefault("XBUF", 2 if _t[1] != "1" else 1)
ARCH_VARIANTS = {"sm_100a": ("n2s1x0", "n3s1x0", "n2s1x2", "n2s3x0", "r2s1x0"), "sm_120a": ("n1s1x0", "n1s1x2", "n1s3x0", "r1s1x0")}
OP_END, OP_LOADZ, OP_STOREZ, OP_STEP, OP_BARRIER, OP_STOREH = 0, 1, 2, 3, 4, 5
XB, X16E = 136, 128 * 136                                  # fp16 X_p image for cp_correct3: [128][136] halfs per (p, h)


class Layout:
    def __init__(s, N, H):
        s.N, s.H = N, H
        s.slot = H * D * D
        s.bf, s.mf = 0, N * s.slot
        s.carry = s.mf + (N - 1) * s.slot
        s.comp = s.carry + N * s.slot
        s.fin = s.comp + 2 * N * s.slot
        s.total = s.fin + s.slot

    def B(s, p, h, r=0):
        return s.bf + p * s.slot + h * D * D + r * SLAB

    def M(s, p, h, r=0):                                   # M_p (p >= 1) is pool slot p - 1
        return s.mf + (p - 1) * s.slot + h * D * D + r * SLAB

    def C(s, p, h, r=0):
        return s.carry + p * s.slot + h * D * D + r * SLAB

    def Q(s, p, h, r=0):                                   # composite [c; A] of element p: 256 rows
        return s.comp + 2 * p * s.slot + h * 2 * D * D + r * SLAB

    def F(s, h, r=0):
        return s.fin + h * D * D + r * SLAB

    def X16(s, p, h, r=0):                                 # halfs into the fp16 X image buffer [N][H][128][136]
        return (p * s.H + h) * X16E + r * 16 * XB


def _pack(progs):
    import torch
    n = max(len(p) for p in progs) + 1
    t = torch.zeros(len(progs), n, 4, dtype=torch.int32)
    for i, p in enumerate(progs):
        for j, op in enumerate(p + [(OP_END, -1, -1, -1)]):
            t[i, j] = torch.tensor(op, dtype=torch.int32)
    return t, n


def tree_groups(N, G):
    E = list(range(1, N))
    return [(E[i], min(E[i] + G, N)) for i in range(0, len(E), G)]       # [start, end) element ranges


def prog_tree(N, H, G, n_sm, fin=True, h16=False, layout=None):
    L = (layout or Layout)(N, H)
    groups = tree_groups(N, G)
    big = [(j, a, b) for j, (a, b) in enumerate(groups) if b - a >= 2]
    n_cta = max(16 * H * len(big), 8 * H, 1)
    if n_cta > n_sm:
        return None, None
    progs = [[] for _ in range(n_cta)]
    i = 0                                                  # phase 1: group prefixes, 16 slabs of [c; A]
    for j, a, b in big:
        for h in range(H):
            for r in range(16):
                z = L.B(a, h, r) if r < 8 else L.M(a, h, r - 8)
                ops = [(OP_LOADZ, z, -1, -1)]
                for p in range(a + 1, b):
                    ops.append((OP_STEP, L.M(p, h), L.B(p, h, r) if r < 8 else -1, L.Q(p, h, r)))
                progs[i] += ops
                i += 1
    for pr in progs:
        pr.append((OP_BARRIER, -1, -1, -1))
    i = 0                                                  # phase 2: sequential over group ends
    for h in range(H):
        for r in range(8):
            ops = [(OP_LOADZ, L.B(0, h, r), -1, -1), (OP_STOREZ, L.C(1, h, r), -1, -1)]
            if h16:
                ops.append((OP_STOREH, L.X16(1, h, r), -1, -1))
            for a, b in groups:
                last = b - 1
                m, bias = (L.M(a, h), L.B(a, h, r)) if last == a else (L.Q(last, h, 8), L.Q(last, h, r))
                out = L.C(b, h, r) if b < N else (L.F(h, r) if fin else -1)
                ops.append((OP_STEP, m, bias, out))
                if h16 and b < N:
                    ops.append((OP_STOREH, L.X16(b, h, r), -1, -1))
            progs[i] += ops
            i += 1
    for pr in progs:
        pr.append((OP_BARRIER, -1, -1, -1))
    tasks = []                                             # phase 3: X_q = X_{e_j} A_{q-1} + c_{q-1}, q inside a group
    for a, b in groups:
        for h in range(H):
            for r in range(8):
                for q in range(a + 1, b):
                    c = q - 1
                    m, bias = (L.M(a, h), L.B(a, h, r)) if c == a else (L.Q(c, h, 8), L.Q(c, h, r))
                    tasks.append((L.C(a, h, r), m, bias, L.C(q, h, r), L.X16(q, h, r)))
    per = [[] for _ in range(n_cta)]
    for k, tk in enumerate(tasks):
        per[k * n_cta // max(1, len(tasks))].append(tk)
    for ci, tl in enumerate(per):
        for z, m, bias, out, x16 in tl:                    # a STEP overwrites Z: every task reloads X_{e_j}
            progs[ci].append((OP_LOADZ, z, -1, -1))
            progs[ci].append((OP_STEP, m, bias, out))
            if h16:
                progs[ci].append((OP_STOREH, x16, -1, -1))
    p1 = max(0, max((b - a for a, b in groups), default=1) - 1)
    p3 = max((sum(1 for o in pr[pr.index((OP_BARRIER, -1, -1, -1), pr.index((OP_BARRIER, -1, -1, -1)) + 1):] if o[0] == OP_STEP)
              for pr in progs), default=0)
    return progs, dict(mode="tree", G=G, groups=len(groups), depth=p1 + len(groups) + p3, p1=p1, p2=len(groups), p3=p3,
                       ctas=n_cta)


def prog_sequential(N, H, fin=True, h16=False):
    L = Layout(N, H)
    progs = []
    for h in range(H):
        for r in range(8):
            ops = [(OP_LOADZ, L.B(0, h, r), -1, -1), (OP_STOREZ, L.C(1, h, r), -1, -1)]
            if h16:
                ops.append((OP_STOREH, L.X16(1, h, r), -1, -1))
            for p in range(1, N):
                out = L.C(p + 1, h, r) if p + 1 < N else (L.F(h, r) if fin else -1)
                ops.append((OP_STEP, L.M(p, h), L.B(p, h, r), out))
                if h16 and p + 1 < N:
                    ops.append((OP_STOREH, L.X16(p + 1, h, r), -1, -1))
            progs.append(ops)
    return progs, dict(mode="seq", depth=N - 1, ctas=8 * H)


def best_program(N, H, n_sm, fin=True, mode="auto", h16=False):
    """mode 'seq' | 'tree' | 'auto' (fewest sequential steps, + 2 per grid barrier); h16: also write the fp16 X images."""
    seq = prog_sequential(N, H, fin, h16)
    if mode == "seq" or N <= 4:
        return seq
    best = None
    for G in range(2, N):
        pr, info = prog_tree(N, H, G, n_sm, fin, h16)
        if pr is None:
            continue
        if best is None or info["depth"] < best[1]["depth"]:
            best = (pr, info)
    if mode == "tree":
        return best if best else seq
    return best if best and best[1]["depth"] + 2 < seq[1]["depth"] else seq


class CPKernels2:
    _mods = {}

    def __init__(s, tag=None, arch=None):
        import torch
        torch.zeros(1, device="cuda")
        s.arch = arch or arch_of("cuda")
        s.tag = tag or ARCH_VARIANTS[s.arch][0]
        s.cfg = VARIANTS[s.tag]
        s.cu = ctypes.CDLL("libcuda.so.1")
        s.cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        key = (s.tag, s.arch)
        if key not in CPKernels2._mods:
            mod = ctypes.c_void_p()
            assert s.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"cp2_{s.tag}_{s.arch}.cubin").read_bytes())) == 0
            fns = {}
            for nm in ("cp_compose2", "cp_correct2", "cp2_info", "cp_correct3", "cp3_info"):
                f = ctypes.c_void_p()
                assert s.cu.cuModuleGetFunction(ctypes.byref(f), mod, nm.encode()) == 0, nm
                fns[nm] = f
            o = torch.zeros(6, dtype=torch.int32, device="cuda")
            torch.cuda.current_stream().synchronize()   # the zero-fill runs on torch's (non-blocking) current stream, the probe on stream 0
            s._raw(fns["cp2_info"], 1, 1, 0, [o], 0)
            torch.cuda.synchronize()
            smc, smr, nst, split, xmode, tmap = o.tolist()
            assert (nst, split, xmode, tmap) == (s.cfg["NST"], s.cfg["SPLIT"], s.cfg["XMODE"], s.cfg["TMAP"])
            o3 = torch.zeros(3, dtype=torch.int32, device="cuda")
            torch.cuda.current_stream().synchronize()   # (as above: else the fill can land after the probe -> zeros -> the assert)
            s._raw(fns["cp3_info"], 1, 1, 0, [o3], 0)
            torch.cuda.synchronize()
            sm3, cnst, xbuf = o3.tolist()
            assert (cnst, xbuf) == (s.cfg["CNST"], s.cfg["XBUF"]), (cnst, xbuf)
            for nm, sm in (("cp_compose2", smc), ("cp_correct2", smr), ("cp_correct3", sm3)):
                assert s.cu.cuFuncSetAttribute(fns[nm], 8, ctypes.c_int(sm)) == 0, (nm, sm)
            CPKernels2._mods[key] = (mod, fns, smc, smr, sm3)
        s.mod, s.fns, s.smem_c, s.smem_r, s.smem_3 = CPKernels2._mods[key]
        s._maps = {}
        s._bar = torch.zeros(2, dtype=torch.int32, device="cuda")

    def _raw(s, fn, grid, block, smem, args, stream):
        keep = []
        for a in args:
            if isinstance(a, ctypes.Array):                 # by-value struct (CUtensorMap): pass its bytes
                keep.append(a)
            else:
                keep.append(ctypes.c_int(a) if isinstance(a, int) else ctypes.c_void_p(0 if a is None else a.data_ptr()))
        argv = (ctypes.c_void_p * len(keep))(*[ctypes.addressof(x) for x in keep])
        rc = s.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, ctypes.c_void_p(stream), argv, None)
        assert rc == 0, f"cuLaunchKernel rc={rc}"

    def tensor_map(s, base):
        """2D view of the fp32 workspace: [rows = numel / 128, 128 cols], box 32 cols x 128 rows, SWIZZLE_128B (cached)."""
        key = (base.data_ptr(), base.numel())
        if getattr(s, "_tm_key", None) != key:
            tm = (ctypes.c_uint64 * 16)()
            dims = (ctypes.c_uint64 * 2)(128, base.numel() // 128)
            strides = (ctypes.c_uint64 * 1)(512)
            box = (ctypes.c_uint32 * 2)(32, 128)
            es = (ctypes.c_uint32 * 2)(1, 1)
            f = s.cu.cuTensorMapEncodeTiled
            f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            rc = f(ctypes.byref(tm), 7, 2, ctypes.c_void_p(base.data_ptr()), dims, strides, box, es, 0, 3, 2, 0)
            assert rc == 0, f"cuTensorMapEncodeTiled rc={rc}"
            s._tm, s._tm_key = tm, key
        return s._tm

    def compose(s, base, prog, max_ops, stream, h16=None):
        """base: fp32 workspace (Layout); prog: int32 [n_cta, max_ops, 4] on the device (all CTAs co-resident);
        h16: fp16 X image buffer (programs built with h16=True write it)."""
        tm = s.tensor_map(base) if s.cfg["TMAP"] else (ctypes.c_uint64 * 16)()
        s._raw(s.fns["cp_compose2"], prog.shape[0], 160, s.smem_c, [tm, base, prog, max_ops, s._bar, h16], stream)

    def bf16_map(s, t, rows_box):
        """2D map of a [1, T, H, 128] bf16 tensor as [T rows, H*128 cols]: box 64 cols x rows_box rows, SWIZZLE_128B."""
        key = (t.data_ptr(), t.shape[1], t.shape[2], rows_box)
        if key not in s._maps:
            T, H = t.shape[1], t.shape[2]
            tm = (ctypes.c_uint64 * 16)()
            dims = (ctypes.c_uint64 * 2)(H * 128, T)
            strides = (ctypes.c_uint64 * 1)(H * 256)
            box = (ctypes.c_uint32 * 2)(64, rows_box)
            es = (ctypes.c_uint32 * 2)(1, 1)
            f = s.cu.cuTensorMapEncodeTiled
            f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            rc = f(ctypes.byref(tm), 9, 2, ctypes.c_void_p(t.data_ptr()), dims, strides, box, es, 0, 3, 2, 0)
            assert rc == 0, f"cuTensorMapEncodeTiled(bf16) rc={rc}"
            s._maps[key] = tm
        return s._maps[key]

    def correct3(s, otr, out, x16, units, ranges, H, stream):
        """persistent TMA-fed correction; units / ranges from unit_table (same cuts and H)."""
        if units.shape[0] == 0:
            return
        s._raw(s.fns["cp_correct3"], ranges.shape[0], 160, s.smem_3,
               [s.bf16_map(otr, 64), s.bf16_map(out, 64), s.bf16_map(out, 16), x16, units, ranges, H], stream)

    def correct(s, otr, out, carry, items, H, stream, n_sm=148, per_sm=4):
        n = items.shape[0]
        if n:
            s._raw(s.fns["cp_correct2"], min(n, per_sm * n_sm), 128, s.smem_r, [otr, out, carry, items, n, H], stream)


class Layout21(Layout):
    """HF: pool = the kernel's final states [p][2H] (main p heads 0..H-1, transfer p heads H..2H-1); the rest after 2N slots"""

    def __init__(s, N, H):
        s.N, s.H = N, H
        s.slot = H * D * D
        s.bf, s.mf = 0, s.slot                              # unused by B / M below
        s.carry = 2 * N * s.slot
        s.comp = s.carry + N * s.slot
        s.fin = s.comp + 2 * N * s.slot
        s.total = s.fin + s.slot

    def B(s, p, h, r=0):
        return 2 * p * s.slot + h * D * D + r * SLAB

    def M(s, p, h, r=0):
        return (2 * p + 1) * s.slot + h * D * D + r * SLAB


def prog_sequential_hf(L, fin=True, h16=True):
    """prog_sequential over a Layout21 (HF) object"""
    N, H = L.N, L.H
    progs = []
    for h in range(H):
        for r in range(8):
            ops = [(OP_LOADZ, L.B(0, h, r), -1, -1), (OP_STOREZ, L.C(1, h, r), -1, -1)]
            if h16:
                ops.append((OP_STOREH, L.X16(1, h, r), -1, -1))
            for p in range(1, N):
                out = L.C(p + 1, h, r) if p + 1 < N else (L.F(h, r) if fin else -1)
                ops.append((OP_STEP, L.M(p, h), L.B(p, h, r), out))
                if h16 and p + 1 < N:
                    ops.append((OP_STOREH, L.X16(p + 1, h, r), -1, -1))
            progs.append(ops)
    return progs, dict(mode="seq", depth=N - 1, ctas=8 * H)


def best_program_cph(L, n_sm, mode="auto"):
    """SF uses the CK2 programs (seq / tree); HF: sequential for N <= 4, else prog_tree re-targeted to the HF layout"""
    if not isinstance(L, Layout21):
        return best_program(L.N, L.H, n_sm, fin=True, mode=mode, h16=True)
    if L.N <= 4 or mode == "seq":
        return prog_sequential_hf(L)
    best = None
    for G in range(2, L.N):
        pr, info = prog_tree(L.N, L.H, G, n_sm, fin=True, h16=True, layout=Layout21)
        if pr is not None and (best is None or info["depth"] < best[1]["depth"]):
            best = (pr, info)
    seq = prog_sequential_hf(L)
    return best if best and best[1]["depth"] + 2 < seq[1]["depth"] else seq


def piece_cuts(T, N, align=64):
    """N pieces, 64-aligned, as equal as possible (the longer ones last)"""
    nb = T // align
    assert nb * align == T and nb >= N
    base, extra = divmod(nb, N)
    cuts = [0]
    for p in range(N):
        cuts.append(cuts[-1] + (base + (1 if p >= N - extra else 0)) * align)
    return cuts


def unit_table(cuts, H, n_sm, hf, tile=64):
    """units (p, h, tok0, x16 slot): SF pieces p >= 1; HF p >= 0 (p = 0 -> zero slot N H); ranges: <= n_sm balanced contiguous"""
    N = len(cuts) - 1
    rows = []
    for p in range(0 if hf else 1, N):
        for h in range(H):
            for t0 in range(cuts[p], cuts[p + 1], tile):
                rows.append((p, h, t0, p * H + h if p > 0 else N * H))
    n = len(rows)
    G = max(1, min(n_sm, n))
    return rows, [(i * n // G, (i + 1) * n // G) for i in range(G)]


class CP21:
    """one (T, H, N, mode) back end: compose workspace, x16, programs, units; phase_compose / phase_correct (separate) or fused (CF)"""
    _mods = {}

    def __init__(s, T, H, N, dev, hf, tag=None, cf=False, n_sm=None, cuts=None):
        import torch
        s.k2v = CPKernels2(tag)
        s.tag, s.arch = s.k2v.tag, s.k2v.arch
        s.T, s.H, s.N, s.hf, s.cf = T, H, N, hf, cf
        s.cuts = list(cuts) if cuts is not None else piece_cuts(T, N)
        assert len(s.cuts) == N + 1 and s.cuts[0] == 0 and s.cuts[-1] == T and all(c % 64 == 0 for c in s.cuts)
        s.L = s.cuts[1]                                     # SF: otr row of main row t = t + T - cuts[1] (any 64-aligned cuts)
        s.n_sm = n_sm or torch.cuda.get_device_properties(dev).multi_processor_count
        s.lay = Layout21(N, H) if hf else Layout(N, H)
        s.ws_c = torch.zeros(s.lay.total, dtype=torch.float32, device=dev)
        s.x16 = torch.zeros((N * H + 1) * X16E, dtype=torch.float16, device=dev)
        progs, s.prog_info = best_program_cph(s.lay, s.n_sm, "seq" if cf else "auto")
        rows, rng = unit_table(s.cuts, H, s.n_sm, hf)
        if cf:
            assert s.prog_info["mode"] == "seq" and N <= 4
            G = max(len(progs), len(rng))
            assert G <= s.n_sm, (G, s.n_sm)
            s.n_comp = len(progs)
            progs = progs + [[] for _ in range(G - len(progs))]
            rng = rng + [(0, 0)] * (G - len(rng))
            s.flags = torch.zeros(N * H + 1, dtype=torch.int32, device=dev)
        t, s.max_ops = _pack(progs)
        s.prog = t.to(dev)
        s.units = torch.tensor(rows, dtype=torch.int32, device=dev).contiguous()
        s.ranges = torch.tensor(rng, dtype=torch.int32, device=dev).contiguous()
        s.fin_ws = s.ws_c[s.lay.fin:s.lay.fin + s.lay.slot].view(H, D, D)
        key = (s.tag, s.arch)
        if key not in CP21._mods:
            cu = s.k2v.cu
            mod = ctypes.c_void_p()
            assert cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"cp21_{s.tag}_{s.arch}.cubin").read_bytes())) == 0
            fns = {}
            for nm in ("cp_correct3h", "cp_corrfuse", "cp21_info"):
                f = ctypes.c_void_p()
                assert cu.cuModuleGetFunction(ctypes.byref(f), mod, nm.encode()) == 0, nm
                fns[nm] = f
            o = torch.zeros(6, dtype=torch.int32, device=dev)
            torch.cuda.current_stream(dev).synchronize()   # the zero-fill on torch's current stream before the stream-0 probe
            s.k2v._raw(fns["cp21_info"], 1, 1, 0, [o], 0)
            torch.cuda.synchronize()
            sm3, smf, cnst, xbuf, nst, split = o.tolist()
            cfg = VARIANTS[s.tag]
            assert (cnst, xbuf, nst, split) == (cfg["CNST"], cfg["XBUF"], cfg["NST"], cfg["SPLIT"]), (o.tolist(), cfg)
            for nm, sm in (("cp_correct3h", sm3), ("cp_corrfuse", smf)):
                assert cu.cuFuncSetAttribute(fns[nm], 8, ctypes.c_int(sm)) == 0, (nm, sm)
            CP21._mods[key] = (mod, fns, sm3, smf)
        s.mod, s.fns, s.smem_3, s.smem_f = CP21._mods[key]

    def state_pool(s):
        """the hybrid's final-state buffer = the compose pool prefix ((2N - 1) H slots SF, 2 N H slots HF)"""
        n = 2 * s.N * s.H if s.hf else (2 * s.N - 1) * s.H
        return s.ws_c[:n * D * D].view(n, D, D)

    def maps(s, out_k, out_user):
        """(tm_a, tm_c, tm_s): SF out_k = out_v [1, (2N-1) L, H, 128] (user = out_v[:, :T]); HF out_k = out8 [1, T, 2H, 128]"""
        k = s.k2v
        if s.hf:
            return k.bf16_map(out_k, 64), k.bf16_map(out_k, 64), k.bf16_map(out_user, 16)
        otr = out_k[:, s.T - s.L:]
        return k.bf16_map(otr, 64), k.bf16_map(out_user, 64), k.bf16_map(out_user, 16)

    def phase_compose(s, fin, stream):
        s.k2v.compose(s.ws_c, s.prog, s.max_ops, stream, h16=s.x16)
        if fin is not None:
            fin.copy_(s.fin_ws)

    def phase_correct(s, out_k, out_user, stream):
        a, c, st = s.maps(out_k, out_user)
        s.k2v._raw(s.fns["cp_correct3h"], s.ranges.shape[0], 160, s.smem_3,
                   [a, c, st, s.x16, s.units, s.ranges, s.H, s.H if s.hf else 0], stream)

    def phase_fused(s, out_k, out_user, fin, stream):
        a, c, st = s.maps(out_k, out_user)
        tm = s.k2v.tensor_map(s.ws_c)
        s.k2v._raw(s.fns["cp_corrfuse"], s.ranges.shape[0], 160, s.smem_f,
                   [tm, s.ws_c, s.prog, s.max_ops, s.n_comp, s.flags, s.N * s.H, s.x16, a, c, st, s.units, s.ranges, s.H,
                    s.H if s.hf else 0], stream)
        if fin is not None:
            fin.copy_(s.fin_ws)

    def info(s):
        return dict(mode="HF" if s.hf else "SF", cf=s.cf, compose=s.prog_info, units=int(s.units.shape[0]), ctas=int(s.ranges.shape[0]),
                    tag=s.tag, arch=s.arch)


# ---------------------------------------------------------------------------------------------------------------- the CP-H call
def layout(torch, a, inp, st0, h0, cuts=None):
    """kernel-side tensors of one CP-H call (HF: 2H kernel heads [main | transfer], N sequences of the piece cuts)"""
    q, k, v, graw, beta, A_log, dt, cu_in = inp
    T, H, dev = q.shape[1], q.shape[2], q.device
    N = a["N"]
    hf = a["hf"]
    cuts = list(cuts) if cuts is not None else piece_cuts(T, N)
    L = cuts[1]
    lay = dict(N=N, H=H, T=T, L=L, cuts=cuts, hf=hf)
    if (2 * H if hf else H) % 8:      # the persistent kernel runs 8-head groups: HF at H 2 (4 kernel heads) gave wrong output (axes1)
        raise ValueError(f"CP-H: {2 * H if hf else H} kernel heads (H {H}, hf {hf}) is not a multiple of 8; route this H elsewhere (PH)")
    if hf:
        Hk = 2 * H
        lay.update(Hk=Hk, cu=torch.tensor(cuts, dtype=torch.int32, device=dev),
                   A=torch.cat([A_log.reshape(H)] * 2).contiguous(), dt=torch.cat([dt.reshape(H, DK)] * 2).reshape(-1).contiguous(),
                   beta_k=torch.empty(1, T, Hk, dtype=beta.dtype, device=dev),
                   out_k=torch.zeros(1, T, Hk, DK, dtype=torch.bfloat16, device=dev),
                   out_user=torch.zeros(1, T, H, DK, dtype=torch.bfloat16, device=dev))
        init = torch.zeros(N, Hk, DK, DK, dtype=torch.float32, device=dev)
        init[:, H:] = torch.eye(DK, dtype=torch.float32, device=dev)
        nseq = N
    else:
        Hk = H
        cu = cuts + [T + c - L for c in cuts[2:]]
        out_k = torch.zeros(1, 2 * T - L, H, DK, dtype=torch.bfloat16, device=dev)
        lay.update(Hk=Hk, cu=torch.tensor(cu, dtype=torch.int32, device=dev), A=A_log, dt=dt, beta_k=beta, out_k=out_k,
                   out_user=out_k[:, :T])
        init = torch.zeros(2 * N - 1, H, DK, DK, dtype=torch.float32, device=dev)
        init[N:] = torch.eye(DK, dtype=torch.float32, device=dev)
        nseq = 2 * N - 1
    if st0 is not None and h0:
        init[0, :H] = st0.reshape(H, DK, DK)
    lay.update(init=init, nseq=nseq, offsets=[int(x) for x in lay["cu"].tolist()])
    return lay


class CPHCall:
    """one CP-H arm on one (T, H) call: persistent pass -> compose -> correct (CF arms: one fused compose + correct launch).
    out [1, T, H, 128] bf16; st [1, H, 128, 128] fp32"""

    def __init__(self, torch, F, a, inp, st0, T, h0=True, n_sm=None):
        self.torch, self.F, self.a, self.inp = torch, F, a, inp
        dev = inp[0].device
        self.lay = lay = layout(torch, a, inp, st0, h0)
        N, H = lay["N"], lay["H"]
        with AR.knobs(F, a):
            lay["plan"] = F.make_plan(lay["offsets"], lay["Hk"], dev)
        self.r = CP21(lay["T"], H, N, dev, lay["hf"], tag=a["tag"] if a["tag"] != "n2s1x0" else None, cf=a["cf"], n_sm=n_sm,
                      cuts=lay["cuts"])
        self.pool = self.r.state_pool().view(lay["nseq"], lay["Hk"], DK, DK)
        self.st = self.r.fin_ws.view(1, H, DK, DK)
        self.out = lay["out_user"]
        self.st_h0 = st0.reshape(H, DK, DK) if (st0 is not None and h0) else None

    def main(self):
        lay, inp = self.lay, self.inp
        q, k, v, graw, beta, A_log, dt, cu_in = inp
        with AR.knobs(self.F, self.a) as f:
            if self.st_h0 is not None:
                lay["init"][0, :lay["H"]].copy_(self.st_h0)
            if lay["hf"]:
                self.torch.cat([beta, beta], dim=-1, out=lay["beta_k"])
            f.fwd(q, k, v, graw, lay["beta_k"], DK ** -0.5, lay["out_k"], lay["A"], lay["dt"], LB, initial_state=lay["init"],
                  final_state=self.pool, cu_seqlens=lay["cu"], plan=lay["plan"])

    def correct(self):
        s = self.torch.cuda.current_stream().cuda_stream
        if self.a["cf"]:
            self.r.phase_fused(self.lay["out_k"], self.lay["out_user"], None, s)
            return
        self.r.phase_compose(None, s)
        self.r.phase_correct(self.lay["out_k"], self.lay["out_user"], s)

    def refresh(self):
        """reuse with new inputs (kda_b200.api reuse contract; ksc/plan/e2e/CP_REUSE.md §4): q / k / v / g are read in place by fwd; beta
        per call (HF: cat into beta_k in main(); SF: beta_k IS beta); h0 per call (st_h0 = a view of st0, copied into init[0] in main());
        A_log / dt_bias: SF passes them through, HF lays them out per kernel head [main | transfer] at construction -> re-lay them here"""
        lay = self.lay
        if lay["hf"]:
            H = lay["H"]
            A_log, dt = self.inp[5], self.inp[6]
            lay["A"].view(2, H).copy_(A_log.reshape(1, H).expand(2, H))
            lay["dt"].view(2, H, DK).copy_(dt.reshape(1, H, DK).expand(2, H, DK))

    def __call__(self):
        self.main()
        self.correct()


# ---------------------------------------------------------------------------------------------- CP-H v0 (world cph0) and its fold layout
def fold_inputs(torch, inp, st0, N):
    """FOLD layout of CP-H v0 (and of the pad world, N = 1): the N main pieces (v, init h0 / 0) and the N - 1 transfer pieces (v = 0,
    init I) of ONE sequence become head blocks of one single-sequence call [1, L, H', 128], L = T / N, H' = (2N - 1) H rounded up to a
    multiple of 8 (pad heads are zeros).  Block b < N = main piece b, block N + p - 1 = transfer piece p.  Laid out once, outside the call."""
    q, k, v, graw, beta, A_log, dt, cu = inp
    T, H, dev = q.shape[1], q.shape[2], q.device
    assert T % (64 * N) == 0, f"T {T} must split into N {N} pieces of whole 64-token windows"
    L = T // N
    nb = 2 * N - 1
    Hp = -(-nb * H // 8) * 8
    bl = [(b, False) for b in range(N)] + [(p, True) for p in range(1, N)]

    def fold(x, zero_transfer=False):
        y = torch.zeros((1, L, Hp) + tuple(x.shape[3:]), dtype=x.dtype, device=dev)
        for b, (p, tr) in enumerate(bl):
            if not (zero_transfer and tr):
                y[0, :, b * H:(b + 1) * H] = x[0, p * L:(p + 1) * L]
        return y
    hidx = torch.arange(Hp, device=dev) % H
    st_init = torch.zeros(1, Hp, D, D, dtype=torch.float32, device=dev)
    st_init[0, :H] = st0.reshape(H, D, D)
    st_init[0, N * H:nb * H] = torch.eye(D, dtype=torch.float32, device=dev)
    return dict(q=fold(q), k=fold(k), v=fold(v, zero_transfer=True), g=fold(graw), b=fold(beta), A=A_log.reshape(H)[hidx].contiguous(),
                dt=dt.reshape(H, D)[hidx].reshape(-1).contiguous(), cu=torch.tensor([0, L], dtype=cu.dtype, device=dev), st_init=st_init,
                L=L, N=N, H=H, Hp=Hp, nb=nb, T=T)


def fold_units(N, L, H, n_sm):
    """cp_correct3f work: (p, h, tok0 absolute, x16 slot) per 64-token tile of every piece (p = 0: the zero image slot N * H)"""
    rows = []
    for p in range(N):
        for h in range(H):
            for t0 in range(p * L, (p + 1) * L, 64):
                rows.append((p, h, t0, p * H + h if p > 0 else N * H))
    n = len(rows)
    G = max(1, min(n_sm, n))
    return rows, [(i * n // G, (i + 1) * n // G) for i in range(G)]


class Correct3F:
    """cp_correct3f (csrc/cp_kernels38.cu): the CP v2 correction on the folded layout, reading main / transfer tiles of out_f"""
    _mods = {}

    def __init__(s, k2v):
        s.k2v = k2v
        tag = "n2s1x0" if k2v.arch == "sm_100a" else "n1s1x0"
        key = (tag, k2v.arch)
        if key not in Correct3F._mods:
            cu = k2v.cu
            mod, f = ctypes.c_void_p(), ctypes.c_void_p()
            assert cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"cp38_{tag}_{k2v.arch}.cubin").read_bytes())) == 0
            assert cu.cuModuleGetFunction(ctypes.byref(f), mod, b"cp_correct3f") == 0
            smem = 2 * VARIANTS[tag]["CNST"] * (64 * DK * 2) + VARIANTS[tag]["XBUF"] * X16E * 2 + 256
            assert cu.cuFuncSetAttribute(f, 8, ctypes.c_int(smem)) == 0
            Correct3F._mods[key] = (mod, f, smem)
        s.mod, s.fn, s.smem = Correct3F._mods[key]

    def __call__(s, out_f, out_user, x16, units, ranges, H, L, N, stream):
        k = s.k2v
        k._raw(s.fn, ranges.shape[0], 160, s.smem, [k.bf16_map(out_f, 64), k.bf16_map(out_f, 64), k.bf16_map(out_user, 16), x16, units,
                                                    ranges, H, L, N], stream)


class CPH0Call:
    """CP-H v0 (FOLD) on one (T, H) call: one persistent hybrid call over the (2N - 1) H folded head blocks -> CP v2 compose (cp_compose2)
    -> folded correction (cp_correct3f) into the user output.  The folded inputs are laid out once at construction (the measured arm did
    the same: v0's re-layout is outside the call) and the servers compute the transfer pieces' records again (2x prep).
    out [1, T, H, 128] bf16; st [1, H, 128, 128] fp32"""

    def __init__(self, torch, F, a, inp, st0, T, h0=True, n_sm=148):
        self.torch, self.F, self.a = torch, F, a
        q = inp[0]
        H, dev = q.shape[2], q.device
        N = a["N"]
        s0 = st0 if (st0 is not None and h0) else torch.zeros(1, H, D, D, dtype=torch.float32, device=dev)
        self.lay = lay = fold_inputs(torch, inp, s0, N)
        self.k2v = CPKernels2(a["tag"] if a["tag"] != "n2s1x0" else None)
        self.L = Layout(N, H)
        self.ws_c = torch.zeros(self.L.total, dtype=torch.float32, device=dev)
        slot = self.L.slot
        self.pool_c = self.ws_c[:(2 * N - 1) * slot].view(2 * N - 1, H, D, D)
        self.fin_ws = self.ws_c[self.L.fin:self.L.fin + slot].view(H, D, D)
        progs, self.prog_info = best_program(N, H, n_sm, fin=True, mode="auto", h16=True)
        t, self.max_ops = _pack(progs)
        self.prog = t.to(dev)
        self.x16 = torch.zeros((N * H + 1) * X16E, dtype=torch.float16, device=dev)
        rows, rng = fold_units(N, lay["L"], H, n_sm)
        self.units = torch.tensor(rows, dtype=torch.int32, device=dev).contiguous()
        self.ranges = torch.tensor(rng, dtype=torch.int32, device=dev).contiguous()
        self.c3f = Correct3F(self.k2v)
        self.st_w = lay["st_init"].clone()
        self.out_f = torch.zeros(1, lay["L"], lay["Hp"], DK, dtype=torch.bfloat16, device=dev)
        self.out = torch.zeros(1, T, H, DK, dtype=torch.bfloat16, device=dev)
        self.fin = torch.zeros(H, D, D, dtype=torch.float32, device=dev)
        self.st = self.fin.view(1, H, D, D)
        from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace
        self.ws = RecurrentKDAPrefillWorkspace(dev)

    def main(self):
        import flashinfer
        from .route import swapped
        lay, N, H = self.lay, self.a["N"], self.lay["H"]
        self.st_w.copy_(lay["st_init"])
        with AR.knobs(self.F, self.a), swapped(self.F):
            flashinfer.recurrent_kda(lay["q"], lay["k"], lay["v"], lay["g"], lay["b"], A_log=lay["A"], dt_bias=lay["dt"],
                                     use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, lower_bound=LB, initial_state=self.st_w,
                                     output_final_state=False, beta_is_logit=True, cu_seqlens=lay["cu"], output=self.out_f,
                                     backend="cute-dsl-persistent", prefill_workspace=self.ws)
        self.pool_c.copy_(self.st_w[0, :(2 * N - 1) * H].view(2 * N - 1, H, D, D))

    def correct(self):
        s = self.torch.cuda.current_stream().cuda_stream
        self.k2v.compose(self.ws_c, self.prog, self.max_ops, s, h16=self.x16)
        self.fin.copy_(self.fin_ws)
        self.c3f(self.out_f, self.out, self.x16, self.units, self.ranges, self.lay["H"], self.lay["L"], self.a["N"], s)

    def __call__(self):
        self.main()
        self.correct()
