"""Correction / compose back ends of the CP worlds (raw CUDA kernels, CUDA driver API via ctypes).

  R5Corr  r5a multi-piece back end: kernels r5a_fused2_s* / r5a_fused3[x]_s* (csrc/r5a_corr.cu).  SF CP (N pieces of one sequence)
          and PH (pieces as heads, equal or unequal pieces).
  Corr2   N = 2 back end: kernel cp2_correct (csrc/cp2_corr.cu).
Cubins: kda_b200/cubin/<name>_<arch>.cubin (tools/build_cubins.py)."""
import ctypes

from ._drv import CUBIN, arch_of
D, TR = 128, 64
SLAB_W = 1.2            # a compose slab (16 rows of X_end: X_tr 64 KB staged as fp16 hi / lo + 96 HMMA per warp): ~3 us alone on sm_120 (ub), ~1.2 tiles of B200 time
SMEM2 = 2 * 128 * 128 * 2 + 16 * 128 * 4        # r5a_compose2: bh / bl fp16 + the slab's X rows fp32
COMP_W = 1.34                                    # a compose step in cp2 tile-units (B200: 4.1 us / 3.07 us per tile-unit)


def partition(n_tiles, n_slab, P, w=SLAB_W):
    """CTA c: tiles [part[c], part[c + 1]) + slabs c, c + P, ... ; equal weighted load (tiles + w slabs) per CTA"""
    ns = [len(range(c, n_slab, P)) for c in range(P)]
    W = n_tiles + w * n_slab
    L = W / P
    part, acc = [0], 0.0
    for c in range(P):
        acc += max(0.0, L - w * ns[c])
        part.append(min(n_tiles, int(round(acc))))
    part[-1] = n_tiles
    for c in range(1, P + 1):
        part[c] = max(part[c], part[c - 1])
    return part


class Corr2:
    _mods = {}

    def __init__(s, dev, n_sm=None):
        import torch
        s.arch = arch_of(dev)
        s.cu = ctypes.CDLL("libcuda.so.1")
        torch.zeros(1, device=dev)
        s.dev = dev
        if s.arch not in Corr2._mods:
            mod = ctypes.c_void_p()
            rc = s.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"cp2_corr_{s.arch}.cubin").read_bytes()))
            assert rc == 0, f"cuModuleLoadData {rc} ({s.arch})"
            fns = {}
            for nm in ("cp2_correct", "cp2_stream", "cp2_empty"):
                f = ctypes.c_void_p()
                assert s.cu.cuModuleGetFunction(ctypes.byref(f), mod, nm.encode()) == 0, nm
                fns[nm] = f
            o = torch.zeros(1, dtype=torch.int32, device=dev)
            s._raw(fns["cp2_empty"], 1, 32, 0, [o], torch.cuda.current_stream(dev).cuda_stream)
            torch.cuda.synchronize(dev)
            smem = int(o.item())
            assert s.cu.cuFuncSetAttribute(fns["cp2_correct"], 8, ctypes.c_int(smem)) == 0, smem
            Corr2._mods[s.arch] = (mod, fns, smem)
        s.mod, s.fns, s.smem = Corr2._mods[s.arch]
        if n_sm is None:
            v = ctypes.c_int()
            dv = ctypes.c_int()
            s.cu.cuCtxGetDevice(ctypes.byref(dv))
            s.cu.cuDeviceGetAttribute(ctypes.byref(v), 16, dv)          # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT (the REAL count)
            n_sm = int(v.value)
        s.n_sm = n_sm
        s.parts = {}
        s.dummy = torch.zeros(1, dtype=torch.int32, device=dev)

    def _raw(s, fn, grid, block, smem, args, stream):
        import torch
        vals = []
        for a in args:
            vals.append(ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(int(a)))
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        r = s.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, ctypes.c_void_p(stream), ptrs, None)
        assert r == 0, f"cuLaunchKernel {r}"

    def plan(s, H, nrows, do_state):
        import torch
        key = (H, nrows, bool(do_state))
        if key not in s.parts:
            ntpr = (nrows + TR - 1) // TR
            n_tiles, n_slab = H * ntpr, (8 * H if do_state else 0)
            P = max(1, min(2 * s.n_sm, max(n_tiles, n_slab)))
            part = partition(n_tiles, n_slab, P)
            s.parts[key] = (P, ntpr, n_slab, torch.tensor(part, dtype=torch.int32, device=s.dev))
        return s.parts[key]

    def launch(s, out, fin3, st_out, H, r0, p0, nrows, do_state, stream):
        P, ntpr, n_slab, part = s.plan(H, nrows, do_state)
        s._raw(s.fns["cp2_correct"], P, 128, s.smem, [out, fin3, st_out, part, H, r0, p0, nrows, max(ntpr, 1), n_slab], stream)


def pieces_of(cu, T):
    """cu = [0, c1, .., c_{N-1}, T, T + L1, ..] (2N entries) -> N and per piece p >= 1 (r0, p0, nrows)"""
    N = len(cu) // 2
    assert len(cu) == 2 * N and cu[N] == T, cu
    out = []
    for p in range(1, N):
        out.append((cu[p], cu[N - 1 + p], cu[p + 1] - cu[p]))
        assert cu[N + p] - cu[N - 1 + p] == cu[p + 1] - cu[p], ("twin lengths", cu, p)
    return N, out


class R5Corr:
    _mods = {}

    def __init__(s, dev, n_sm=None, compose=1, fused=False, il=False, fstep=1, split=None, order="il", xh=False, p3=False):
        s.xh, s.p3 = bool(xh), bool(p3)  # FX1: the fp16 X image kernels; the cu plan (fused / fused2 API) served by fused3 plan3
        s.order = order                  # TS1: fstep 1 / 2 tile order of fused3: "il" (U1) or "ls" (release-time list schedule)
        s.split = split                  # R5c: fstep 3 SPLIT (2 compose CTAs per slab); None = when it fits the co-resident grid
        import torch
        s.compose = compose              # 1: r5a_compose (R5a); 2: r5a_compose2 (R5a-fix B: register prefetch, 8 warps, X in smem)
        s.fused = fused                  # R5a-fix A: r5a_fused (compose chain inside the correction grid, X_p flags); falls back if needed
        s.il, s.fstep = bool(il), int(fstep)     # U1 knobs (fused path only): IL tile order, FSTEP compose step code
        s.arch = arch_of(dev)
        s.cu = ctypes.CDLL("libcuda.so.1")
        torch.zeros(1, device=dev)
        s.dev = dev
        if s.arch not in R5Corr._mods:
            mod = ctypes.c_void_p()
            rc = s.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"r5a_corr_{s.arch}.cubin").read_bytes()))
            assert rc == 0, f"cuModuleLoadData {rc} ({s.arch})"
            fns = {}
            for nm in ("r5a_correct", "r5a_compose", "r5a_compose2", "r5a_fused", "r5a_fused2_s1", "r5a_fused2_s2", "r5a_fused3_s1", "r5a_fused3_s2", "r5a_fused3_s3", "r5a_fused3x_s1", "r5a_fused3x_s2", "r5a_fused3x_s3", "r5a_fused3x_s4", "r5a_empty"):
                f = ctypes.c_void_p()
                assert s.cu.cuModuleGetFunction(ctypes.byref(f), mod, nm.encode()) == 0, nm
                fns[nm] = f
            o = torch.zeros(1, dtype=torch.int32, device=dev)
            s._raw(fns["r5a_empty"], 1, 32, 0, [o], torch.cuda.current_stream(dev).cuda_stream)
            torch.cuda.synchronize(dev)
            smem = int(o.item())
            for nm in ("r5a_correct", "r5a_compose", "r5a_fused", "r5a_fused2_s1", "r5a_fused2_s2", "r5a_fused3_s1", "r5a_fused3_s2", "r5a_fused3_s3", "r5a_fused3x_s1", "r5a_fused3x_s2", "r5a_fused3x_s3", "r5a_fused3x_s4"):
                assert s.cu.cuFuncSetAttribute(fns[nm], 8, ctypes.c_int(smem)) == 0, (nm, smem)
            assert s.cu.cuFuncSetAttribute(fns["r5a_compose2"], 8, ctypes.c_int(SMEM2)) == 0, ("r5a_compose2", SMEM2)
            R5Corr._mods[s.arch] = (mod, fns, smem)
        s.mod, s.fns, s.smem = R5Corr._mods[s.arch]
        if n_sm is None:
            v, dv = ctypes.c_int(), ctypes.c_int()
            s.cu.cuCtxGetDevice(ctypes.byref(dv))
            s.cu.cuDeviceGetAttribute(ctypes.byref(v), 16, dv)
            n_sm = int(v.value)
        s.n_sm = n_sm
        s.plans = {}
        nb = ctypes.c_int()
        s.fkern = "r5a_fused" if (not s.il and s.fstep == 1) else f"r5a_fused2_s{min(s.fstep, 2)}"     # R5c: fstep 3 exists in fused3 only
        rc = s.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), s.fns[s.fkern], 128, ctypes.c_size_t(s.smem))
        s.resident = int(nb.value) * n_sm if rc == 0 else 0      # co-resident CTAs of the fused kernel (0: query failed -> two-kernel path)
        nb3 = ctypes.c_int()
        assert s.fstep != 4 or s.xh, "tf1 FSTEP 4 (TF32): the X-image kernel only (r5a_fused3x_s4)"
        s.k3 = f"r5a_fused3{'x' if s.xh else ''}_s{s.fstep}"
        rc3 = s.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb3), s.fns[s.k3], 128, ctypes.c_size_t(s.smem))
        s.resident3 = int(nb3.value) * n_sm if rc3 == 0 else 0

    def _raw(s, fn, grid, block, smem, args, stream):
        import torch
        vals = []
        for a in args:
            vals.append(ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else
                        (ctypes.c_longlong(int(a[1])) if isinstance(a, tuple) else ctypes.c_int(int(a))))
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        r = s.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, ctypes.c_void_p(stream), ptrs, None)
        assert r == 0, f"cuLaunchKernel {r}"

    def _plan_base(s, H, cu, T):
        import torch
        key = (H, tuple(cu), T)
        if key not in s.plans:
            N, pcs = pieces_of(list(cu), T)
            info, tb = [], 0
            for r0, p0, nrows in pcs:
                ntpr = (nrows + TR - 1) // TR
                info += [tb, r0, p0, nrows, ntpr]
                tb += H * ntpr
            P = max(1, min(2 * s.n_sm, tb))
            part = [min(tb, round(c * tb / P)) for c in range(P + 1)]
            pl = dict(N=N, tiles=tb, P=P, part=torch.tensor(part, dtype=torch.int32, device=s.dev),
                      pinfo=torch.tensor(info, dtype=torch.int32, device=s.dev),
                      cgrid=max(1, min(8 * H, 2 * s.n_sm)), cgrid2=max(1, min(8 * H, s.n_sm)))
            # R5a-fix A: the fused grid -- P_f <= the co-resident capacity (occupancy query); CTAs < n_comp compose first, their tile share
            # weighted by the chain (cp2's partition: a slab step ~ COMP_W tile-units, N 2 = cp2's SLAB_W 1.2 -> cp2's partition exactly)
            n_slab = 8 * H
            Pf = min(2 * s.n_sm, max(tb, n_slab), s.resident)
            if s.fused and Pf >= min(n_slab, 2 * s.n_sm) and Pf > 0:
                w = SLAB_W if N == 2 else COMP_W * (N - 1)
                n_comp = min(n_slab, Pf)
                partf = partition(tb, n_slab, Pf, w) if n_comp == n_slab else [min(tb, round(c * tb / Pf)) for c in range(Pf + 1)]
                ordl, parti = il_order(partf, info, N) if s.il else (list(range(tb)), partf)
                if s.order == "ls":                                  # TS1: the seq list schedule on the cu (fused / fused2) plan
                    info8 = []
                    for x in range(N - 1):
                        info8 += info[5 * x: 5 * x + 5] + [0, 0, 0]
                    ordl, parti = seq_schedule(list(range(1, N)), info8, H, N, Pf, n_comp)
                pl.update(ord=torch.tensor(ordl, dtype=torch.int32, device=s.dev), parti=torch.tensor(parti, dtype=torch.int32, device=s.dev),
                          ord_host=ordl, parti_host=parti, partf_host=partf)
                pl.update(fused=True, Pf=Pf, n_comp=n_comp, partf=torch.tensor(partf, dtype=torch.int32, device=s.dev),
                          cnt=torch.zeros(N * H + 1, dtype=torch.int32, device=s.dev))
            else:
                pl.update(fused=False)
            s.plans[key] = pl
        return s.plans[key]

    def _launch_base(s, out, fin, sbuf, st_out, H, cu, T, stream, do_state=True, do_corr=True):
        pl = s._plan_base(H, cu, T)
        if pl["fused"] and do_state and do_corr:
            if s.fkern == "r5a_fused":
                s._raw(s.fns["r5a_fused"], pl["Pf"], 128, s.smem, [out, fin, sbuf, st_out, pl["partf"], pl["pinfo"], pl["cnt"], H, pl["N"],
                                                                    pl["n_comp"]], stream)
            else:
                s._raw(s.fns[s.fkern], pl["Pf"], 128, s.smem, [out, fin, sbuf, st_out, pl["parti"], pl["ord"], pl["pinfo"], pl["cnt"], H, pl["N"],
                                                                pl["n_comp"]], stream)
            return
        if do_state:
            if s.compose == 2:
                s._raw(s.fns["r5a_compose2"], pl["cgrid2"], 256, SMEM2, [fin, sbuf, st_out, H, pl["N"]], stream)
            else:
                s._raw(s.fns["r5a_compose"], pl["cgrid"], 128, s.smem, [fin, sbuf, st_out, H, pl["N"]], stream)
        if do_corr:
            s._raw(s.fns["r5a_correct"], pl["P"], 128, s.smem, [out, fin, sbuf, pl["part"], pl["pinfo"], H, pl["N"]], stream)


    def launch(s, out, fin, sbuf, st_out, H, cu, T, stream, do_state=True, do_corr=True):
        if s.p3:
            assert do_state and do_corr, "FX1 p3: full calls only"
            return s.launch3(out, out, fin, sbuf, st_out, H, T, len(cu) // 2, stream, cu=cu)
        return s._launch_base(out, fin, sbuf, st_out, H, cu, T, stream, do_state, do_corr)

    def plan3(s, H, T, N, ph=None, cu=None):
        """U3c: the fused3 plan.  ph None: SF (the r5a_fused2 layout; cu = cu_of-style equal cuts given as T, N) ;
        ph = (L, HN): the PH kernel layout (osrc [L][2HN][128], final states [2HN][128][128], j = h N + p | HN + h N + p)"""
        import torch
        key = ("ph" if ph else "sf", H, T, N, tuple(cu) if cu is not None else None) + ((tuple(ph[2]),) if ph and len(ph) == 3 else ())
        if key in s.plans:
            return s.plans[key]
        DD = D * D
        L = T // N
        if cu is not None:                                          # FX1 p3: SF on the route's cu cuts (unequal pieces; cu = 2N entries)
            assert ph is None and len(cu) == 2 * N
            PF, RS, DS, HS, FHS = 1, H * D, H * D, D, DD
            fb = [x * H * DD for x in range(2 * N - 1)]
            _, pcs = pieces_of(list(cu), T)
            pieces = [(p, r0, p0, nr, r0, 0, 0) for p, (r0, p0, nr) in enumerate(pcs, start=1)]
        elif ph is None:
            PF, RS, DS, HS, FHS = 1, H * D, H * D, D, DD
            fb = [x * H * DD for x in range(2 * N - 1)]
            pieces = [(p, p * L, T + (p - 1) * L, L, p * L, 0, 0) for p in range(1, N)]      # (p, r0 dst, p0 phi row, nrows, o0, ob, phb)
        elif len(ph) == 3:                                          # pu0 PHU: unequal PH pieces (bases B_0 .. B_N)
            Lp, HN, bases = ph
            assert HN == H * N and len(bases) == N + 1 and bases[0] == 0 and bases[-1] == T and max(bases[p + 1] - bases[p] for p in range(N)) <= Lp
            PF, RS, DS, HS, FHS = 0, 2 * HN * D, H * D, N * D, N * DD
            fb = [0] + [p * DD for p in range(1, N)] + [(HN + p) * DD for p in range(1, N)]
            pieces = [(p, bases[p], 0, bases[p + 1] - bases[p], 0, p * D, (HN + p) * D) for p in range(N)]
        else:
            Lp, HN = ph
            assert Lp == L and HN == H * N
            PF, RS, DS, HS, FHS = 0, 2 * HN * D, H * D, N * D, N * DD
            fb = [0] + [p * DD for p in range(1, N)] + [(HN + p) * DD for p in range(1, N)]
            pieces = [(p, p * L, 0, L, 0, p * D, (HN + p) * D) for p in range(N)]
        info, tb = [], 0
        for (p, r0, p0, nrows, o0, ob, phb) in pieces:
            ntpr = (nrows + TR - 1) // TR
            info += [tb, r0, p0, nrows, ntpr, o0, ob, phb]
            tb += H * ntpr
        n_slab = 8 * H
        if s.fstep == 3:                                            # R5c scan: compose CTAs per (element, head, slab): 1, or 2 when SPLIT
            spl = s.split if s.split is not None else (N >= 3 and 8 * H * (2 * N - 3) <= min(2 * s.n_sm, s.resident3))
            n_slab = 8 * H * (2 * N - 3) if (spl and N >= 3) else 8 * H * (N - 1)
        Pf = min(2 * s.n_sm, max(tb, n_slab), s.resident3)
        if s.fstep == 3:
            assert n_slab <= Pf, f"fused3 scan: {n_slab} compose CTAs > the co-resident grid {Pf}"
        assert Pf >= min(n_slab, 2 * s.n_sm), "fused3: not enough co-resident CTAs"
        w = SLAB_W if N == 2 else COMP_W * (N - 1)
        n_comp = min(n_slab, Pf)
        partf = partition(tb, n_slab, Pf, w) if n_comp == n_slab else [min(tb, round(c * tb / Pf)) for c in range(Pf + 1)]
        NL = flev(N - 1)
        info5 = []
        for i in range(len(pieces)):
            info5 += info[8 * i: 8 * i + 5]
        ordl, parti = il_order(partf, info5, len(pieces) + 1) if s.il else (list(range(tb)), partf)
        if s.fstep == 3:                                            # R5c-v2: release-time list schedule (DESIGN 20.33)
            ordl, parti = scan_schedule([pc[0] for pc in pieces], info, H, Pf, scan_free(H, N, n_comp))
        elif s.order == "ls":                                       # TS1: the seq list schedule (DESIGN 20.36)
            ordl, parti = seq_schedule([pc[0] for pc in pieces], info, H, N, Pf, n_comp)
        pl = dict(N=N, PF=PF, RS=RS, DS=DS, HS=HS, FHS=FHS, tiles=tb, Pf=Pf, n_comp=n_comp,
                  fb=torch.tensor(fb, dtype=torch.int64, device=s.dev), pinfo=torch.tensor(info, dtype=torch.int32, device=s.dev),
                  ord=torch.tensor(ordl, dtype=torch.int32, device=s.dev), parti=torch.tensor(parti, dtype=torch.int32, device=s.dev),
                  cnt=torch.zeros(N * H + 1 + (NL * N * H if s.fstep == 3 else 0), dtype=torch.int32, device=s.dev), NL=NL)
        if s.fstep == 3:
            pl["scr"] = torch.zeros(max(1, NL - 1) * N * 2 * H * DD, device=s.dev)      # scr[l][i][A | c][h][128][128], l = 1 .. NL - 1
        if s.xh:
            pl["xh"] = torch.zeros(max(1, N - 2) * H * D * (D + 8), dtype=torch.float16, device=s.dev)   # FX1: X_2 .. X_{N-1} fp16 images
        s.plans[key] = pl
        return pl

    def launch3(s, osrc, odst, fin, sbuf, st_out, H, T, N, stream, ph=None, cu=None):
        pl = s.plan3(H, T, N, ph, cu)
        args = [osrc, odst, fin, pl["fb"], ("ll", pl["FHS"]), ("ll", pl["RS"]), ("ll", pl["DS"]), ("ll", pl["HS"]), pl["PF"], sbuf, st_out,
                pl["parti"], pl["ord"], pl["pinfo"], pl["cnt"], H, N, pl["n_comp"]] + ([pl["scr"]] if s.fstep == 3 else []) + ([pl["xh"]] if s.xh else [])
        s._raw(s.fns[s.k3], pl["Pf"], 128, s.smem, args, stream)


SCAN_W = 1.3                                     # R5c: a scan level in tile-units (~4.0 us / 3.07 us)


def flev(j):
    """f(j) = ceil(log2(j + 1)): scan element j is final after level f(j); NL = f(N - 1) levels"""
    f = 0
    while (1 << f) <= j:
        f += 1
    return f


SCAN_TL, SCAN_SIG = 4.0, 0.9                     # R5c-v2 schedule constants in tile times: a scan level (4090 trace: 7.2 / 1.7 us), an X staging


def scan_free(H, N, n_comp, TL=SCAN_TL):
    """when each compose CTA is free (tile times): c-CTA of element i after level f(i); SPLIT A-CTA of element i after level f(i) - 1"""
    nC = 8 * H * (N - 1)
    out = [TL * flev(1 + c // (8 * H)) for c in range(min(n_comp, nC))]
    out += [TL * (flev(2 + a // (8 * H)) - 1) for a in range(n_comp - nC)]
    return out


def scan_schedule(pieces_p, info, H, Pf, free0, SIG=SCAN_SIG):
    """R5c-v2 tile order for compose mode scan: greedy list schedule.  Piece p's tiles are released when X_p exists (p <= 1: at 0;
    p >= 2: after level f(p - 1)); compose CTA c is free at free0[c] (scan_free); every other CTA at 0.  Tiles in
    release order (piece, head, row tile) go to the CTA that finishes them first (+ SIG when the CTA's (piece, head) changes: X staging;
    ties: fewest tiles).
    Each CTA's list is piece-ascending (the release order), so the corrections' waits stay monotone.  -> (ord, part over ord)"""
    free = list(free0) + [0.0] * (Pf - len(free0))
    last = [None] * Pf
    lists = [[] for _ in range(Pf)]
    for x, p in enumerate(pieces_p):
        base, ntpr = info[8 * x], info[8 * x + 4]
        rel = 0.0 if p <= 1 else SCAN_TL * flev(p - 1)
        for h in range(H):
            for rt in range(ntpr):
                best = None
                for c in range(Pf):                     # earliest finish; ties -> the CTA with the fewest tiles (spread), then the lowest index
                    f = max(free[c], rel) + (SIG if last[c] != (p, h) else 0.0) + 1.0
                    k = (round(f, 6), len(lists[c]), c)
                    if best is None or k < best:
                        best = k
                f, _, c = best
                free[c], last[c] = f, (p, h)
                lists[c].append(base + h * ntpr + rt)
    ordl, parti = [], [0]
    for c in range(Pf):
        ordl += lists[c]
        parti.append(len(ordl))
    assert sorted(ordl) == list(range(len(ordl))), "scan schedule is not a permutation"
    return ordl, parti


SEQ_STEP, SEQ_SIG = 0.375, 0.4                   # TS1: the seq chain step (3.0 us) and an X staging (~3.2 us) in tile times (~8 us, B200 PH fit)


def seq_schedule(pieces_p, info, H, N, Pf, n_comp, STEP=SEQ_STEP, SIG=SEQ_SIG):
    """TS1 tile order for compose mode seq: a release-aware CONTIGUOUS partition (water-filling to a makespan M, bisected).  Groups =
    (piece, head) in piece order; group p is released when X_p exists (p <= 1: at 0; p >= 2: after p - 1 chain steps); compose CTAs (the
    slab chains, c < n_comp) are free after N - 1 steps and are filled last.  Each CTA takes consecutive tiles: it waits for the group's
    release, pays SIG per group it enters (piece 0: no staging), 1 per tile, until its finish would pass M.  Few (piece, head) keys per CTA,
    every CTA's list piece-ascending.  -> (ord, part over ord)"""
    groups = []
    for x, p in enumerate(pieces_p):
        base, ntpr = info[8 * x], info[8 * x + 4]
        for h in range(H):
            groups.append((0.0 if p <= 1 else STEP * (p - 1), 0.0 if p == 0 else SIG, base + h * ntpr, ntpr))
    nc = min(n_comp, Pf)
    order = list(range(nc, Pf)) + list(range(nc))                  # tile CTAs first, the chain CTAs (free late) last
    free = {c: (STEP * (N - 1) if c < nc else 0.0) for c in range(Pf)}

    def fill(M):
        lists = {c: [] for c in range(Pf)}
        g, used = 0, 0
        for c in order:
            t = free[c]
            while g < len(groups):
                rel, sig, base, n = groups[g]
                t0 = max(t, rel) + sig
                k = min(n - used, int((M - t0) // 1.0 + 1e-9))
                if k <= 0:
                    break
                lists[c] += list(range(base + used, base + used + k))
                t = t0 + k
                used += k
                if used == n:
                    g, used = g + 1, 0
            if g == len(groups):
                return lists
        return None
    lo, hi = 0.0, sum(gr[3] + gr[1] for gr in groups) + STEP * N + 2.0
    while hi - lo > 1e-3:
        M = (lo + hi) / 2
        if fill(M) is None:
            lo = M
        else:
            hi = M
    lists = fill(hi)
    ordl, parti = [], [0]
    for c in range(Pf):
        ordl += lists[c]
        parti.append(len(ordl))
    assert sorted(ordl) == list(range(len(ordl))), "seq schedule is not a permutation"
    return ordl, parti


def il_order(partf, info, N):
    """U1 IL: the tile order table.  CTA c keeps partf's tile COUNT q_c (the compose weighting), but takes it from every piece in turn,
    piece 1 first: per piece, Hamilton apportionment of the piece's tiles to the cumulative targets q_c * B_{p+1} / tiles (exact on the
    last piece), each CTA's slice a contiguous block of the piece (head-major: few X stagings).  -> (ord, part over ord)"""
    import math
    tb = partf[-1]
    P = len(partf) - 1
    q = [partf[c + 1] - partf[c] for c in range(P)]
    bases = [info[5 * i] for i in range(N - 1)] + [tb]
    got = [0] * P
    share = [[0] * (N - 1) for _ in range(P)]
    for i in range(N - 1):
        n = bases[i + 1] - bases[i]
        if i == N - 2:
            x = [q[c] - got[c] for c in range(P)]
        else:
            ideal = [max(0.0, q[c] * bases[i + 1] / tb - got[c]) for c in range(P)]
            x = [min(math.floor(v), q[c] - got[c]) for c, v in enumerate(ideal)]
            rest = n - sum(x)
            order = sorted(range(P), key=lambda c: -(ideal[c] - math.floor(ideal[c])))
            j = 0
            while rest > 0:
                c = order[j % P]
                if got[c] + x[c] < q[c]:
                    x[c] += 1
                    rest -= 1
                j += 1
        assert sum(x) == n and min(x) >= 0, (i, sum(x), n)
        for c in range(P):
            share[c][i] = x[c]
            got[c] += x[c]
    starts = list(bases[:-1])
    blocks = [[None] * (N - 1) for _ in range(P)]
    for i in range(N - 1):
        for c in range(P):
            blocks[c][i] = (starts[i], starts[i] + share[c][i])
            starts[i] += share[c][i]
    ordl, parti = [], [0]
    for c in range(P):
        for i in range(N - 1):
            ordl += list(range(*blocks[c][i]))
        parti.append(len(ordl))
    assert sorted(ordl) == list(range(tb)), "IL order is not a permutation"
    assert all(parti[c + 1] - parti[c] == q[c] for c in range(P)), "IL changed a CTA's tile count"
    return ordl, parti


def cu_of(T, N, a=None):
    """the r5a cut rule (DESIGN 20.1.1): main 0 = a chunks (default 5 round(nc / N / 5)), pieces >= 1 as equal as 5-chunk windows allow"""
    nc = T // 32
    a = 5 * round(nc / N / 5) if a is None else a
    rest = nc - a
    w, ex = divmod(rest, 5)
    b, r = divmod(w, N - 1)
    L = [5 * (b + 1)] * r + [5 * b] * (N - 1 - r)
    L[-1] += ex
    cuts = [0, a]
    for x in L[:-1]:
        cuts.append(cuts[-1] + x)
    cu = [c * 32 for c in cuts] + [T]
    for x in L:
        cu.append(cu[-1] + x * 32)
    return cu
