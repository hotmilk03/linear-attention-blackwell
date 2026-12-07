"""Correction / compose back ends of the CP worlds (raw CUDA kernels, CUDA driver API via ctypes).

  R5Corr  r5a multi-piece back end: kernels r5a_fused2_s* / r5a_fused3[x]_s* (csrc/r5a_corr.cu).  SF CP (N pieces of one sequence)
          and PH (pieces as heads, equal or unequal pieces).
  Corr2   N = 2 back end: kernel cp2_correct (csrc/cp2_corr.cu).
  CpxCorr the TMA correction over a segment table (csrc/cpx_corr.cu, ksc/plan/e2e/CORR_KERNEL.md): any row layout (PH pieces as heads,
          SF N = 2 rows); used by ph_cp2 back = cp2x* (default off) and the B200 probe e2e/corrk_probe.py.
  Cp2xCorr the full cp2x back end of the N = 2 SF world (csrc/cp2x_corr.cu, CORR_KERNEL.md section 6): cpx rows with the X_1 image made
          in the kernel + cp2_correct's X_end slabs, one launch; cp arm field back = 'cp2x' | 'cp2x2' (default off: Corr2).
Plan caches shared between call objects are LRUs (PlanLRU: KDA_CORR_PLANS entries, default 16, <= 0 unbounded).  Eviction drops only the
cache's reference: a call object keeps the plan it launches with (PHCall.pl3, PHBackCP2.pl, CPCall.cx), so a plan that a live call or a
CUDA graph it captured still uses is freed only with that call.
Cubins: kda_b200/cubin/<name>_<arch>.cubin (tools/build_cubins.py)."""
import collections
import ctypes
import os

from ._drv import CUBIN, arch_of
D, TR = 128, 64


def plans_cap():
    """KDA_CORR_PLANS: entries per shared plan cache (default 16; <= 0: unbounded)"""
    return int(os.environ.get("KDA_CORR_PLANS", "16"))


class PlanLRU(collections.OrderedDict):
    """a dict of plans with LRU eviction past plans_cap() entries (read at every insert).  Lookups refresh the entry; eviction only
    drops the cache's reference (callers that launch with a plan hold their own)"""

    def __getitem__(s, k):
        v = super().__getitem__(k)
        s.move_to_end(k)
        return v

    def __setitem__(s, k, v):
        super().__setitem__(k, v)
        s.move_to_end(k)
        cap = plans_cap()
        while cap > 0 and len(s) > cap:
            s.popitem(last=False)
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
        s.plans = PlanLRU()             # (H, cu, T) / plan3 keys -> plan (device tensors): shared by the calls of this instance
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

    def launch3(s, osrc, odst, fin, sbuf, st_out, H, T, N, stream, ph=None, cu=None, pl=None):
        """pl: the plan the caller holds (PHCall.pl3: graph-safe under LRU eviction); None = plan3's lookup"""
        pl = pl if pl is not None else s.plan3(H, T, N, ph, cu)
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


# ---------------------------------------------------------------------------------------------------------------- cpx (CORR_KERNEL.md)
CPX_SHAPES = {"s1x1": (1, 1), "s2x1": (2, 1), "s4x2": (4, 2)}     # (CNST stages, XBUF X buffers); s4x2 needs > 99 KB smem (sm_100a)
CPX_NSEG, CPX_NT, CPX_CT = 20, 288, 64                           # segment table size, threads (1 producer + 8 consumer warps), tile rows
CPX_SEG = ("t0", "ntpr", "nrows", "xo", "ac", "as", "ar", "xs", "cc", "cs", "cr", "_0", "sc", "ss", "sr", "_1")


def ph_segments(H, N, bases):
    """cpx segments of a PH call (pieces as heads; osrc [L][2HN][128], j = h N + p | HN + h N + p, row l = token B_p + l): piece p = one
    segment, tiles head-major (= R5Corr.plan3's PH tile order); piece 0 = copy tiles (X = 0), piece p >= 1 reads X_p's image at slot
    p H + h (cp_compose2's X16(p, h)).  -> (segments, tiles)"""
    HN, segs, t0 = H * N, [], 0
    for p in range(N):
        n = bases[p + 1] - bases[p]
        assert n > 0 and n % 16 == 0, (p, n)
        ntpr = -(-n // CPX_CT)
        segs.append(dict(t0=t0, ntpr=ntpr, nrows=n, xo=(p * H if p else -1), xs=1, ac=HN + p, ar=0, cc=p, cr=0, sc=0, ss=1, sr=bases[p],
                         **{"as": N, "cs": N}))
        t0 += H * ntpr
    return segs, t0


def sf2_segments(H, r0, p0, n1):
    """cpx segment of the N = 2 SF correction (cp2SJ: out_ext [rows][H][128]; Phi rows p0 + l, o rows r0 + l, in place), X_1 of head h at
    image slot h.  -> (segments, tiles)"""
    assert n1 % 16 == 0, n1
    ntpr = -(-n1 // CPX_CT)
    return [dict(t0=0, ntpr=ntpr, nrows=n1, xo=0, xs=1, ac=0, ar=p0, cc=0, cr=r0, sc=0, ss=1, sr=r0, **{"as": 1, "cs": 1})], H * ntpr


def bf16_map(cu, t, rows, cols, box_rows):
    """2D tensor map of a contiguous bf16 tensor seen as [rows][cols]: box 64 cols x box_rows rows, SWIZZLE_128B, OOB zero"""
    assert t.is_contiguous() and t.numel() >= rows * cols and cols % 64 == 0
    tm = (ctypes.c_uint64 * 16)()
    dims = (ctypes.c_uint64 * 2)(cols, rows)
    strides = (ctypes.c_uint64 * 1)(cols * 2)
    box = (ctypes.c_uint32 * 2)(64, box_rows)
    es = (ctypes.c_uint32 * 2)(1, 1)
    f = cu.cuTensorMapEncodeTiled
    f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    rc = f(ctypes.byref(tm), 9, 2, ctypes.c_void_p(t.data_ptr()), dims, strides, box, es, 0, 3, 2, 0)
    assert rc == 0, f"cuTensorMapEncodeTiled(bf16) rc={rc}"
    return tm


class CpxCorr:
    """the cpx correction kernels of one device (shape s1x1 / s2x1 / s4x2): segment tables, bf16 tensor maps, the occupancy-capped grid.
    plan(segs, nt) -> (tab, grid); launch(tm_a, tm_c, tm_s, x16, tab, grid, stream)"""
    _mods = {}

    def __init__(s, dev, shape="s1x1"):
        import torch
        assert shape in CPX_SHAPES, shape
        s.arch = arch_of(dev)
        s.cu = ctypes.CDLL("libcuda.so.1")
        torch.zeros(1, device=dev)
        s.dev, s.shape = dev, shape
        if s.arch not in CpxCorr._mods:
            mod = ctypes.c_void_p()
            rc = s.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"cpx_corr_{s.arch}.cubin").read_bytes()))
            assert rc == 0, f"cuModuleLoadData {rc} ({s.arch})"
            fns = {}
            for nm in ["cpx_info"] + [f"cpx_{k}" for k in CPX_SHAPES]:
                f = ctypes.c_void_p()
                assert s.cu.cuModuleGetFunction(ctypes.byref(f), mod, nm.encode()) == 0, nm
                fns[nm] = f
            o = torch.zeros(6, dtype=torch.int32, device=dev)
            s._launch(fns["cpx_info"], 1, 1, 0, [ctypes.c_void_p(o.data_ptr())], torch.cuda.current_stream(dev).cuda_stream)
            torch.cuda.synchronize(dev)
            info = o.tolist()
            assert info[3] == CPX_NSEG and info[4] == 16 + 64 * CPX_NSEG and info[5] == CPX_NT, info
            smem = dict(zip(CPX_SHAPES, info[:3]))
            occ = {}
            for k, sm in smem.items():                           # a shape whose smem the part cannot give is left unusable (occ 0)
                rc = s.cu.cuFuncSetAttribute(fns[f"cpx_{k}"], 8, ctypes.c_int(sm))
                nb = ctypes.c_int(0)
                if rc == 0:
                    rc = s.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), fns[f"cpx_{k}"], CPX_NT, ctypes.c_size_t(sm))
                occ[k] = int(nb.value) if rc == 0 else 0
            v, dv = ctypes.c_int(), ctypes.c_int()
            s.cu.cuCtxGetDevice(ctypes.byref(dv))
            s.cu.cuDeviceGetAttribute(ctypes.byref(v), 16, dv)        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT (the REAL count)
            CpxCorr._mods[s.arch] = (mod, fns, smem, occ, int(v.value))
        s.mod, s.fns, s.smem_all, s.occ_all, s.n_sm = CpxCorr._mods[s.arch]
        s.fn, s.smem, s.occ = s.fns[f"cpx_{shape}"], s.smem_all[shape], s.occ_all[shape]
        assert s.occ > 0, f"cpx_{shape}: {s.smem} B of smem do not fit on {s.arch}"
        s.resident = s.occ * s.n_sm
        s._maps = PlanLRU()             # (ptr, rows, cols, box) -> tensor map (host bytes; launches copy them by value)

    def _launch(s, fn, grid, block, smem, vals, stream):
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(v, ctypes.c_void_p) if isinstance(v, ctypes.Array)
                                                else ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        r = s.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, ctypes.c_void_p(stream), ptrs, None)
        assert r == 0, f"cuLaunchKernel {r}"

    def plan(s, segs, nt, grid=None):
        """(the SegTab bytes, grid): grid = min(tiles, co-resident CTAs) unless given"""
        assert 1 <= len(segs) <= CPX_NSEG and nt > 0, (len(segs), nt)
        w = [len(segs), nt, 0, 0]
        for g in segs:
            w += [0 if k.startswith("_") else int(g[k]) for k in CPX_SEG]
        w += [0] * (4 + 16 * CPX_NSEG - len(w))
        return (ctypes.c_int32 * len(w))(*w), max(1, min(nt, grid or s.resident))

    def bf16_map(s, t, rows, cols, box_rows):
        """2D map of a contiguous bf16 tensor seen as [rows][cols]: box 64 cols x box_rows rows, SWIZZLE_128B, OOB zero (cached)"""
        key = (t.data_ptr(), rows, cols, box_rows)
        if key not in s._maps:
            s._maps[key] = bf16_map(s.cu, t, rows, cols, box_rows)
        return s._maps[key]

    def launch(s, tm_a, tm_c, tm_s, x16, tab, grid, stream):
        s._launch(s.fn, grid, CPX_NT, s.smem, [tm_a, tm_c, tm_s, ctypes.c_void_p(x16.data_ptr()), tab], stream)


# --------------------------------------------------------------------------------------------- cp2x (CORR_KERNEL.md section 6)
CP2X = {"cp2x": "s1x1", "cp2x2": "s2x1"}       # cp arm field back (corr 'cp2', cp2SJ) -> cp2x shape (absent: Corr2 / cp2_correct)
CP2X_W = 1.5                                   # a slab in tile-units of the weighted partition (CORR_KERNEL 6.2).  b200r7 probe (12-06):
                                               # w 1.5 beats 0.75 by 2.4 / 2.1 us at H16 16K / 32K (cp2x_s2x1 24.14 vs 26.53, 44.19 vs
                                               # 46.27), ties at 8K (16.59 vs 16.64): PREREG_CORR2 rule -> 1.5
CP2X_PART = 2                                  # cp2x_info's partition version (2: two tile counts c1 / c2)


def cp2x_starts(nt, ns, c1, c2, G):
    """the kernel's tile partition (csrc/cp2x_corr.cu cp2x_start): CTA b takes tiles [st[b], st[b + 1]); slab s runs on CTA s % G, so
    the first r = ns % G CTAs carry ceil(ns / G) slabs and take c1 tiles, the rest floor(ns / G) slabs and c2 tiles"""
    r = ns % G
    return [min(nt, min(b, r) * c1 + (b - min(b, r)) * c2) for b in range(G + 1)]


def cp2x_split(nt, ns, G, w):
    """(c1, c2, makespan): the smallest makespan max(c1 + w n_hi, c2 + w n_lo) in tile-units whose capacity r c1 + (G - r) c2 covers nt"""
    r, n_lo = ns % G, ns // G
    n_hi = n_lo + (1 if r else 0)
    k0 = max(0, nt // G - 3 - int(w * n_hi))                  # capacity is monotone in the makespan: start below the bound nt / G
    cands = sorted({k + w * n for k in range(k0, nt + 2) for n in (n_lo, n_hi)})
    for M in cands:
        c1, c2 = max(0, int(M - w * n_hi + 1e-9)), max(0, int(M - w * n_lo + 1e-9))
        if r * c1 + (G - r) * c2 >= nt:
            return c1, c2, max(c1 + w * n_hi if r else 0.0, c2 + w * n_lo)
    raise AssertionError((nt, ns, G, w))


class Cp2xCorr:
    """the cp2x back end of one device and shape (s1x1 / s2x1): plan(H, r0, p0, n1) -> plan dict (segment table, grid, slabs, weight;
    shared through an LRU, the caller keeps its own reference), maps(out_ext) -> (tm_ac, tm_s), launch(pl, maps, fin3, st, stream).
    fin3 = [X_1, B_1, M_1] fp32 [3][H][128][128] (the pass's final states), st = X_end out [H][128][128]; out_ext rows r0 .. r0 + n1 are
    corrected in place from the Phi rows p0 .. p0 + n1.  Bitwise == Corr2 (cp2_correct with slabs) on the same inputs."""
    _mods = {}
    _plans = PlanLRU()

    def __init__(s, dev, shape="s2x1"):
        import torch
        assert shape in ("s1x1", "s2x1"), shape
        s.arch = arch_of(dev)
        s.cu = ctypes.CDLL("libcuda.so.1")
        torch.zeros(1, device=dev)
        s.dev, s.shape = dev, shape
        if s.arch not in Cp2xCorr._mods:
            mod = ctypes.c_void_p()
            rc = s.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"cp2x_corr_{s.arch}.cubin").read_bytes()))
            assert rc == 0, f"cuModuleLoadData {rc} ({s.arch})"
            fns = {}
            for nm in ("cp2x_info", "cp2x_s1x1", "cp2x_s2x1"):
                f = ctypes.c_void_p()
                assert s.cu.cuModuleGetFunction(ctypes.byref(f), mod, nm.encode()) == 0, nm
                fns[nm] = f
            o = torch.zeros(6, dtype=torch.int32, device=dev)
            s._launch(fns["cp2x_info"], 1, 1, 0, [ctypes.c_void_p(o.data_ptr())], torch.cuda.current_stream(dev).cuda_stream)
            torch.cuda.synchronize(dev)
            info = o.tolist()
            assert info[2] == CPX_NSEG and info[3] == 16 + 64 * CPX_NSEG and info[4] == CPX_NT and info[5] == CP2X_PART, info
            smem, occ = dict(s1x1=info[0], s2x1=info[1]), {}
            for k, sm in smem.items():
                rc = s.cu.cuFuncSetAttribute(fns[f"cp2x_{k}"], 8, ctypes.c_int(sm))
                nb = ctypes.c_int(0)
                if rc == 0:
                    rc = s.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), fns[f"cp2x_{k}"], CPX_NT, ctypes.c_size_t(sm))
                occ[k] = int(nb.value) if rc == 0 else 0
            v, dv = ctypes.c_int(), ctypes.c_int()
            s.cu.cuCtxGetDevice(ctypes.byref(dv))
            s.cu.cuDeviceGetAttribute(ctypes.byref(v), 16, dv)        # the REAL SM count
            Cp2xCorr._mods[s.arch] = (mod, fns, smem, occ, int(v.value))
        s.mod, s.fns, s.smem_all, s.occ_all, s.n_sm = Cp2xCorr._mods[s.arch]
        s.fn, s.smem, s.occ = s.fns[f"cp2x_{shape}"], s.smem_all[shape], s.occ_all[shape]
        assert s.occ > 0, f"cp2x_{shape}: {s.smem} B of smem do not fit on {s.arch}"
        s.resident = s.occ * s.n_sm

    def _launch(s, fn, grid, block, smem, vals, stream):
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(v, ctypes.c_void_p) if isinstance(v, ctypes.Array)
                                                else ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        r = s.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, ctypes.c_void_p(stream), ptrs, None)
        assert r == 0, f"cuLaunchKernel {r}"

    def plan(s, H, r0, p0, n1, grid=None, w=None):
        """the launch plan of one (H, r0, p0, n1): grid = min(co-resident, max(tiles, slabs)) unless given; slab weight w (CP2X_W)"""
        w = CP2X_W if w is None else float(w)
        key = (s.arch, s.shape, H, r0, p0, n1, grid, w)
        if key in Cp2xCorr._plans:
            return Cp2xCorr._plans[key]
        segs, nt = sf2_segments(H, r0, p0, n1)
        ns = 8 * H
        G = max(1, min(grid or s.resident, max(nt, ns)))
        c1, c2, mk = cp2x_split(nt, ns, G, w)
        st = cp2x_starts(nt, ns, c1, c2, G)
        assert st[0] == 0 and st[-1] == nt and all(b >= a for a, b in zip(st, st[1:])), "cp2x partition"
        tw = [0] * (4 + 16 * CPX_NSEG)
        tw[:2] = [len(segs), nt]
        for i, g in enumerate(segs):
            tw[4 + 16 * i: 4 + 16 * (i + 1)] = [0 if k.startswith("_") else int(g[k]) for k in CPX_SEG]
        pl = dict(tab=(ctypes.c_int32 * len(tw))(*tw), grid=G, n_slab=ns, c1=c1, c2=c2, makespan=mk, w=w, nt=nt, H=H, shape=s.shape,
                  max_tiles=max(b - a for a, b in zip(st, st[1:])))
        Cp2xCorr._plans[key] = pl
        return pl

    def maps(s, out_ext):
        """(A / C map: 64 x 64 boxes, S map: 64 x 16 boxes) of out_ext [1, rows, H, 128] bf16 (built per call object, not cached)"""
        rows, cols = out_ext.shape[1], out_ext.shape[2] * D
        return bf16_map(s.cu, out_ext, rows, cols, 64), bf16_map(s.cu, out_ext, rows, cols, 16)

    def launch(s, pl, maps, fin3, st_out, stream):
        assert st_out.is_contiguous() and fin3.is_contiguous()
        s._launch(s.fn, pl["grid"], CPX_NT, s.smem, [maps[0], maps[0], maps[1], ctypes.c_void_p(fin3.data_ptr()),
                                                     ctypes.c_void_p(st_out.data_ptr()), pl["tab"], ctypes.c_int(pl["H"]),
                                                     ctypes.c_int(pl["n_slab"]), ctypes.c_int(pl["c1"]), ctypes.c_int(pl["c2"])], stream)

    def info(s, pl):
        return dict(corr=f"cp2x_{s.shape}", grid=pl["grid"], tiles=pl["nt"], n_slab=pl["n_slab"], w=pl["w"], c1=pl["c1"], c2=pl["c2"],
                    makespan=pl["makespan"], max_tiles=pl["max_tiles"], resident=s.resident, smem=s.smem, arch=s.arch, n_sm=s.n_sm)
