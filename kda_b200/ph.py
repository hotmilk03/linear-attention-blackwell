"""PH world: pieces as heads.  A short-H call (H <= 4) is cut into N pieces per head; the N H pieces run as 2 N H kernel heads of one
persistent launch (main piece states + transfer matrices), then the r5a fused3 back end (corr.R5Corr.launch3) composes the piece
states and corrects the output rows.  MapPass: equal pieces; MapPassU: unequal pieces ('u')."""
import ctypes

from . import arms as AR
from ._drv import CUBIN, arch_of, libcuda, n_sm_real

D = 128
LB = -5.0
C = 32
CPD, PHU = 1 << 73, 1 << 77          # P42_ bits set on PH launches (already part of the frozen knobs)


def cuts(T, N, kind="near", w=None):
    """piece bases B_0 .. B_N (chunk-aligned).  'near': N pieces as even as possible (the first pieces one chunk longer);
    'w': weights w (continuous cuts, rounded to chunks, every piece >= 1 chunk)"""
    nc = T // C
    assert T % C == 0 and nc >= N
    if kind == "near":
        q, r = divmod(nc, N)
        ls = [q + (1 if p < r else 0) for p in range(N)]
    else:
        tw = sum(w)
        b = [round(nc * sum(w[:p]) / tw) for p in range(N + 1)]
        ls = [max(1, b[p + 1] - b[p]) for p in range(N)]
        ls[-1] = nc - sum(ls[:-1])
        assert ls[-1] >= 1
    bases = [0]
    for x in ls:
        bases.append(bases[-1] + x * C)
    assert bases[-1] == T
    return bases


class _Prep:
    """ph_prep (equal pieces) / ph_prep_u (unequal pieces): beta replica + per-piece initial states, grid 2 SMs x 256"""
    _m = {}

    def __init__(s, dev, kname):
        import torch
        s.arch = arch_of(dev)
        s.cu = libcuda()
        torch.zeros(1, device=dev)
        key = (s.arch, kname)
        if key not in _Prep._m:
            mod, f = ctypes.c_void_p(), ctypes.c_void_p()
            assert s.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p((CUBIN / f"{kname}_{s.arch}.cubin").read_bytes())) == 0
            assert s.cu.cuModuleGetFunction(ctypes.byref(f), mod, kname.encode()) == 0
            _Prep._m[key] = (mod, f, n_sm_real(s.cu))
        s.mod, s.fn, s.n_sm = _Prep._m[key]

    def launch(s, args, stream):
        import torch
        vals = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(int(a)) for a in args]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(x), ctypes.c_void_p) for x in vals])
        assert s.cu.cuLaunchKernel(s.fn, 2 * s.n_sm, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(stream), ptrs, None) == 0


class MapPass:
    """one (T, H, N) row of the PH-map pass on fork module F, kernel heads H' = 2 H N (equal pieces)"""

    def __init__(s, torch, F, inp, T, H, N):
        q = inp[0]
        assert T % N == 0 and (T // N) % 32 == 0 and (2 * H * N) % 8 == 0
        s.torch, s.F, s.T, s.H, s.N, s.L, s.HN, s.HK = torch, F, T, H, N, T // N, H * N, 2 * H * N
        dev = q.device
        s.bk = torch.empty(1, s.L, s.HK, dtype=inp[4].dtype, device=dev)
        s.A = inp[5].reshape(H).repeat_interleave(N).repeat(2).contiguous()
        dtr = inp[6].reshape(H, D).repeat_interleave(N, dim=0).repeat(2, 1)
        s.dt = (dtr if inp[6].dim() == 2 else dtr.reshape(-1)).contiguous()
        s.init = torch.zeros(1, s.HK, D, D, dtype=torch.float32, device=dev)
        s.init[0, s.HN:] = torch.eye(D, dtype=torch.float32, device=dev)
        s.out = torch.empty(1, s.L, s.HK, D, dtype=inp[2].dtype, device=dev)
        s.fin = torch.zeros(1, s.HK, D, D, dtype=torch.float32, device=dev)
        s.cu = torch.tensor([0, s.L], dtype=torch.int32, device=dev)
        s.plan = F.make_plan([0, s.L], s.HK, dev)
        s.prep_k = _Prep(dev, "ph_prep")

    def prep(s, inp, st0):
        st = s.torch.cuda.current_stream().cuda_stream
        h0 = st0.reshape(s.H, D, D).contiguous() if st0 is not None else s.init
        s.prep_k.launch([inp[4], h0, s.bk, s.init, s.T, s.H, s.N, int(st0 is not None)], st)

    def run(s, inp):
        """the persistent launch (the caller holds the arm's knob context: P43_ = N, P42_ |= CPD)"""
        q, k, v, g = inp[:4]
        s.F.fwd(q, k, v, g, s.bk, D ** -0.5, s.out, s.A, s.dt, LB, initial_state=s.init, final_state=s.fin, cu_seqlens=s.cu, plan=s.plan)


def piece_of(j, HN, N):
    return (j - (j >= HN) * HN) % N


class MapPassU:
    """one (T, H, N, bases) row of the PH-map pass with unequal pieces on fork module F; kernel heads H' = 2 H N"""

    def __init__(s, torch, F, inp, T, H, N, bases):
        q = inp[0]
        assert len(bases) == N + 1 and bases[0] == 0 and bases[-1] == T and all(b % C == 0 for b in bases) and (2 * H * N) % 8 == 0
        s.torch, s.F, s.T, s.H, s.N, s.HN, s.HK = torch, F, T, H, N, H * N, 2 * H * N
        s.bases = [int(b) for b in bases]
        s.lp = [s.bases[p + 1] - s.bases[p] for p in range(N)]
        s.L = max(s.lp)
        dev = q.device
        s.bk = torch.zeros(1, s.L, s.HK, dtype=inp[4].dtype, device=dev)
        s.A = inp[5].reshape(H).repeat_interleave(N).repeat(2).contiguous()
        dtr = inp[6].reshape(H, D).repeat_interleave(N, dim=0).repeat(2, 1)
        s.dt = (dtr if inp[6].dim() == 2 else dtr.reshape(-1)).contiguous()
        s.init = torch.zeros(1, s.HK, D, D, dtype=torch.float32, device=dev)
        s.init[0, s.HN:] = torch.eye(D, dtype=torch.float32, device=dev)
        s.out = torch.zeros(1, s.L, s.HK, D, dtype=inp[2].dtype, device=dev)
        s.fin = torch.zeros(1, s.HK, D, D, dtype=torch.float32, device=dev)
        s.cu = torch.tensor([0, s.L], dtype=torch.int32, device=dev)
        s.btab = torch.tensor(s.bases, dtype=torch.int32, device=dev)
        s.plan = F.make_plan([0, s.L], s.HK, dev)
        so, sc = s.plan[1].tolist(), s.plan[2].tolist()
        assert so == list(range(len(so))), "PHU: make_plan split a chain (one piece per kernel head is required)"
        s.len_of = [s.lp[piece_of(j, s.HN, N)] for j in range(s.HK)]
        s.plan[4].copy_(torch.tensor([s.len_of[c] for c in sc[:so[-1]]] + s.plan[4].tolist()[so[-1]:], dtype=s.plan[4].dtype, device=dev))
        s.prep_k = _Prep(dev, "ph_prep_u")

    def prep(s, inp, st0):
        st = s.torch.cuda.current_stream().cuda_stream
        h0 = st0.reshape(s.H, D, D).contiguous() if st0 is not None else s.init
        s.prep_k.launch([inp[4], h0, s.bk, s.init, s.btab, s.T, s.H, s.N, int(st0 is not None)], st)

    def run(s, inp):
        """the persistent launch (the caller holds the arm's knob context: P43_ = N, P42_ |= CPD | PHU)"""
        q, k, v, g = inp[:4]
        s.F.HY["ph_base"] = list(s.bases[:s.N])
        s.F.HY["ph_len"] = list(s.len_of)
        s.F.fwd(q, k, v, g, s.bk, D ** -0.5, s.out, s.A, s.dt, LB, initial_state=s.init, final_state=s.fin, cu_seqlens=s.cu, plan=s.plan)


class PHCall:
    """one PH arm on one (T, H) call: prep -> persistent pass -> fused3 back end.  out [1, T, H, 128] bf16, st [1, H, 128, 128] fp32"""
    _corr = {}

    def __init__(s, torch, F, a, inp, st0, T, h0=True):
        from . import corr as R5
        H = int(inp[0].shape[2])
        s.torch, s.F, s.a, s.inp, s.st0 = torch, F, a, inp, (st0 if h0 else None)
        N, phu = a["N"], a["phu"]
        dev = inp[0].device
        k = (a["fstep"], a["xh"], a["order"])
        if k not in PHCall._corr:
            PHCall._corr[k] = R5.R5Corr(dev, compose=2, fused=True, il=True, fstep=a["fstep"], xh=a["xh"], order=a["order"])
        s.c = c = PHCall._corr[k]
        if a["fstep"] == 3 and 8 * H * (N - 1) > min(2 * c.n_sm, c.resident3):
            raise RuntimeError(f"scan grid {8 * H * (N - 1)} > co-resident {min(2 * c.n_sm, c.resident3)}")
        s.mp = MapPassU(torch, F, inp, T, H, N, cuts(T, N)) if phu else MapPass(torch, F, inp, T, H, N)
        s.T, s.H, s.N = T, H, N
        s.out = torch.empty(1, T, H, D, dtype=torch.bfloat16, device=dev)
        s.sbuf, s.st = torch.zeros(max(1, N - 2), H, D, D, device=dev), torch.zeros(1, H, D, D, device=dev)
        s.pa = (s.mp.L, H * N, list(s.mp.bases)) if phu else (s.mp.L, H * N)

    def main(s):
        s.mp.prep(s.inp, s.st0)
        with AR.knobs(s.F, s.a):
            s.mp.run(s.inp)

    def correct(s):
        s.c.launch3(s.mp.out, s.out, s.mp.fin, s.sbuf, s.st, s.H, s.T, s.N, s.torch.cuda.current_stream().cuda_stream, ph=s.pa)

    def __call__(s):
        s.main()
        s.correct()
