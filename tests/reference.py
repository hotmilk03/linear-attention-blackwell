"""FP64 reference for the precision gate.

truth(): the exact KDA recurrence in fp64, evaluated through the CP identity (pieces of <= 64 tokens run batched, fp64 compose and
correction; validated against the token-by-token loop MockChain).  precision(): relative L2 error per head of the output
and of the final state (median / max).  The precision gate compares against k8 (the sequential reference kernel): O <= 1.5 x k8,
S <= 4 x k8; all routed arms measured O worst ~1.03 x k8."""
import torch

BT, DK = 16, 128
LB = -5.0


def piece_cuts(T, N, align=64):
    """[0, l, 2l, ..., T] with l = ceil(T / N) rounded up to `align` (the last piece may be shorter)."""
    l = -(-T // N)
    l = -(-l // align) * align
    cuts = list(range(0, T, l)) + [T]
    return cuts


class MockChain:
    """K2 stand-in: for every sequence bidx of the launch (tokens cu[bidx]..cu[bidx+1]) run KDA token by token in fp64 from
    init[bidx] (pool [n, H, v, k]) with the launch's v, write out (bf16 or fp32, SCALE included) and fin[bidx] (fp32 [v][k]).
    Gate / norms as regime_bench.truth.  Sequences of a launch run batched (padded to the longest)."""

    def __init__(self, q, k, graw, beta, A_log, dt, scale):
        H = q.shape[2]
        self.qd = torch.nn.functional.normalize(q[0].double(), dim=-1, eps=1e-6) * scale
        self.kd = torch.nn.functional.normalize(k[0].double(), dim=-1, eps=1e-6)
        u = graw[0].double() + dt.double().view(H, DK)
        self.ag = (LB * torch.sigmoid(A_log.double().exp().view(H, 1) * u)).exp()
        self.bd = torch.sigmoid(beta[0].double())

    def __call__(self, v, cu, init, out, fin):
        cu = [int(x) for x in cu.tolist()]
        n = len(cu) - 1
        lens = [cu[i + 1] - cu[i] for i in range(n)]
        Lm = max(lens)
        H = v.shape[2]
        S = init[:n].double().transpose(-1, -2).clone()            # [n, H, k, v]
        for t in range(Lm):
            idx = [cu[i] + t for i in range(n) if t < lens[i]]
            live = [i for i in range(n) if t < lens[i]]
            ti = torch.tensor(idx, device=v.device)
            li = torch.tensor(live, device=v.device)
            Sl = S[li] * self.ag[ti][..., None]
            kd, qd = self.kd[ti], self.qd[ti]
            vn = v[0, ti].double() - torch.einsum("nhk,nhkv->nhv", kd, Sl)
            Sl = Sl + torch.einsum("nhk,nhv->nhkv", self.bd[ti][..., None] * kd, vn)
            out[0, ti] = torch.einsum("nhk,nhkv->nhv", qd, Sl).to(out.dtype)
            S[li] = Sl
        fin[:n].copy_(S.transpose(-1, -2).float())


def truth_cp(q, k, v, graw, beta, A_log, dt, st0, scale, N=64):
    """fp64 truth via the CP identity itself (exact algebra, so fp64 round-off only): pieces of ceil(T/N) tokens run batched
    (main from 0 / st0 with v, transfer from I with v = 0), fp64 compose and correction.  N x fewer sequential steps than
    truth_full; cp_check validates it against truth_full.  Returns (O [T, H, 128], S_T [H, v, k])."""
    H, T = q.shape[2], q.shape[1]
    m = MockChain(q, k, graw, beta, A_log, dt, scale)
    cuts = piece_cuts(T, N, BT)
    n = len(cuts) - 1
    lens = [b - a for a, b in zip(cuts[:-1], cuts[1:])]
    dev = q.device
    # batch rows: main pieces 0..n-1, transfer pieces 1..n-1
    rows = list(range(n)) + list(range(1, n))
    S = torch.zeros(len(rows), H, DK, DK, dtype=torch.float64, device=dev)
    if st0 is not None:
        S[0] = st0.reshape(H, DK, DK).double().transpose(-1, -2)
    S[n:] = torch.eye(DK, dtype=torch.float64, device=dev)
    is_tr = torch.tensor([0.0] * n + [1.0] * (n - 1), dtype=torch.float64, device=dev)
    starts = torch.tensor([cuts[p] for p in rows], device=dev)
    rl = torch.tensor([lens[p] for p in rows], device=dev)
    O = torch.empty(T, H, DK, dtype=torch.float64, device=dev)
    Otr = torch.zeros(T, H, DK, dtype=torch.float64, device=dev)
    vd = v[0].double()
    keep = (1.0 - is_tr)[:, None, None]
    mt_all = is_tr == 0
    for t in range(max(lens)):
        if t < min(lens):                                        # every row live: in place, no gather / scatter
            tok = starts + t
            S.mul_(m.ag[tok][..., None])
            kd = m.kd[tok]
            vn = vd[tok] * keep - torch.einsum("nhk,nhkv->nhv", kd, S)
            S.add_(torch.einsum("nhk,nhv->nhkv", m.bd[tok][..., None] * kd, vn))
            o = torch.einsum("nhk,nhkv->nhv", m.qd[tok], S)
            O[tok[mt_all]] = o[mt_all]
            Otr[tok[~mt_all]] = o[~mt_all]
            continue
        live = (rl > t).nonzero().flatten()
        tok = starts[live] + t
        Sl = S[live] * m.ag[tok][..., None]
        kd = m.kd[tok]
        vin = vd[tok] * (1.0 - is_tr[live])[:, None, None]
        vn = vin - torch.einsum("nhk,nhkv->nhv", kd, Sl)
        Sl = Sl + torch.einsum("nhk,nhv->nhkv", m.bd[tok][..., None] * kd, vn)
        o = torch.einsum("nhk,nhkv->nhv", m.qd[tok], Sl)
        mt = is_tr[live] == 0
        O[tok[mt]] = o[mt]
        Otr[tok[~mt]] = o[~mt]
        S[live] = Sl
    Xs = S.transpose(-1, -2)                                     # [rows, H, v, k] pool layout
    X = Xs[0].clone()                                            # X_1
    for p in range(1, n):
        a, b = cuts[p], cuts[p + 1]
        O[a:b] += torch.einsum("thj,hvj->thv", Otr[a:b], X)
        X = X @ Xs[n + p - 1] + Xs[p]
    return O, X.contiguous()


def truth(torch, inp, st0, lens, pieces=64):
    """fp64 reference per sequence (cpds.truth_cp: the CP identity in fp64, N pieces; validated against the token loop by
    cp_check): O [T, H, 128] over every token and S_T [n, H, v, k]."""
    q, k, v, graw, beta, A_log, dt, cu = inp
    H = q.shape[2]
    O, S, a = [], [], 0
    for i, L in enumerate(lens):
        sl = lambda x: x[:, a:a + L].contiguous()  # noqa: E731
        o, s = truth_cp(sl(q), sl(k), sl(v), sl(graw), sl(beta), A_log, dt, st0[i], DK ** -0.5,
                             N=max(1, min(pieces, L // 64)))
        O.append(o); S.append(s)
        a += L
    return torch.cat(O, 0), torch.stack(S, 0)


def precision(torch, out, fin, ref, layout="vk"):
    """relative L2 error vs the fp64 reference: output per head (pooled over tokens / sequences) and final state per
    (sequence, head): median / max.  layout: the arm's state orientation ('vk' = [n, H, v, k]; 'auto' tries both)."""
    O, S = ref
    d = out[0].double() - O
    r = ((d * d).sum(dim=(0, 2)) / (O * O).sum(dim=(0, 2)).clamp_min(1e-300)).sqrt()
    res = dict(o_med=float(r.median()), o_max=float(r.max()), finite=bool(torch.isfinite(out.float()).all()))
    if fin is not None:
        f = fin.double().reshape(S.shape)
        cands = {"vk": f} if layout == "vk" else {"vk": f, "kv": f.transpose(-1, -2)}
        best = None
        for lab, x in cands.items():
            e = ((x - S) ** 2).sum(dim=(-1, -2)).sqrt() / (S ** 2).sum(dim=(-1, -2)).sqrt().clamp_min(1e-300)
            cand = (float(e.max()), float(e.median()), lab)
            best = cand if best is None or cand[0] < best[0] else best
        res.update(s_med=best[1], s_max=best[0], s_layout=best[2], s_finite=bool(torch.isfinite(fin.float()).all()))
    return res
