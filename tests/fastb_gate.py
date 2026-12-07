"""FASTB (KDA_PLUGIN_FASTB, ksc/plan/e2e/SPG.md section 3.1): $0 bitwise gate on any CUDA GPU.

The gate remap of e2e/pack_inputs' three kernels -- _pack (pack), _gate_beta (gate_beta, the in-place path), _pack_conv2's gate role
(pack_conv, P + D) -- with FASTB on vs off (off = the old kernels: SASS-identical to the pre-FASTB commit) and, with --old DIR, vs the
pack_inputs.py in DIR (the old file itself):
  all 65 536 bf16 g bit patterns (one per row, broadcast over the row's H x 128 channels) x A_log per head x dt_bias per channel (grid:
  Kimi-48B-like ranges + extremes), so every (g, A_log, dt_bias) triple of the grid is one element.  z must be bitwise the old z for
  every element whose x = g + dt is not NaN (ndiff 0); NaN x may differ (counted, reported).  q / k / v / beta, pad rows and the conv
  state cache must be bitwise equal everywhere.
Plus small shapes: H 12 (a partial 1024 tile), padded B > 1 layouts, lb -3 / -8, remap off (FASTB must be a no-op), _pack_conv2 tiles.
  python tests/fastb_gate.py [--old DIR] [--out JSON] [--heads 16]
Prints one line per check and 'FASTB <ok>/<n>'; exit 1 on any failure."""
import argparse
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "e2e"))
import torch  # noqa: E402
import pack_inputs as PK  # noqa: E402

D = 128
BF = torch.bfloat16
# A_log per head: Kimi-Linear / KDA init log(U(1, 16)) = [0, 2.77], trained drift both ways, and extremes (exp(A) tiny / large)
A_GRID = [-20.0, -10.0, -6.0, -3.0, -1.5, -0.5, 0.0, 0.25, 0.7, 1.0, 1.6, 2.2, 2.77, 4.0, 6.0, 10.0]


def dt_grid(n=D, seed=0):
    """dt_bias per channel: 0 / -0 (x = g exactly, all bf16 incl. denormals), KDA init inv-softplus(U(1e-3, 0.1)) = [-6.9, -2.25], a
    linear sweep, random fp32 (x not a bf16), the x > 20 switch region and extremes"""
    g = torch.Generator().manual_seed(seed)
    fix = [0.0, -0.0, 1e-30, -1e-30, 1e-7, -1e-7, 20.0, -20.0, 19.999998, 20.000002, 30.0, -30.0, 88.0, -88.0, 1e4, -1e4]
    dt0 = torch.rand(24, generator=g) * (0.1 - 1e-3) + 1e-3
    init = torch.log(torch.expm1(dt0)).tolist()
    sweep = torch.linspace(-12.0, 8.0, 48).tolist()
    rnd = (torch.randn(n - len(fix) - 24 - 48, generator=g) * 4).tolist()
    v = torch.tensor(fix + init + sweep + rnd, dtype=torch.float32)
    assert v.numel() == n
    return v


class Res:
    def __init__(self):
        self.rows, self.bad = [], 0

    def check(self, name, ok, detail=""):
        self.rows.append(dict(check=name, ok=bool(ok), detail=str(detail)[:400]))
        self.bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail != "" else ""), flush=True)


def bits(x):
    return x.view(torch.int16) if x.dtype == BF else x.view(torch.int32) if x.dtype == torch.float32 else x


def zcmp(z1, z0, nan):
    """(ndiff outside NaN x, ndiff at NaN x, compared elements)"""
    d = bits(z1) != bits(z0)
    return int((d & ~nan).sum()), int((d & nan).sum()), int((~nan).sum())


def conv_args(HK, slots, B, dev, seed):
    g_ = torch.Generator(device=dev).manual_seed(seed)
    W = (torch.randn(3 * HK, 4, device=dev, generator=g_) * 0.5).float()
    cache = (torch.randn(slots, 3, 3 * HK, device=dev, generator=g_) * 2).to(BF)     # vLLM's SD layout; kernels take [slots, 3P, 3]
    cidx = (torch.randperm(slots - 1, device="cpu")[:B] + 1).to(torch.int32).to(dev)
    hinit = torch.tensor([i % 2 == 0 for i in range(B)], device=dev)
    return W, cache, cidx, hinit


def conv_dict(W, cache, cidx, hinit, HK):
    cs = cache.transpose(-1, -2)
    return dict(w=tuple(W[i * HK:(i + 1) * HK] for i in range(3)), cs=tuple(cs[:, i * HK:(i + 1) * HK] for i in range(3)), cidx=cidx,
                hinit=hinit)


def run3(M, fb, lens, plens, q, k, v, g, beta, A, dt, conv0, cfg, lb, remap=True, dense=False):
    """(pack outs, gate_beta outs, pack_conv outs, conv cache after) of module M with FASTB fb (None: M has no FASTB = the old file)"""
    dev, H = q.device, q.shape[2]
    kw = {} if fb is None else dict(fastb=fb)
    _, mp, _, _ = PK.layout(lens, 0 if dense else 64, dev, plens=plens)
    Tp = len(mp)
    o1 = [torch.empty(1, Tp, H, D, dtype=BF, device=dev) for _ in range(4)] + [torch.empty(1, Tp, H, dtype=BF, device=dev)]
    M.pack(mp, q, k, v, g, beta, A, dt, o1, remap=remap, lb=lb, **kw)
    T = q.shape[1]
    o2 = [torch.empty(1, T, H, D, dtype=BF, device=dev), torch.empty(1, T, H, dtype=BF, device=dev)]
    M.gate_beta(g, beta, A, dt, o2[0], o2[1], remap=remap, lb=lb, **kw)
    W, cache, cidx, hinit = conv0
    c = cache.clone()
    o3 = [torch.empty(1, Tp, H, D, dtype=BF, device=dev) for _ in range(4)] + [torch.empty(1, Tp, H, dtype=BF, device=dev)]
    blk = PK.to_dev(PK.conv_blocks(lens, plens, cfg[0]), dev)
    M.pack_conv(blk, q, k, v, g, beta, A, dt, o3, conv_dict(W, c, cidx, hinit, H * D), remap=remap, lb=lb, cfg=cfg, **kw)
    torch.cuda.synchronize()
    return o1, o2, o3, c


def compare(R, tag, new, ref, nanx, mp_real=None):
    """z: ndiff 0 outside NaN x; everything else bitwise.  nanx [1, T, H, D] bool on the source rows; mp_real: (idx of real rows in the
    padded layout) for pack / pack_conv"""
    (p1, g1, c1, cc1), (p0, g0, c0, cc0) = new, ref
    for nm, o1, o0, padded in (("pack", p1, p0, True), ("gate_beta", g1, g0, False), ("pack_conv", c1, c0, True)):
        if padded and mp_real is not None:
            nan = torch.zeros_like(o1[3], dtype=torch.bool)
            nan[:, mp_real] = nanx
        else:
            nan = nanx
        zi = 3 if len(o1) == 5 else 0
        n_ok, n_nan, n = zcmp(o1[zi], o0[zi], nan)
        rest = [i for i in range(len(o1)) if i != zi]
        rest_ok = all(torch.equal(bits(o1[i]), bits(o0[i])) for i in rest)
        R.check(f"{tag} {nm}: z bitwise outside NaN x, other outputs bitwise", n_ok == 0 and rest_ok,
                f"z ndiff {n_ok} / {n} non-NaN elements; ndiff at NaN x {n_nan} / {int(nan.sum())}; other outputs equal {rest_ok}")
    R.check(f"{tag} pack_conv: conv state cache bitwise", torch.equal(bits(cc1), bits(cc0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=None, help="a directory with the pre-FASTB pack_inputs.py (compared as well)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--heads", type=int, default=len(A_GRID))
    a = ap.parse_args()
    dev = torch.device("cuda")
    R = Res()
    OLD = None
    if a.old:
        spec = importlib.util.spec_from_file_location("pack_inputs_old", str(pathlib.Path(a.old) / "pack_inputs.py"))
        OLD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(OLD)
        assert not hasattr(OLD, "_remap_fb"), "--old must be the pre-FASTB file"
    print(f"gpu {torch.cuda.get_device_name()} sm_{''.join(map(str, torch.cuda.get_device_capability()))}; KDA_PLUGIN_FASTB env "
          f"{PK.FASTB} (the calls below pass fastb explicitly); old file {a.old}", flush=True)

    # (1) all 65 536 bf16 g x A_GRID heads x dt grid channels, one sequence (dense rows: mp = identity, no pad rows)
    H = a.heads
    A = torch.tensor((A_GRID * (-(-H // len(A_GRID))))[:H], dtype=torch.float32, device=dev)
    dt = dt_grid().to(dev).repeat(H)
    T = 65536
    gall = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(BF).to(dev)
    g = gall.view(1, T, 1, 1).expand(1, T, H, D).contiguous()
    gen = torch.Generator(device=dev).manual_seed(1)
    q = (torch.randn(1, T, H, D, device=dev, generator=gen) * 2).to(BF)
    beta = torch.rand(1, T, H, device=dev, generator=gen).to(BF)
    nanx = torch.isnan(g.float() + dt.view(1, 1, H, D))
    print(f"(1) T {T} x H {H} x D {D} = {g.numel()} elements; A_log {A.tolist()}; dt range [{dt.min().item():.3g}, {dt.max().item():.3g}]"
          f"; NaN x {int(nanx.sum())}", flush=True)
    conv0 = conv_args(H * D, 4, 1, dev, 2)
    for cfg in ((32, 512, 4, 2), (16, 512, 4, 2)):
        lens = [T]
        new1 = run3(PK, True, lens, lens, q, q, q, g, beta, A, dt, conv0, cfg, PK.LB, dense=True)
        new0 = run3(PK, False, lens, lens, q, q, q, g, beta, A, dt, conv0, cfg, PK.LB, dense=True)
        compare(R, f"all-bf16 cfg {cfg} FASTB 1 vs 0", new1, new0, nanx)
        if OLD is not None:
            old = run3(OLD, None, lens, lens, q, q, q, g, beta, A, dt, conv0, cfg, PK.LB, dense=True)
            compare(R, f"all-bf16 cfg {cfg} FASTB 1 vs old file", new1, old, nanx)
            same = all(torch.equal(bits(x), bits(y)) for o1, o0 in zip(new0[:3], old[:3]) for x, y in zip(o1, o0)) and \
                torch.equal(bits(new0[3]), bits(old[3]))
            R.check(f"all-bf16 cfg {cfg} FASTB 0 vs old file: every output bitwise (NaN x included)", same)
        # NaN x: what FASTB does there (documented: may differ)
        z1, z0 = new1[0][3], new0[0][3]
        dn = (bits(z1) != bits(z0)) & nanx
        print(f"    NaN x: {int(dn.sum())} of {int(nanx.sum())} z differ (old z there: "
              f"{sorted(set(bits(z0)[nanx].unique().tolist()))[:6]}; FASTB z: {sorted(set(bits(z1)[dn].unique().tolist()))[:6]} ...)")
        del new1, new0
        torch.cuda.empty_cache()
    del g, q, beta, nanx
    torch.cuda.empty_cache()

    # (2) small shapes: partial tiles (H 12), padded B > 1, lb -3 / -8, remap off, tiles
    cases = [([3000, 2048, 1200, 44], 12, -5.0, (32, 512, 4, 2)), ([2048, 5], 16, -5.0, (16, 512, 4, 2)),
             ([700, 33, 1], 32, -3.0, (64, 1024, 8, 2)), ([512, 100], 8, -8.0, (16, 256, 2, 2)), ([300], 48, -5.0, (32, 512, 4, 4))]
    for i, (lens, H, lb, cfg) in enumerate(cases):
        T = sum(lens)
        gen = torch.Generator(device=dev).manual_seed(10 + i)
        big = (torch.randn(1, T, 3 * H * D + H + D, device=dev, generator=gen) * 2).to(BF)      # vLLM-like strided q / k / v / beta
        q, k, v = (big[..., j * H * D:(j + 1) * H * D].unflatten(-1, (H, D)) for j in range(3))
        beta = big[..., 3 * H * D:3 * H * D + H]
        g = (torch.randn(1, T, H, D, device=dev, generator=gen) * 6).to(BF)
        A = torch.log(torch.empty(H, device=dev).uniform_(0.5, 20, generator=gen))
        dt = torch.empty(H * D, device=dev).uniform_(-8, 3, generator=gen)
        plens = [-(-n // 64) * 64 for n in lens]
        _, mp, idx, _ = PK.layout(lens, 64, dev, plens=plens)
        nanx = torch.isnan(g.float() + dt.view(1, 1, H, D))
        conv0 = conv_args(H * D, 2 * len(lens) + 3, len(lens), dev, 20 + i)
        tag = f"small {lens} H{H} lb {lb} cfg {cfg}"
        for remap in (True, False):
            new1 = run3(PK, True, lens, plens, q, k, v, g, beta, A, dt, conv0, cfg, lb, remap=remap)
            new0 = run3(PK, False, lens, plens, q, k, v, g, beta, A, dt, conv0, cfg, lb, remap=remap)
            compare(R, f"{tag} remap {remap} FASTB 1 vs 0", new1, new0, nanx, mp_real=idx)
            if OLD is not None:
                old = run3(OLD, None, lens, plens, q, k, v, g, beta, A, dt, conv0, cfg, lb, remap=remap)
                compare(R, f"{tag} remap {remap} FASTB 1 vs old file", new1, old, nanx, mp_real=idx)
        # the remap itself is still the gate (sanity: FASTB z vs gate_remap.reference, within the bf16 rounding of z; gate_remap's rule
        # 1e-2 is for lb -5, the rounding error in gate units scales with |lb|)
        from gate_remap import reference as rref
        zr = rref(g, A, dt, lb=lb)
        _, o2, _, _ = run3(PK, True, lens, plens, q, k, v, g, beta, A, dt, conv0, cfg, lb)
        er = float((lb * torch.sigmoid(o2[0].float()) - lb * torch.sigmoid(zr.float())).abs().max())
        tol = 1e-2 * abs(lb) / 5.0
        R.check(f"{tag}: FASTB gate(z) vs gate_remap.reference <= {tol:.3g} (its rule, x |lb| / 5)", er <= tol,
                f"max |gate(z) - gate(ref)| {er:.3e}")

    print(f"FASTB {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(dict(rows=R.rows, bad=R.bad), indent=1))
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
