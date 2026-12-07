"""corrk probe (ksc/plan/e2e/CORR_KERNEL.md, PREREG results/corrk/PREREG_CORRK.md): the correction back ends alone on random buffers.
No persistent kernel, no JIT: raw-CUDA cubins only (kda_b200/cubin), so it runs as is on a B200 box and on the cluster RTX 5090.
  python e2e/corrk_probe.py [--groups ph,sf2,sf] [--check] [--rounds 7] [--reps 20] [--out probe.jsonl]
Groups (one record per (cell, arm): per-node device us of graph replays under torch.profiler + back-to-back us of 20 calls in one graph):
  ph   H4 2K N4 / 4K N6u (the PH layout of the U2b cells): cp_compose2 (PH program) / the correction alone: fused3x n_comp 0 (back=cp2's)
       vs cpx s1x1 / s2x1 / s4x2 (back=cp2x / cp2x2 / cp2x4) vs CP-H's cp_correct3h on the HF layout of the same (T, H, N)
  sf2  cp2SJ (N = 2 SF) rows at H16 4K / 8K / 16K / 32K and H8 8K / 16K: cp2_correct with slabs (= the shipped correction), cp2_correct
       rows only (n_slab 0), cpx rows only (s1x1 / s2x1 / s4x2) on the same out_ext with the fp16 image of X_1 made by torch
  sf   the sf:4 back end (r5a fused3x_s1, p3 + xh, compose inside) at H8 8K / 16K / 32K (KDA H8 routes, GDN 2/8 16K): its node time
  sf2x the full cp2x back end (corr.Cp2xCorr, csrc/cp2x_corr.cu: cpx rows with the X_1 image made in the kernel + the X_end slabs, one
       launch; CORR_KERNEL.md section 6) s1x1 / s2x1 x slab weight w 0.75 / 0 / 1.5 vs the shipped cp2_correct (rows + slabs) at H16 4K-32K
       and H8 8K-32K (not in the default --groups: the corr2 phase runs it)
  sfx  the sfx back end (sf_cpx.SFBackX: cp_compose2 on the SF layout + cpx s1x1 / s2x1) vs the sf:4 p3x back end at H8 8K-32K
       (corr2 phase; --check: rows of pieces 0 / 1 bitwise == fused3x_s1, pieces >= 2 and the state reported: TF32 compose class)
--check: bitwise gates on the same inputs before timing: ph: cpx out == fused3x n_comp 0 out (same X images); sf2: cpx rows == cp2_correct
rows-only (X_1 image = fp16 RN of fin3[0], cp2's staging), rows outside the corrected range untouched; sf2x: out_ext and st bitwise ==
cp2_correct with slabs (default grid and grid 7: several slabs and head changes per CTA).  Exit 1 on a failed check."""
import argparse
import json
import os
import statistics
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import torch  # noqa: E402

D = 128
S = None
BAD = []


def prof(fn, rounds, reps):
    """per-node device us (median over reps replays) + span; b2b = 20 calls in one graph, event-timed, median of rounds"""
    from torch.profiler import ProfilerActivity, profile
    g = torch.cuda.CUDAGraph()
    fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=S):
        fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
    f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    f.close()
    p.export_chrome_trace(f.name)
    ev = json.load(open(f.name))["traceEvents"]
    os.unlink(f.name)
    ops = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
    m = max(1, len(ops) // reps)
    rr = [ops[i * m:(i + 1) * m] for i in range(reps)]
    nodes = [(rr[0][j]["name"].split("(")[0][-24:], round(statistics.median(r[j]["dur"] for r in rr), 2)) for j in range(m)]
    span = statistics.median(r[-1]["ts"] + r[-1]["dur"] - r[0]["ts"] for r in rr)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=S):
        for _ in range(20):
            fn()
    ts = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(S)
        g2.replay()
        b.record(S)
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / 20)
    del g, g2
    return dict(nodes=nodes, span=round(span, 2), b2b=round(statistics.median(ts), 2))


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        BAD.append(name)


def shapes(R5, dev):
    out = []
    for k in R5.CPX_SHAPES:
        try:
            out.append((k, R5.CpxCorr(dev, k)))
        except AssertionError as ex:
            print(f"SKIP cpx_{k}: {ex}", flush=True)
    return out


def group_ph(a, fo):
    from kda_b200 import corr as R5
    from kda_b200 import ph as PH
    from kda_b200 import cph as CPH
    from kda_b200.ph_cp2 import PHBackCP2
    dev = torch.device("cuda")
    cpx = shapes(R5, dev)
    for cell, T, N, unequal in (("2K", 2048, 4, False), ("4K", 4096, 6, True)):
        H = 4
        HN = H * N
        bases = PH.cuts(T, N) if unequal else [p * (T // N) for p in range(N + 1)]
        L = max(bases[p + 1] - bases[p] for p in range(N))
        pa = (L, HN, bases) if unequal else (L, HN)
        b = PHBackCP2(torch, dev, H, T, N, pa, kind="cp2")
        g = torch.Generator(device=dev).manual_seed(7)
        b.pool.normal_(generator=g).mul_(0.02)
        osrc = torch.randn(1, L, 2 * HN, D, device=dev, generator=g).to(torch.bfloat16)
        odst = torch.zeros(1, T, H, D, dtype=torch.bfloat16, device=dev)
        st = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
        b.compose(st())
        torch.cuda.synchronize()
        # back=cp2's correction waits for flags that its compose program sets: time compose + correct (two nodes)
        arms = [("cp_compose2 + fused3x n_comp 0 (back=cp2)", lambda: b.launch(osrc, odst, st()))]
        ref = None
        if a.check:
            b.correct(osrc, odst, st())
            torch.cuda.synchronize()
            ref = odst.clone()
        segs, nt = R5.ph_segments(H, N, bases)
        for k, c in cpx:
            tab, grid = c.plan(segs, nt)
            tma, tms = c.bf16_map(osrc, L, 2 * HN * D, 64), c.bf16_map(odst, T, H * D, 16)
            fn = (lambda c=c, tab=tab, grid=grid, tma=tma, tms=tms: c.launch(tma, tma, tms, b.x16, tab, grid, st()))
            if ref is not None:
                for gg in (grid, 7):
                    t2, g2 = c.plan(segs, nt, grid=gg)
                    odst.zero_()
                    c.launch(tma, tma, tms, b.x16, t2, g2, st())
                    torch.cuda.synchronize()
                    check(f"ph {cell} cpx_{k} grid {g2}: out bitwise == fused3x n_comp 0", torch.equal(odst, ref),
                          f"{int((odst != ref).sum())} differ")
            arms.append((f"cpx_{k} (grid {grid}, {nt} tiles)", fn))
        # CP-H's correction on the HF layout of the same (T, H, N): 64-aligned equal cuts, units (p, h, tok0) for every piece
        r = CPH.CP21(T, H, N, dev, True, cuts=CPH.piece_cuts(T, N))
        out_k = torch.randn(1, T, 2 * H, D, device=dev, generator=g).to(torch.float16).view(torch.bfloat16)
        out_u = torch.zeros(1, T, H, D, dtype=torch.bfloat16, device=dev)
        r.x16.copy_(torch.randn(r.x16.shape, device=dev, generator=g).mul_(0.02).to(torch.float16))
        arms.append((f"cp_correct3h (CP-H HF, {r.units.shape[0]} units / {r.ranges.shape[0]} CTAs)",
                     lambda: r.phase_correct(out_k, out_u, st())))
        for name, fn in arms:
            rec = prof(fn, a.rounds, a.reps)
            rec.update(group="ph", cell=cell, H=H, T=T, N=N, arm=name, gpu=torch.cuda.get_device_name())
            fo.write(json.dumps(rec) + "\n")
            print(f"ph {cell} {name:<52} b2b {rec['b2b']:6.2f} span {rec['span']:6.2f}  " + " ".join(f"{n}:{d}" for n, d in rec["nodes"]),
                  flush=True)
        del b, r


def cp2_cut(T):
    nc = T // 32
    c = 5 * int(round(nc / 10.0))
    return c * 32, T - c * 32


def group_sf2(a, fo):
    from kda_b200 import corr as R5
    dev = torch.device("cuda")
    cpx = shapes(R5, dev)
    c2 = R5.Corr2(dev)
    st = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
    for H, T in ((16, 4096), (16, 8192), (16, 16384), (16, 32768), (8, 8192), (8, 16384)):
        if T > a.max_t:
            continue
        r0, n1 = cp2_cut(T)
        rows = T + n1
        g = torch.Generator(device=dev).manual_seed(11)
        out0 = torch.randn(1, rows, H, D, device=dev, generator=g).to(torch.bfloat16)
        out = out0.clone()
        fin3 = torch.randn(3, H, D, D, device=dev, generator=g).mul_(0.02)
        stt = torch.zeros(1, H, D, D, device=dev)
        x16 = torch.zeros(H, D, 136, dtype=torch.float16, device=dev)
        x16[:, :, :D] = fin3[0].half()
        cell = f"H{H} {T // 1024}K"
        arms = [("cp2_correct (rows + slabs = shipped)", lambda: c2.launch(out, fin3, stt, H, r0, T, n1, True, st())),
                ("cp2_correct rows only", lambda: c2.launch(out, fin3, stt, H, r0, T, n1, False, st()))]
        ref = None
        if a.check:
            out.copy_(out0)
            c2.launch(out, fin3, stt, H, r0, T, n1, False, st())
            torch.cuda.synchronize()
            ref = out.clone()
        segs, nt = R5.sf2_segments(H, r0, T, n1)
        for k, c in cpx:
            tab, grid = c.plan(segs, nt)
            tma, tms = c.bf16_map(out, rows, H * D, 64), c.bf16_map(out, rows, H * D, 16)
            if ref is not None:
                for gg in (grid, 7):
                    t2, g2 = c.plan(segs, nt, grid=gg)
                    out.copy_(out0)
                    c.launch(tma, tma, tms, x16, t2, g2, st())
                    torch.cuda.synchronize()
                    check(f"sf2 {cell} cpx_{k} grid {g2}: rows bitwise == cp2_correct rows only (and the rest untouched)",
                          torch.equal(out, ref), f"{int((out != ref).sum())} differ")
            arms.append((f"cpx_{k} rows only (grid {grid}, {nt} tiles)",
                         lambda c=c, tab=tab, grid=grid, tma=tma, tms=tms: c.launch(tma, tma, tms, x16, tab, grid, st())))
        mb = n1 * H * 768 / 1e6
        for name, fn in arms:
            out.copy_(out0)
            rec = prof(fn, a.rounds, a.reps)
            rec.update(group="sf2", cell=cell, H=H, T=T, r0=r0, n1=n1, MB=round(mb, 2), arm=name, gpu=torch.cuda.get_device_name())
            fo.write(json.dumps(rec) + "\n")
            print(f"sf2 {cell} {name:<44} b2b {rec['b2b']:6.2f} span {rec['span']:6.2f} ({mb:.1f} MB)  "
                  + " ".join(f"{n}:{d}" for n, d in rec["nodes"]), flush=True)
        del out, out0, fin3


SF2X_CELLS = ((16, 4096), (16, 8192), (16, 16384), (16, 32768), (8, 8192), (8, 16384), (8, 32768))
SF2X_W = (0.75, 0.0, 1.5)                 # slab weights: the default first (CORR_KERNEL 6.2), then the sweep


def group_sf2x(a, fo):
    """the full cp2x back end (Cp2xCorr: rows with the in-kernel X_1 image + the X_end slabs, one launch) vs the shipped cp2_correct (rows
    + slabs) on the same out_ext / fin3; --check: out_ext AND st bitwise == cp2_correct's (default grid, grid 7, every w)"""
    from kda_b200 import corr as R5
    dev = torch.device("cuda")
    c2 = R5.Corr2(dev)
    cx = []
    for k in ("s1x1", "s2x1"):
        try:
            cx.append((k, R5.Cp2xCorr(dev, k)))
        except AssertionError as ex:
            print(f"SKIP cp2x_{k}: {ex}", flush=True)
    st = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
    for H, T in SF2X_CELLS:
        if T > a.max_t:
            continue
        r0, n1 = cp2_cut(T)
        rows = T + n1
        g = torch.Generator(device=dev).manual_seed(17)
        out0 = torch.randn(1, rows, H, D, device=dev, generator=g).to(torch.bfloat16)
        out = out0.clone()
        fin3 = torch.randn(3, H, D, D, device=dev, generator=g).mul_(0.02)
        fin3[2] += torch.eye(D, device=dev) * 0.5                     # M_1 with weight (X_end = X_1 M_1 + B_1 not ~ B_1)
        stt = torch.zeros(1, H, D, D, device=dev)
        cell = f"H{H} {T // 1024}K"
        arms = [("cp2_correct (rows + slabs = shipped)", lambda: c2.launch(out, fin3, stt, H, r0, T, n1, True, st()), None)]
        ref = None
        if a.check:
            out.copy_(out0)
            c2.launch(out, fin3, stt, H, r0, T, n1, True, st())
            torch.cuda.synchronize()
            ref = (out.clone(), stt.clone())
        for k, c in cx:
            mp = c.maps(out)
            st2 = torch.zeros(H, D, D, device=dev)
            for w in SF2X_W:
                pl = c.plan(H, r0, T, n1, w=w)
                if ref is not None:
                    for gg in (None, 7):
                        p2 = pl if gg is None else c.plan(H, r0, T, n1, grid=gg, w=w)
                        out.copy_(out0)
                        st2.zero_()
                        c.launch(p2, mp, fin3, st2, st())
                        torch.cuda.synchronize()
                        nd = int((out != ref[0]).sum())
                        check(f"sf2x {cell} cp2x_{k} w {w} grid {p2['grid']}: out and st bitwise == cp2_correct (rows + slabs)",
                              nd == 0 and torch.equal(st2, ref[1].view(H, D, D)),
                              f"{nd} bf16 differ, st max |d| {float((st2 - ref[1].view(H, D, D)).abs().max()):.3e}")
                arms.append((f"cp2x_{k} w {w} (grid {pl['grid']}, {pl['nt']} tiles + {pl['n_slab']} slabs, max {pl['max_tiles']})",
                             lambda c=c, pl=pl, mp=mp, st2=st2: c.launch(pl, mp, fin3, st2, st()), c.info(pl)))
        mb = n1 * H * 768 / 1e6
        for name, fn, info in arms:
            out.copy_(out0)
            rec = prof(fn, a.rounds, a.reps)
            rec.update(group="sf2x", cell=cell, H=H, T=T, r0=r0, n1=n1, MB=round(mb, 2), arm=name, info=info, gpu=torch.cuda.get_device_name())
            fo.write(json.dumps(rec) + "\n")
            print(f"sf2x {cell} {name:<64} b2b {rec['b2b']:6.2f} span {rec['span']:6.2f} ({mb:.1f} MB)  "
                  + " ".join(f"{n}:{d}" for n, d in rec["nodes"]), flush=True)
        del out, out0, fin3


def group_sf(a, fo):
    from kda_b200 import corr as R5
    dev = torch.device("cuda")
    st = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
    N = 4
    corr = R5.R5Corr(dev, compose=2, fused=True, il=True, fstep=1, p3=True, xh=True)       # sf:4:on:p3x's back end (arms.json)
    for H, T in ((8, 8192), (8, 16384), (8, 32768)):
        if T > a.max_t:
            continue
        L0 = 5 * round(T // 32 / N / 5)
        cu = R5.cu_of(T, N, L0)
        g = torch.Generator(device=dev).manual_seed(13)
        out = torch.randn(1, cu[-1], H, D, device=dev, generator=g).to(torch.bfloat16)
        fin3 = torch.randn(2 * N - 1, H, D, D, device=dev, generator=g).mul_(0.02)
        fin3[N:] = torch.eye(D, device=dev) * 0.5
        sbuf = torch.zeros(max(1, N - 2), H, D, D, device=dev)
        stt = torch.zeros(1, H, D, D, device=dev)
        rec = prof(lambda: corr.launch(out, fin3, sbuf, stt, H, cu, T, st()), a.rounds, a.reps)
        pl = corr.plan3(H, T, N, None, cu)
        rec.update(group="sf", cell=f"H{H} {T // 1024}K", H=H, T=T, N=N, arm=f"r5a {corr.k3} (sf:4:on:p3x back end)", tiles=pl["tiles"],
                   Pf=pl["Pf"], n_comp=pl["n_comp"], gpu=torch.cuda.get_device_name())
        fo.write(json.dumps(rec) + "\n")
        print(f"sf H{H} {T // 1024}K {rec['arm']:<44} b2b {rec['b2b']:6.2f} span {rec['span']:6.2f} tiles {pl['tiles']} Pf {pl['Pf']}  "
              + " ".join(f"{n}:{d}" for n, d in rec["nodes"]), flush=True)


def group_sfx(a, fo):
    """the sfx back end (sf_cpx.SFBackX: cp_compose2 on the SF layout + cpx s1x1 / s2x1) vs the sf:4 p3x back end (r5a fused3x_s1) on the
    same out / fin3, H8 8K / 16K / 32K; --check: rows of pieces 0 / 1 bitwise == fused3x (pieces >= 2: the TF32 compose class, max |d|)"""
    from kda_b200 import corr as R5
    from kda_b200.sf_cpx import SFBackX
    dev = torch.device("cuda")
    st = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
    N = 4
    corr = R5.R5Corr(dev, compose=2, fused=True, il=True, fstep=1, p3=True, xh=True)
    for H, T in ((8, 8192), (8, 16384), (8, 32768)):
        if T > a.max_t:
            continue
        L0 = 5 * round(T // 32 / N / 5)
        cu = R5.cu_of(T, N, L0)
        g = torch.Generator(device=dev).manual_seed(13)
        out0 = torch.randn(1, cu[-1], H, D, device=dev, generator=g).to(torch.bfloat16)
        out = out0.clone()
        fin3 = torch.randn(2 * N - 1, H, D, D, device=dev, generator=g).mul_(0.02)
        fin3[N:] = torch.eye(D, device=dev) * 0.5
        sbuf = torch.zeros(max(1, N - 2), H, D, D, device=dev)
        stt = torch.zeros(1, H, D, D, device=dev)
        cell = f"H{H} {T // 1024}K"
        arms = [(f"r5a {corr.k3} (sf:4:on:p3x back end)", lambda: corr.launch(out, fin3, sbuf, stt, H, cu, T, st()), None)]
        ref = None
        if a.check:
            out.copy_(out0)
            corr.launch(out, fin3, sbuf, stt, H, cu, T, st())
            torch.cuda.synchronize()
            ref = (out.clone(), stt.clone())
        for shape in ("s1x1", "s2x1"):
            try:
                b = SFBackX(torch, dev, H, T, N, cu, shape)
            except AssertionError as ex:
                print(f"SKIP sfx {shape}: {ex}", flush=True)
                continue
            b.fin3.copy_(fin3)
            if ref is not None:
                for gg in (None, 7):
                    if gg:
                        b.tab, b.Pc = b.cpx.plan(b.segs, b.tiles, grid=gg)
                    out.copy_(out0)
                    b.launch(out, b.fin3, None, b.st, H, cu, T, st())
                    torch.cuda.synchronize()
                    p2 = cu[2]
                    ok = torch.equal(out[0, :p2], ref[0][0, :p2]) and torch.equal(out[0, T:], ref[0][0, T:])
                    d = (out[0, p2:T].float() - ref[0][0, p2:T].float()).abs()
                    srel = float((b.st - ref[1]).double().norm() / ref[1].double().norm())
                    check(f"sfx {cell} cpx_{shape} grid {b.Pc}: rows of pieces 0 / 1 bitwise == fused3x_s1", ok,
                          f"pieces >= 2: {int((d > 0).sum())} / {d.numel()} differ, max |d| {float(d.max()):.3e}; state rel diff {srel:.2e}")
                b.tab, b.Pc = b.cpx.plan(b.segs, b.tiles)
            arms.append((f"sfx_{shape} (compose {b.prog.shape[0]} CTAs + cpx grid {b.Pc}, {b.tiles} tiles)",
                         lambda b=b: b.launch(out, b.fin3, None, b.st, H, cu, T, st()), b.info()))
        for name, fn, info in arms:
            out.copy_(out0)
            rec = prof(fn, a.rounds, a.reps)
            rec.update(group="sfx", cell=cell, H=H, T=T, N=N, arm=name, info=info, gpu=torch.cuda.get_device_name())
            fo.write(json.dumps(rec) + "\n")
            print(f"sfx {cell} {name:<56} b2b {rec['b2b']:6.2f} span {rec['span']:6.2f}  " + " ".join(f"{n}:{d}" for n, d in rec["nodes"]),
                  flush=True)
        del out, out0, fin3


def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="ph,sf2,sf")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--max-t", type=int, default=32768)
    ap.add_argument("--out", default="/dev/null")
    a = ap.parse_args()
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    fo = open(a.out, "w")
    for gname in a.groups.split(","):
        {"ph": group_ph, "sf2": group_sf2, "sf2x": group_sf2x, "sf": group_sf, "sfx": group_sfx}[gname](a, fo)
        torch.cuda.empty_cache()
    fo.close()
    print(f"CORRK PROBE done: {len(BAD)} failed checks" + (f" {BAD}" if BAD else ""), flush=True)
    sys.exit(1 if BAD else 0)


if __name__ == "__main__":
    main()
