"""FASTB op bench + arm-suffix check (the FASTB stage of the 0c box, results/fair0/PREREG_FAIR0.md; ksc/plan/e2e/SPG.md section 3.1).

  python tests/fastb_bench.py [--out PREFIX] [--cells 'H32 8192,...'] [--reps 20] [--rounds 6]

1. arm: e2e/vllm_kda.py's arm suffix ($0, no GPU kernel): VK.MODE = 'ours:pdall~fb1' -> VK.MODE 'ours:pdall', VK.ARM the full name,
   pack_inputs.FASTB True; '~fb0' -> False; a plain mode -> KDA_PLUGIN_FASTB; a bad suffix raises; the per-launch counter
   (STATS pack_fb0 / pack_fb1) follows the switch.
   --dry (CUTE_DSL_ARCH=sm_100a, any GPU with vLLM 0.33): the arms through VK.patched on a spoofed B200 -- '~fb1' / '~fb0' packs bitwise
   the plain arm's, the per-arm counters right (no bench).
2. bench: GPU us per launch of the plugin's two pack kernels with FASTB 0 vs 1 at the Kimi-Linear TP1 shapes (H32 8K / 16K / mixu8k /
   2K, H16 8K): _pack (P + D off: the remap pack of vLLM-conv'd rows) and _pack_conv2 (P + D on, the plugin's default tile
   KDA_PLUGIN_PD_CFG).  Each number = `reps` launches captured in one CUDA graph, replayed; FASTB 0 / 1 alternate (ABBA) over `rounds`
   rounds, median per variant.  Outputs of FASTB 1 bitwise == FASTB 0 per cell (random gates: no NaN).
Prints one JSON row per cell and 'FASTBBENCH <ok>/<n> d_pack_conv_us ... d_pack_us ...'; exit 1 on any failure."""
import argparse
import json
import os
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "e2e"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402

import pd_conv as PC  # noqa: E402  (make / pre / conv_meta / vllm_conv / conv_args / beq / Res)

CELLS = [("H32 8192", [8192], 32), ("H32 16384", [16384], 32), ("H32 mixu8k", [3000, 2048, 1200, 900, 600, 300, 100, 44], 32),
         ("H32 2048", [2048], 32), ("H16 8192", [8192], 16)]


def check_arm(R):
    import pack_inputs as PK
    import vllm_kda as VK
    env = os.environ.get("KDA_PLUGIN_FASTB", "0") == "1"
    VK.MODE = "ours:pdall~fb1"
    R.check("arm '~fb1': MODE base, ARM full, FASTB on", VK.MODE == "ours:pdall" and VK.ARM == "ours:pdall~fb1" and PK.FASTB is True,
            (VK.MODE, VK.ARM, PK.FASTB))
    VK.MODE = "ours~fb0"
    R.check("arm '~fb0': FASTB off", VK.MODE == "ours" and PK.FASTB is False, (VK.MODE, PK.FASTB))
    VK.MODE = "ours"
    R.check("plain arm: FASTB = KDA_PLUGIN_FASTB", VK.MODE == "ours" and VK.ARM == "ours" and PK.FASTB is env, (PK.FASTB, env))
    try:
        VK.MODE = "ours~fb1~fb0"
        bad = False
    except AssertionError:
        bad = True
    R.check("arm: two FASTB suffixes raise", bad)
    VK.MODE = "fi:cudnn@lb~sp"
    R.check("arm: other suffixes pass through ('~sp' stays in MODE), FASTB = env", VK.MODE == "fi:cudnn@lb~sp" and PK.FASTB is env,
            (VK.MODE, PK.FASTB))
    VK.MODE = "fi:cudnn@lb~sp~fb1"
    R.check("arm: '~sp~fb1' -> MODE '...~sp', FASTB on", VK.MODE == "fi:cudnn@lb~sp" and PK.FASTB is True, (VK.MODE, PK.FASTB))
    VK.MODE = "vllm"
    VK._pk_hook()
    c0 = dict(VK.STATS)
    VK.MODE = "ours~fb1"
    a = PK._fastb(None, True, PK.LB, 128, 512), PK._fastb(None, False, PK.LB)
    VK.MODE = "ours~fb0"
    b = PK._fastb(None, True, PK.LB, 128, 512)
    d1 = VK.STATS.get("pack_fb1", 0) - c0.get("pack_fb1", 0)
    d0 = VK.STATS.get("pack_fb0", 0) - c0.get("pack_fb0", 0)
    R.check("arm: launch switch + counters follow (fb1 1, fb0 1; no-remap launches uncounted)", a == (True, False) and b is False
            and d1 == 1 and d0 == 1, (a, b, d1, d0))
    VK.MODE = "vllm"


def dry(R):
    """CUTE_DSL_ARCH=sm_100a ... --dry: the arms through VK.patched on a spoofed B200 (CuTe kernels are no-ops; the Triton packs run for
    real): every pack / pack_conv output of 'ours:pdall~fb1' / '~fb0' bitwise == 'ours:pdall', 'ours~fb1' == 'ours', and the per-arm
    counters: pack_fb1 > 0 and pack_fb0 == 0 on '~fb1' arms, pack_fb1 == 0 on the others (KDA_PLUGIN_FASTB=0)"""
    import vllm_kda as VK
    import pack_inputs as PK
    import vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn as KM
    VK.install()
    from vllm.models.kimi_k3.nvidia.ops.third_party import kda as _KO  # noqa: F401  the split's op module
    PC.spoof_setup()
    rec_ = []
    p0, pc0 = PK.pack, PK.pack_conv

    def wpack(mp, *a_, **k_):
        p0(mp, *a_, **k_)
        rec_.append([x.clone() for x in a_[7]])

    def wpc(blk, q, k, v, g, beta, A, dt, out, conv, **k_):
        pc0(blk, q, k, v, g, beta, A, dt, out, conv, **k_)
        if k_.get("rows", True):
            rec_.append([x.clone() for x in out])
    r20 = getattr(PK, "run2", None)

    def wrun2(P, *a_, **k_):                 # KDA_PLUGIN_LEAN=1: the plugin's pack launch (its routed call's 5 buffers = pack's out)
        r20(P, *a_, **k_)
        rec_.append([x.clone() for x in P["own"][:5]])
    PK.pack, PK.pack_conv = wpack, wpc
    if r20 is not None:
        PK.run2 = wrun2
    env = os.environ.get("KDA_PLUGIN_FASTB", "0") == "1"
    arms = ("ours:pdall", "ours:pdall~fb1", "ours:pdall~fb0", "ours", "ours~fb1", "ours:pdall~fb1")
    for i, (name, lens, H, init) in enumerate([("H32 B1 8192", [8192], 32, "all"), ("H16 B1 2000", [2000], 16, "none"),
                                                ("H32 mixu8k", [3000, 2048, 1200, 900, 600, 300, 100, 44], 32, "none"),
                                                ("H32 split 16 decodes + 2040", [1] * 16 + [2040], 32, "all")]):
        X = PC.make(lens, H, 900 + i, init=init)
        q, k, v = PC.pre(X)
        h0 = 0.1 * torch.randn(X.B, H, PC.D, PC.D, device="cuda")
        VK.reset()
        got = []
        for arm in arms:
            del rec_[:]
            c0 = {kk: VK.STATS.get(kk, 0) for kk in ("pack_fb0", "pack_fb1")}
            VK.MODE = arm
            cache = X.cache.clone()
            with torch.inference_mode():
                if VK.MODE == "ours:pdall":
                    ctx = VK._PD(KM, X.proj[:, :3 * X.P], X.P, H, X.W2, PC.csv_of(X, cache), X.hinit, X.cidx, X.qsl, None)
                    VK.patched(q, k, v, X.graw, X.beta, X.A, X.dt, initial_state=h0.clone(), output_final_state=True,
                               use_qk_l2norm_in_kernel=True, cu_seqlens=X.qsl, _pd=ctx)
                else:
                    qr, kr, vr = PC.vllm_conv(X, cache)
                    VK.patched(qr, kr, vr, X.graw, X.beta, X.A, X.dt, initial_state=h0.clone(), output_final_state=True,
                               use_qk_l2norm_in_kernel=True, cu_seqlens=X.qsl)
            torch.cuda.synchronize()
            d = {kk: VK.STATS.get(kk, 0) - c0[kk] for kk in c0}
            got.append((arm, [list(r) for r in rec_], d, cache))
        VK.MODE = "vllm"
        by = {}
        for arm, recs, d, cache in got:
            fb = arm.endswith("~fb1") or (env and "~" not in arm)
            cnt_ok = (d["pack_fb1"] > 0 and d["pack_fb0"] == 0) if fb else (d["pack_fb1"] == 0 and d["pack_fb0"] > 0)
            R.check(f"dry {name} {arm}: counters (pack_fb0 / pack_fb1 {d['pack_fb0']} / {d['pack_fb1']})", cnt_ok and len(recs) > 0, d)
            base = arm.partition("~")[0]
            if base not in by:
                by[base] = (arm, recs, cache)
            else:
                a0, r0, c0_ = by[base]
                same = len(r0) == len(recs) and all(PC.beq(x, y) for ra, rb in zip(r0, recs) for x, y in zip(ra, rb)) \
                    and PC.beq(c0_, cache)
                R.check(f"dry {name}: {arm} packs + conv cache bitwise == {a0}", same, f"{len(r0)} / {len(recs)} launches")
    R.check("dry: no plugin errors", not VK.STATS["errors"], VK.STATS["errors"][:3])
    PK.pack, PK.pack_conv = p0, pc0
    if r20 is not None:
        PK.run2 = r20


def bench(R, a):
    import pack_inputs as PK
    import vllm_kda as VK
    cfg = tuple(VK.PD_CFG)
    ev = lambda: torch.cuda.Event(enable_timing=True)   # noqa: E731

    def graph_of(fn):
        fn()
        torch.cuda.synchronize()
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            fn()
        torch.cuda.current_stream().wait_stream(s_)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(a.reps):
                fn()
        torch.cuda.synchronize()
        return gr

    def t_us(gr):
        e0, e1 = ev(), ev()
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1e3 / a.reps

    if a.cells == "proxy":      # L2-resident small cells: on a 5090 compute-bound like the B200's DRAM-rich regime (tests/pd_conv.py)
        cells = [("H32 512 (L2)", [512], 32), ("H32 1024 (L2)", [1024], 32), ("H32 B4 [256, 200, 40, 24] (L2)", [256, 200, 40, 24], 32),
                 ("H16 1024 (L2)", [1024], 16)]
    else:
        cells = CELLS if not a.cells else [c for c in CELLS if c[0] in a.cells.split(",")]
    tot = {"pack": [0.0, 0.0], "pack_conv": [0.0, 0.0]}
    rows = []
    for name, lens, H in cells:
        X = PC.make(lens, H, 1, init="all")
        dev = X.proj.device
        meta = PC.conv_meta(lens)
        q, k, v = PC.pre(X)
        qr, kr, vr = PC.vllm_conv(X, X.cache.clone(), meta)
        plens = [-(-n // 64) * 64 for n in lens]
        _, mp, _, _ = PK.layout(lens, 64, dev, plens=plens)
        Tp = sum(plens)
        blk = PK.to_dev(PK.conv_blocks(lens, plens, cfg[0]), dev)
        outs = {}
        graphs = {}
        for fb in (0, 1):
            o1 = [torch.empty(1, Tp, H, PC.D, dtype=PC.BF, device=dev) for _ in range(4)] + [torch.empty(1, Tp, H, dtype=PC.BF, device=dev)]
            o2 = [torch.empty_like(x) for x in o1]
            c2 = X.cache.clone()
            PK.pack(mp, qr, kr, vr, X.graw, X.beta, X.A, X.dt, o1, remap=True, fastb=bool(fb))
            PK.pack_conv(blk, q, k, v, X.graw, X.beta, X.A, X.dt, o2, PC.conv_args(X, c2), remap=True, cfg=cfg, fastb=bool(fb))
            torch.cuda.synchronize()
            outs[fb] = (o1, o2, c2)
            cb = X.cache.clone()
            graphs[("pack", fb)] = graph_of(lambda fb=fb, o1=o1: PK.pack(mp, qr, kr, vr, X.graw, X.beta, X.A, X.dt, o1, remap=True,
                                                                         fastb=bool(fb)))
            graphs[("pack_conv", fb)] = graph_of(lambda fb=fb, o2=o2, cb=cb: PK.pack_conv(blk, q, k, v, X.graw, X.beta, X.A, X.dt, o2,
                                                                                          PC.conv_args(X, cb), remap=True, cfg=cfg,
                                                                                          fastb=bool(fb)))
        same = all(PC.beq(x, y) for x, y in zip(outs[0][0], outs[1][0])) and all(PC.beq(x, y) for x, y in zip(outs[0][1], outs[1][1])) \
            and PC.beq(outs[0][2], outs[1][2])
        R.check(f"bench {name}: FASTB 1 outputs bitwise == FASTB 0 (pack, pack_conv, conv cache)", same)
        res = {kk: [] for kk in graphs}
        for r in range(a.rounds):
            for kern in ("pack", "pack_conv"):
                for fb in ((0, 1) if r % 2 == 0 else (1, 0)):
                    res[(kern, fb)].append(t_us(graphs[(kern, fb)]))
        row = dict(cell=name, gpu=torch.cuda.get_device_name(), T=X.T, H=H, cfg=list(cfg), reps=a.reps, rounds=a.rounds)
        for kern in ("pack", "pack_conv"):
            m0, m1 = statistics.median(res[(kern, 0)]), statistics.median(res[(kern, 1)])
            row[f"{kern}_us_fb0"], row[f"{kern}_us_fb1"] = round(m0, 2), round(m1, 2)
            row[f"{kern}_d_us"], row[f"{kern}_ratio"] = round(m1 - m0, 2), round(m1 / m0, 4)
            row[f"{kern}_spread_us"] = [round(max(res[(kern, f)]) - min(res[(kern, f)]), 2) for f in (0, 1)]
            if name in ("H32 8192", "H32 16384") or "(L2)" in name:
                tot[kern][0] += m0
                tot[kern][1] += m1
        for gr in graphs.values():
            gr.reset()
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--cells", default="")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--dry", action="store_true", help="the arms through VK.patched on a spoofed B200 (CUTE_DSL_ARCH=sm_100a); no bench")
    a = ap.parse_args()
    R = PC.Res()
    check_arm(R)
    if a.dry:
        dry(R)
    rows, tot = ([], None) if (a.no_bench or a.dry) else bench(R, a)
    ok = len(R.rows) - R.bad
    tail = ""
    if tot:
        tail = "  " + "  ".join(f"d_{k}_us(8K+16K | L2 cells) {v[1] - v[0]:+.2f} ({v[1] / v[0]:.4f})" for k, v in tot.items() if v[0])
    print(f"FASTBBENCH {ok}/{len(R.rows)}{tail}", flush=True)
    if a.out:
        with open(a.out + ".jsonl", "w") as f:
            for r_ in rows:
                f.write(json.dumps(r_) + "\n")
            for c in R.rows:
                f.write(json.dumps(c) + "\n")
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
