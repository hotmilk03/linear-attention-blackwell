"""cpreuse 1-GPU proxy of the plugin's per-layer cost (no vLLM model): a 20-layer loop of e2e/vllm_kda._ours_v3 calls on one (H, T) shape,
each layer preceded by filler GPU work (bf16 matmuls ~ the rest of a Kimi TP2 layer, calibrated to --filler-ms), under three rules:
  all     plugin v3 with every reusable world kept + graphed (this change; KDA_PLUGIN_REUSE=all)
  route   the old rule: cp / sf / ph rebuilt on every layer call (KDA_PLUGIN_REUSE=route, MODE 'ours:rebuild')
  nocp    the peer's 'ours:nocp': the route arm instead of a cp / sf arm (route:<arm> of a cp2 arm, else route:k8dhs; H % 8 != 0: skipped)
  nobucket  rule 'all' with raw-lens v3 keys (MODE 'ours:nobucket'; the default 'all' uses bucketed keys, KDA_PLUGIN_BUCKET)
--churn J (mixb, MIX_SPLIT.md §10): layer call i runs T - (7 i mod J) raw tokens instead of T (raw lens change every call, the padded
bucket mostly not: J <= 64 keeps one bucket when T is a multiple of 64); compare 'all' (bucketed) with 'nobucket' (a rebuild per new
raw lens, until the LRU holds them all)
Per rule: 2 warm loops (fresh call + graph capture), then --reps timed loops (synchronised wall clock).  Reports, per rule:
  loop_ms     wall time of 20 (filler + call) layers;  over_ms = loop_ms - filler-only loop (the call's marginal cost per 20 layers)
  host_us     median host time of one _ours_v3 call (perf_counter around it, no sync: includes any GPU->CPU sync inside the call)
  fresh_us    host time of a call that builds its object with the GPU idle (rule route only: the construction itself)
  gpu_us      GPU time of one call alone (CUDA graph of the whole plugin call when it is graphable, else events around 20 eager calls)
  python e2e/plugin_host.py --cells 16:8192,16:16384,8:16384,4:8192,16:2048 --cache stage/kda_b200_cache.tgz --out ph.jsonl     (B200)
  CUTE_DSL_ARCH=sm_100a python e2e/plugin_host.py --dry ...      (flow smoke on an RTX 5090; numbers meaningless)"""
import argparse
import json
import os
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import torch  # noqa: E402

LAYERS = 20


def vllm_like(H, T, seed):
    g_ = torch.Generator(device="cuda").manual_seed(1000 + seed)
    D = 128
    big = torch.randn(1, T, 3 * H * D + H, device="cuda", generator=g_).bfloat16()
    q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
    beta = big[..., 3 * H * D:]
    graw = torch.randn(1, T, H, D, device="cuda", generator=g_).bfloat16()
    A = torch.log(torch.linspace(1, 16, H, device="cuda"))
    dt = torch.linspace(-4, 1, H * D, device="cuda")
    st = 0.1 * torch.randn(1, H, D, D, device="cuda", generator=g_)
    return q, k, v, graw, beta, A, dt, st


def nocp_spec(spec):
    from kda_b200 import arms as AR
    if spec is None or AR.arm(spec)["world"] == "route":
        return spec
    if spec.startswith("cp:") and "_" in spec:
        r = "route:" + spec[3:].split("_", 1)[1]
        if r in AR.ARMS:
            return r
    return "route:k8dhs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="16:8192,16:16384,8:16384,4:8192,16:2048")
    ap.add_argument("--rules", default="all,route,nocp")
    ap.add_argument("--churn", type=int, default=0, help="J > 0: layer call i gets T - (7 i mod J) raw tokens (bucketed-key churn)")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--filler-ms", type=float, default=2.4, help="GPU work per layer besides the KDA op (Kimi TP2 8K: ~2.4 ms)")
    ap.add_argument("--cache", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    for c in a.cache.split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    if a.dry:
        from triton.runtime import driver
        cap = tuple(torch.cuda.get_device_capability())
        driver.active.get_device_capability = lambda d=None, _c=cap: _c
        jit.spoof_b200()
    jit.install_hook("check" if a.dry else "run")
    import vllm_kda as VK
    import pack_inputs as PK
    from kda_b200 import arms as AR
    VK.MODE = "ours"
    orig_pr = PK.padded_route
    NOCP = [False]

    def pr(lens, H, pad=64):
        plens, spec = orig_pr(lens, H, pad)
        if not NOCP[0]:
            return plens, spec
        from ops import resolve_spec
        return plens, nocp_spec(spec or AR.route_batch(list(plens), H, True) or resolve_spec(list(plens), H))
    PK.padded_route = pr
    x = torch.randn(4096, 4096, device="cuda").bfloat16()
    y = torch.randn(4096, 4096, device="cuda").bfloat16()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        x @ y
    e1.record()
    torch.cuda.synchronize()
    mm_ms = e0.elapsed_time(e1) / 20
    nmm = max(1, round(a.filler_ms / mm_ms))

    def filler():
        for _ in range(nmm):
            x @ y

    def loop(X, call, order):
        for i in range(LAYERS):
            filler()
            call(X[order[i]])
    fo = open(a.out, "a") if a.out else None
    for cell in a.cells.split(","):
        H, T = (int(v) for v in cell.split(":"))
        spec = AR.route_of(H, T)
        if a.churn:                    # raw lengths cycling inside the bucket of T: one X per distinct raw length
            Ts = sorted({T - (7 * i) % a.churn for i in range(LAYERS)})
            X = [vllm_like(H, t, i) for i, t in enumerate(Ts)]
            order = [Ts.index(T - (7 * i) % a.churn) for i in range(LAYERS)]
        else:
            X = [vllm_like(H, T, i) for i in range(2)]
            order = [i % 2 for i in range(LAYERS)]
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(3):
            for i in range(LAYERS):
                filler()
            torch.cuda.synchronize()
        fill = []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for i in range(LAYERS):
                filler()
            torch.cuda.synchronize()
            fill.append((time.perf_counter() - t) * 1e3)
        fill_ms = statistics.median(fill)
        for rule in a.rules.split(","):
            if rule == "nocp" and (H % 8 or nocp_spec(spec) == spec):
                continue
            NOCP[0] = rule == "nocp"
            r_ = "route" if rule == "route" else "all"
            bk = False if rule == "nobucket" else None
            host = []

            def call(Xi, _r=r_, _b=bk):
                q, k, v, graw, beta, A, dt, st = Xi
                t0 = time.perf_counter()
                with torch.inference_mode():
                    VK._ours_v3(q, k, v, None, beta, A, dt, st, [q.shape[1]], (graw, A, dt), VK.PAD, _r, bucket=_b)
                host.append((time.perf_counter() - t0) * 1e6)
            VK.reset()
            rec = dict(H=H, T=T, spec=spec, rule=rule, filler_ms=round(fill_ms, 3), nmm=nmm)
            try:
                if rule == "route":                        # one build with the GPU idle: the construction's own host time
                    torch.cuda.synchronize()
                    host.clear()
                    call(X[0])
                    torch.cuda.synchronize()
                    rec["fresh_us"] = round(host[0], 1)
                fr0 = sum(v_ for k_, v_ in VK.STATS.items() if k_.startswith("fresh_"))
                for _ in range(2):
                    loop(X, call, order)
                    torch.cuda.synchronize()
                host.clear()
                ms = []
                for _ in range(a.reps):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    loop(X, call, order)
                    torch.cuda.synchronize()
                    ms.append((time.perf_counter() - t) * 1e3)
                rec.update(loop_ms=round(statistics.median(ms), 3), over_ms=round(statistics.median(ms) - fill_ms, 3),
                           host_us=round(statistics.median(host), 1), host_p90_us=round(sorted(host)[int(0.9 * len(host))], 1),
                           path=VK.STATS.get("path"), errors=VK.STATS["errors"][-2:], churn=a.churn, raw_lens=len(X),
                           fresh=sum(v_ for k_, v_ in VK.STATS.items() if k_.startswith("fresh_")) - fr0)
                torch.cuda.synchronize()                    # the call alone: 20 back-to-back calls, no filler
                e0.record()
                for i in range(LAYERS):
                    call(X[order[i]])
                e1.record()
                torch.cuda.synchronize()
                rec["alone_us"] = round(e0.elapsed_time(e1) * 1e3 / LAYERS, 1)
            except Exception as ex:  # noqa: BLE001
                rec["error"] = f"{type(ex).__name__}: {ex}"[:300]
            print(json.dumps(rec), flush=True)
            if fo:
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
        VK.reset()
        for F in jit.loaded_forks():
            AR.reset_row(F)


if __name__ == "__main__":
    main()
