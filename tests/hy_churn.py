"""HY lifetime on real kernels (ksc/plan/unify/HY_LIFETIME.md section 3.4; the U3 box's HY phase, e2e/remote_u3.sh): a churn loop of
short-lived call objects plus the host cost of the HY wrapper per eager call.
  churn     STEPS steps; step i builds a call object of cell i % 3 at the next length of that cell's list (B = 1, spec forced: the routed
            WS hybrid x5rnq1_w3 at H48 and the two PH + cpx H4 routes -- every kernel is one of the U3 box cache's: the CuTe kernel key
            depends on the arm and H, not on T), runs it eagerly (every GRAPH_EVERY-th step also a CUDA graph capture + 2 replays), then
            drops it -- with --release kda_b200.release(c) first.  Each new (arm, T) makes a new hybrid plan + workspace in forward.HY; the
            length lists cycle, so shapes come back.  Every REC steps: torch.cuda.memory_allocated(), the bytes reachable from HY
            (tests/mix_split.hy_bytes), the HY dict sizes and kda_b200.api.hy_stats().  Verdict (release on): allocated and HY bytes
            flat over the whole run (max - min over every record <= FLAT_MIB, a few H48 workspaces) and no registry error; the control
            (KDA_HY_CACHE=0, no release) grows while new shapes come (the first 36 steps: 3 cells x 12 lengths), then plateaus.
  overhead  per cell one call object: N eager calls with the wrapper (F._launch_forward), with the original (its __wrapped__), with the
            wrapper again; host us per call = the median of perf_counter around each call (no sync inside; the launch queue never fills
            at these counts); and the GPU-inclusive us per call over the block (synchronised).
  python tests/hy_churn.py [--release] [--steps 120] [--graph-every 6] [--rec 10] [--overhead 100] [--cache a.tgz] [--dry] --out f.jsonl
  (--dry: spoofed B200 on an RTX 5090, CuTe kernels no-ops, the cache installed into a fresh JIT dir: every kernel must be a hit)
Prints one line per record and 'HY CHURN <verdict>'; exit 1 on an error or (release on) a non-flat loop."""
import argparse
import gc
import json
import os
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests")]
import torch  # noqa: E402

CELLS = [("route:x5rnq1_w3", 48, [8192 - 256 * i for i in range(12)]),                                 # routes_old H48 8K arm
         ("ph:4:0:2:0:il|base=route:x5rnq1_w3,back=cp2x", 4, [2048 + 128 * i for i in range(-5, 7)]),  # H4 2K route (granule 128)
         ("ph:6u:1:4:1:il|base=route:x5mnq1_w2,back=cp2x", 4, [4096 + 64 * i for i in range(-6, 6)])]   # H4 4K route (granule 64)
FLAT_MIB = 64.0


def mib(x):
    return round(x / 2 ** 20, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--graph-every", type=int, default=6)
    ap.add_argument("--rec", type=int, default=10)
    ap.add_argument("--overhead", type=int, default=100, help="eager calls per block (0: skip the overhead part)")
    ap.add_argument("--cache", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--deadline", type=float, default=None, help="epoch s: stop the churn early (records so far stay valid)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    for c in a.cache.split(","):
        if c:
            print("cache", json.dumps(jit.cache_install(c))[:300], flush=True)
    if a.dry:
        jit.spoof_b200()
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    jit.install_hook("check" if a.dry else "run")
    import inputs as IN
    import kda_b200
    from kda_b200 import api, hylife
    from mix_split import hy_bytes, hy_sizes
    out = open(a.out, "w") if a.out else None

    def emit(rec):
        print(json.dumps(rec), flush=True)
        if out:
            out.write(json.dumps(rec) + "\n")
            out.flush()

    emit(dict(kind="meta", release=a.release, cap_env=os.environ.get(hylife.ENV), steps=a.steps, graph_every=a.graph_every, dry=a.dry,
              gpu=torch.cuda.get_device_name(), torch=torch.__version__, cells=[c[:2] for c in CELLS]))
    miss0 = len([e for e in jit.CACHE_EV if not e["hit"]])
    recs, err = [], None
    t0 = time.time()
    try:
        for i in range(a.steps):
            if a.deadline and time.time() > a.deadline:
                emit(dict(kind="deadline", step=i))
                break
            spec, H, Ts = CELLS[i % len(CELLS)]
            T = Ts[(i // len(CELLS)) % len(Ts)]
            (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_inputs(T, H, True)
            c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, st0, spec=spec)
            c()
            if a.graph_every and i % a.graph_every == a.graph_every - 1:
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=S):
                    c()
                gr.replay()
                gr.replay()
                torch.cuda.synchronize()
                del gr
            torch.cuda.synchronize()
            if a.release:
                kda_b200.release(c)
            del c, q, k, v, g, beta, A_log, dt, cu, st0
            gc.collect()
            if i % a.rec == a.rec - 1 or i == a.steps - 1:
                torch.cuda.synchronize()
                st = api.hy_stats()
                r = dict(kind="rec", step=i + 1, alloc_mib=mib(torch.cuda.memory_allocated()), hy_mib=mib(hy_bytes(jit)),
                         sizes=hy_sizes(jit), hy={k_: {x: v_[x] for x in ("cap", "managed", "referenced", "owners", "per_plan",
                                                                        "evicted", "released", "errors")} for k_, v_ in st.items() if v_},
                         s=round(time.time() - t0, 1))
                recs.append(r)
                emit(r)
    except Exception as ex:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        err = f"{type(ex).__name__}: {ex}"[:300]
    misses = len([e for e in jit.CACHE_EV if not e["hit"]]) - miss0
    half = [r for r in recs if r["step"] > a.steps // 2] or recs
    span = lambda key, rs=None: (max(r[key] for r in (rs or recs)) - min(r[key] for r in (rs or recs))) if (rs or recs) else None   # noqa: E731
    herr = [e for r in recs[-1:] for v_ in r["hy"].values() for e in v_["errors"]]
    flat = bool(recs) and span("alloc_mib") <= FLAT_MIB and span("hy_mib") <= FLAT_MIB
    v = dict(kind="churn", release=a.release, steps_done=recs[-1]["step"] if recs else 0, error=err, compile_misses=misses,
             first=recs[0] if recs else None, last=recs[-1] if recs else None, span_alloc_mib=span("alloc_mib"), span_hy_mib=span("hy_mib"),
             span2_alloc_mib=span("alloc_mib", half), span2_hy_mib=span("hy_mib", half), hy_errors=herr, flat=bool(flat))
    emit(v)
    # host cost of the wrapper per eager call (one live call object per cell, warmed)
    oh = {}
    if a.overhead and err is None:
        for spec, H, Ts in CELLS:
            T = Ts[0] if spec.startswith("route") else (2048 if "4:0:2" in spec else 4096)
            (q, k, v_, g, beta, A_log, dt, cu), st0 = IN.make_inputs(T, H, True)
            c = kda_b200.make_call(q, k, v_, g, beta, A_log, dt, st0, spec=spec)
            for _ in range(5):
                c()
            torch.cuda.synchronize()
            F = c.F
            wrapped = F._launch_forward
            res = {}
            try:
                for tag in ("wrapped", "orig", "wrapped2"):
                    F._launch_forward = wrapped if tag != "orig" else wrapped.__wrapped__
                    for _ in range(10):
                        c()
                    torch.cuda.synchronize()
                    hs = []
                    t1 = time.perf_counter()
                    for _ in range(a.overhead):
                        h0 = time.perf_counter()
                        c()
                        hs.append(time.perf_counter() - h0)
                    torch.cuda.synchronize()
                    res[tag] = dict(host_us=round(statistics.median(hs) * 1e6, 1),
                                    wall_us=round((time.perf_counter() - t1) / a.overhead * 1e6, 1))
            finally:
                F._launch_forward = wrapped
            kda_b200.release(c)
            del c
            gc.collect()
            oh[f"H{H} T{T} {spec}"] = res
            emit(dict(kind="overhead", cell=f"H{H} T{T}", spec=spec, **res,
                      host_delta_us=round(statistics.mean([res["wrapped"]["host_us"], res["wrapped2"]["host_us"]]) - res["orig"]["host_us"], 1)))
    ok = err is None and (misses == 0 or not a.dry) and not herr and (flat or not a.release)
    print(f"HY CHURN {'PASS' if ok else 'FAIL'}: release {a.release}, {v['steps_done']} steps, alloc {v['first'] and v['first']['alloc_mib']} -> "
          f"{v['last'] and v['last']['alloc_mib']} MiB (span {v['span_alloc_mib']}), HY {v['first'] and v['first']['hy_mib']} -> "
          f"{v['last'] and v['last']['hy_mib']} MiB (span {v['span_hy_mib']}; flat <= {FLAT_MIB}: {flat}), compile misses {misses}, "
          f"error {err}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
