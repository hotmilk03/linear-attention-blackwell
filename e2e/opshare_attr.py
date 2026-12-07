"""opshare: attribute the GPU time of one profiled vLLM prefill step to model classes (pure Python: no torch, runs anywhere).

Input: a torch.profiler (Kineto) chrome trace of one llm.generate call made while e2e/opshare.py's module hooks were active.  The hooks
open record_function ranges (cat user_annotation) named RANGES around the decoder layers' submodules; the linear-attention op itself gets
its own range (the prefill function vLLM calls: KDA chunk_kda_with_fused_gate / ours' plugin, GDN ChunkGatedDeltaRule / FlashInfer / FLA).

Attribution: every GPU activity (kernel, memcpy, memset) -> its launch (cuda_runtime / cuda_driver event with the same correlation id; a
CUDA-graph replay's kernels carry the cudaGraphLaunch's id) -> the innermost opshare range open on the launching CPU thread at the launch
time -> its class.  Kernels whose name is a collective (COMM_RE) go to 'comm' whatever range launched them (TP all-reduce inside o_proj /
MoE); the range they came from is kept in comm_from.

Classes:
  la_op        the linear-attention op: the chunked recurrence and its prep / copies (ours: plugin pack + graph replay + gather)
  la_rest      the rest of the linear-attention module's forward: projections, conv1d, gate / beta, state gather / scatter, out norm, o_proj
  attn         the full-attention module (MLA / gated attention: projections, rope, attention kernel, o_proj)
  ffn          the MoE / dense MLP module (router, experts, shared expert)
  comm         collectives (TP > 1)
  layer_other  inside a decoder layer, outside its submodules (input / post-attention norms, residual adds)
  model_other  inside the decoder stack's forward, outside the layers (embedding, final norm)
  outside      launched outside the model forward (logits / lm_head, sampler, input preparation, the engine)
Times are sums of activity durations; busy = the union of the activity intervals on the device; idle = wall - busy."""
import gzip
import json
import re

RANGES = {"opshare::la_op": "la_op", "opshare::la_mod": "la_rest", "opshare::attn": "attn", "opshare::ffn": "ffn",
          "opshare::layer": "layer_other", "opshare::model": "model_other"}
CLASSES = ("la_op", "la_rest", "attn", "ffn", "comm", "layer_other", "model_other", "outside")
GEN = "opshare::generate"
COMM_RE = re.compile(r"(?i)nccl|all_?reduce|allreduce|all_?gather|allgather|reduce_?scatter|reducescatter|cross_device_reduce|multimem|"
                     r"lamport|custom_?ar_")
# name families of the linear-attention op's kernels (the cross-check of the range attribution; not used to attribute)
OP_RE = re.compile(r"(?i)kda|gated_?delta|delta_?rule|chunk_(?:fwd|local|scaled|gated|kda|o|h)|solve_tril|recompute_w_u|wy_fast|"
                   r"merge_16x16|fwd_kernel_[oh]|l2norm|persistent|cumsum|gdn(?!_gating)")
GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
LAUNCH_CATS = ("cuda_runtime", "cuda_driver")


def load(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def _union(iv):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def short(name, n=90):
    name = re.sub(r"\s+", " ", name)
    return name if len(name) <= n else name[: n - 3] + "..."


def attribute(trace, top=8):
    """-> dict with per-class ms, counts, busy / wall, range counts, top kernels per class, the name-family cross-check, and `rows`
    (one per GPU activity: [name, dur_us, class, stream, launch_range])"""
    ev = trace["traceEvents"] if isinstance(trace, dict) else trace
    ann = {}                     # (pid, tid) -> list of (ts, end, class)
    gen = []
    launch = {}                  # correlation -> (pid, tid, ts)
    gpu = []
    rcount = {}
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat == "user_annotation":
            nm = e.get("name", "")
            if nm in RANGES:
                ann.setdefault((e["pid"], e["tid"]), []).append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), RANGES[nm]))
                rcount[nm] = rcount.get(nm, 0) + 1
            elif nm == GEN:
                gen.append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))))
        elif cat in LAUNCH_CATS:
            c = (e.get("args") or {}).get("correlation")
            if c is not None:
                launch[c] = (e["pid"], e["tid"], float(e["ts"]))
        elif cat in GPU_CATS:
            gpu.append(e)
    for k in ann:
        ann[k].sort()
    if gen:
        g0, g1 = min(s for s, _ in gen), max(t for _, t in gen)
        gpu = [e for e in gpu if float(e["ts"]) >= g0 - 1.0 and float(e["ts"]) <= g1 + 2e5]    # kernels launched in the call finish after it
    devs = {}
    for e in gpu:
        devs[e.get("pid")] = devs.get(e.get("pid"), 0) + 1
    dev = max(devs, key=devs.get) if devs else None
    gpu = [e for e in gpu if e.get("pid") == dev]

    def innermost(key, ts):
        best = None
        for s, t, c in ann.get(key, ()):
            if s > ts:
                break
            if t >= ts and (best is None or s >= best[0]):
                best = (s, c)
        return best[1] if best else "outside"

    ms = {c: 0.0 for c in CLASSES}
    cnt = {c: 0 for c in CLASSES}
    names = {c: {} for c in CLASSES}
    comm_from = {}
    nolaunch = 0
    rows = []
    iv = []
    op_name_ms = 0.0
    xr = {"range_only": {}, "name_only": {}}
    for e in gpu:
        d = float(e.get("dur", 0))
        ts = float(e["ts"])
        iv.append((ts, ts + d))
        nm = e.get("name", "")
        a = e.get("args") or {}
        L = launch.get(a.get("correlation"))
        if L is None:
            nolaunch += 1
            rc = "outside"
        else:
            rc = innermost((L[0], L[1]), L[2])
        c = rc
        if e.get("cat") == "kernel" and COMM_RE.search(nm):
            c = "comm"
            comm_from[rc] = comm_from.get(rc, 0.0) + d / 1e3
        ms[c] += d / 1e3
        cnt[c] += 1
        sn = short(nm) if e.get("cat") == "kernel" else e.get("cat")
        x = names[c].setdefault(sn, [0.0, 0])
        x[0] += d / 1e3
        x[1] += 1
        is_op_name = e.get("cat") == "kernel" and bool(OP_RE.search(nm))
        if is_op_name:
            op_name_ms += d / 1e3
        if is_op_name != (c == "la_op"):
            side = "name_only" if is_op_name else "range_only"
            y = xr[side].setdefault(sn, [0.0, 0])
            y[0] += d / 1e3
            y[1] += 1
        rows.append([sn, round(d, 2), c, a.get("stream"), rc])
    busy = _union(iv) / 1e3
    cpu = {}                                   # host time inside each range class (union per thread: nested same-class ranges once)
    for key, lst in ann.items():
        for c in set(x[2] for x in lst):
            cpu[c] = cpu.get(c, 0.0) + _union([(s, t) for s, t, cc in lst if cc == c]) / 1e3
    wall = (max(t for _, t in gen) - min(s for s, _ in gen)) / 1e3 if gen else None
    span = (max(t for _, t in iv) - min(s for s, _ in iv)) / 1e3 if iv else 0.0
    out = dict(device=dev, n_gpu=len(gpu), n_nolaunch=nolaunch, wall_ms=round(wall, 3) if wall else None, gpu_span_ms=round(span, 3),
               busy_ms=round(busy, 3), sum_ms=round(sum(ms.values()), 3), ms={c: round(v, 3) for c, v in ms.items()}, count=cnt,
               ranges=rcount, cpu_ms={k: round(v, 3) for k, v in cpu.items()}, comm_from={k: round(v, 3) for k, v in comm_from.items()},
               top={c: [[n, round(v[0], 3), v[1]] for n, v in sorted(names[c].items(), key=lambda kv: -kv[1][0])[:top]] for c in CLASSES},
               xcheck=dict(op_by_range_ms=round(ms["la_op"], 3), op_by_name_ms=round(op_name_ms, 3),
                           range_only=[[n, round(v[0], 3), v[1]] for n, v in sorted(xr["range_only"].items(), key=lambda kv: -kv[1][0])[:top]],
                           name_only=[[n, round(v[0], 3), v[1]] for n, v in sorted(xr["name_only"].items(), key=lambda kv: -kv[1][0])[:top]]))
    if wall:
        out["idle_ms"] = round(wall - busy, 3)
        out["frac_wall"] = {c: round(v / wall, 4) for c, v in ms.items()}
        out["frac_wall"]["idle"] = round((wall - busy) / wall, 4)
    out["frac_busy"] = {c: round(v / busy, 4) for c, v in ms.items()} if busy else {}
    return out, rows


def summary_line(r):
    fw = r.get("frac_busy", {})
    return " ".join(f"{c} {fw.get(c, 0) * 100:.1f}%" for c in CLASSES if fw.get(c, 0) >= 0.0005)


if __name__ == "__main__":
    import sys
    res, _ = attribute(load(sys.argv[1]))
    print(json.dumps({k: v for k, v in res.items() if k != "top"}, indent=1))
    for c in CLASSES:
        for n, v, k in res["top"][c][:4]:
            print(f"  {c:12s} {v:9.3f} ms  x{k:<5d} {n}")
