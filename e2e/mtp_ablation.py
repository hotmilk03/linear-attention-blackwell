#!/usr/bin/env python3
"""mtpab (12-06, prepared): the 2x2 ablation {vllm, ours} x {MTP off, MTP on} on a GLM-5.3-Flash stand-in in vLLM 0.33.0, one process.

Plan: ksc/plan/e2e_share/MTP_ABLATION.md.  PREREG: results/mtpab/PREREG_MTPAB.md.  Model ($0): e2e/mtpab_model.py.  Box: e2e/remote_mtpab.sh.

  python e2e/mtp_ablation.py build-cfg --src e2e/cfg/zai-org_GLM-5.3-Flash.config.json --out <dir> [--rank-of 4] [--layers 45]
                                       [--experts 288] [--mlp-sparse 0|1] [--quant fp8|bf16] [--mhc 0|1] [--tiny]
  python e2e/mtp_ablation.py run --model <dir> --out <jsonl> --mtp off|on [--k 3] [--alpha 3.0] [--modes vllm,ours]
                                 [--cells c1:p8192:n64:r4,...] [--reps 2] [--chunk 8192] [--eager 0] [--check] [--cache <tgz>]

build-cfg: a config dir for vLLM's `Glm5NextForCausalLM` (text only; registry.py:127) from the published config.json (no weights):
  --rank-of R   one tensor-parallel rank of TP R on one GPU: KDA heads 64/R, attention heads 64/R, expert / dense intermediate / R, vocab / R
                (vLLM shards exactly these at TP R; q_a / kv_a / the DSA indexer (32 heads, ReplicatedLinear) stay whole).  No all-reduce.
  --layers L    keep the first L layers (the 3 KDA : 1 DSA pattern comes with them); default all 45.  --mlp-sparse 1: every MLP is
                the MoE (the first 3 dense layers would be 3 / L of a short stand-in, 3 / 45 of the model); the box uses --layers 16
                --mlp-sparse 1 (12 KDA + 4 DSA + 16 MoE layers: boots inside a 4.4-min vast box; e2e/mtpab_model.py target s16).
  --experts E   routed experts (default 288; top-8 kept).  --quant fp8 keeps the checkpoint's block-128 FP8 config (dummy FP8 weights:
                weight_utils.initialize_single_dummy_weight), bf16 drops it.  --mhc 0 turns the hyper-connections off (hc_mult 4 needs
                TileLang JIT kernels at boot); the MTP layer never has mHC (model.py:453).  --tiny: 4 layers (3 KDA + 1 DSA), 16 experts,
                vocab 4096 (plumbing on any GPU).
run: one engine (one MTP setting per process: speculative_config is fixed at LLM()), modes alternate inside it (vllm_kda.MODE):
  'vllm' = vLLM's own prefill (FlashKDA for this model), 'ours' = kda_b200 through e2e/glm_kda.py, 'ref' = fla (any GPU).
  MTP on = speculative_config {method 'mtp', num_speculative_tokens k, rejection_sample_method 'synthetic', synthetic_acceptance_length
  alpha} (config/speculative.py:562-631; V2 rejection_sampler.py:167-172): with dummy weights the real acceptance is meaningless, so the
  acceptance length is set (min-variance schedule: floor(alpha - 1) drafts always accepted + one with the fractional probability).
  Cells c<C>:p<P>:n<N>:r<R>: a closed loop that keeps C requests in flight (a new one as soon as one finishes) until R are done; prompt P
  random token ids (the same ids in every mode), exactly N output tokens (ignore_eos, min_tokens), greedy.  The engine is driven
  in-process (llm.llm_engine.add_request / step, RequestOutputKind.DELTA), so per request: TTFT = first token's arrival - add time,
  E2EL = last arrival - add time, TPOT = (E2EL - TTFT) / (N - 1), ITL = gaps between arrivals (an arrival may carry several tokens with
  MTP), and per cell: output tokens / s over the loop.  Each cell: plugin caches reset, one warm-up loop per mode, then --reps timed
  loops per mode in alternating order (position bias).  Scheduler counts per loop: steps, mixed (prefill + decode) steps, spec tokens."""
import argparse
import json
import os
import pathlib
import shutil
import statistics
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")       # the engine runs in this process: the patch reaches the layers
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


# TileLang off (MTPAB_BLOCK_TILELANG=1, default).  vLLM 0.33 pins apache-tvm-ffi 0.1.11 for tilelang 0.1.12; the kda_b200 CuTe-DSL stack
# needs 0.1.15.post1 (cutlass-dsl 4.8.1).  With both loaded the process aborts at the second registrant ('TypeAttr __ffi_repr__ is already
# registered for type index 132': smokes 951682 / 951691 at GLM boot -- Kimi never imports tilelang).  sys.modules['tilelang'] = None makes
# it look uninstalled to every probe (importlib.util.find_spec -> None: vLLM's has_tilelang -> torch / Triton mHC fallbacks, layers/mhc.py
# :17-31; fla's find_spec_cached -> its Triton backends) and any direct import raises ModuleNotFoundError.  The stand-ins run with mHC off.
if os.environ.get("MTPAB_BLOCK_TILELANG", "1") == "1" and "tilelang" not in sys.modules:
    sys.modules["tilelang"] = None
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


# ------------------------------------------------------------------------------------------------------------------------ build-cfg
def build_cfg(a):
    c = json.load(open(a.src))
    t = c["text_config"]
    R = a.rank_of
    lin = t["linear_attn_config"]
    for key, src in (("num_heads", lin), ):
        assert src[key] % R == 0
    lin["num_heads"] //= R
    for key in ("num_attention_heads", "num_key_value_heads"):
        assert t[key] % R == 0
        t[key] //= R
    for key in ("moe_intermediate_size", "intermediate_size"):
        assert t[key] % (R * 128) == 0, (key, t[key], R)        # FP8 block 128
        t[key] //= R
    L = a.layers
    if a.tiny:
        L = min(L, 4)
    if L < t["num_hidden_layers"]:
        for key in ("layer_types", "mlp_layer_types", "indexer_types"):
            if isinstance(t.get(key), list):
                t[key] = t[key][:L]
        lin["kda_layers"] = [i for i in lin["kda_layers"] if i < L]
        lin["full_attn_layers"] = [i for i in lin["full_attn_layers"] if i < L]
        t["num_hidden_layers"] = L
    E = 16 if a.tiny else a.experts
    t["n_routed_experts"] = E
    t["num_experts_per_tok"] = min(t["num_experts_per_tok"], E)
    vocab = 4096 if a.tiny else t["vocab_size"] // R
    t["vocab_size"] = vocab
    t["eos_token_id"] = [2]                                     # inside the shrunk vocab (requests use ignore_eos)
    t["pad_token_id"] = 0
    t["mhc"] = bool(a.mhc)
    if a.mlp_sparse:
        t["mlp_layer_types"] = ["sparse"] * t["num_hidden_layers"]
        t["first_k_dense_replace"] = 0
    c["architectures"] = ["Glm5NextForCausalLM"]                # text only: no vision tower / multimodal processor / tokenizer
    if a.quant == "bf16":
        c.pop("quantization_config", None)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(c, open(out / "config.json", "w"), indent=1)
    meta = dict(src=str(a.src), rank_of=R, layers=t["num_hidden_layers"], kda=sum(x == "linear_attention" for x in t["layer_types"]),
                dsa=sum(x != "linear_attention" for x in t["layer_types"]), experts=E, moe_inter=t["moe_intermediate_size"],
                kda_heads=lin["num_heads"], attn_heads=t["num_attention_heads"], vocab=vocab, quant=a.quant, mhc=bool(a.mhc), tiny=a.tiny,
                moe_layers=sum(x == "sparse" for x in t["mlp_layer_types"]))
    json.dump(meta, open(out / "standin.json", "w"), indent=1)
    print(json.dumps(meta))
    return meta


# ------------------------------------------------------------------------------------------------------------------------ run
def parse_cells(s):
    out = []
    for cell in [x for x in s.split(",") if x]:
        d = {p[0]: int(p[1:]) for p in cell.split(":")}
        out.append(dict(name=cell, c=d["c"], P=d["p"], N=d["n"], R=d["r"]))
    return out


class SchedSpy:
    """per step of the engine core: tokens, decode / spec / prefill request counts (scheduler.schedule wrapped)"""

    def __init__(self, llm):
        core = getattr(llm.llm_engine, "engine_core", None)
        core = getattr(core, "engine_core", core)
        self.ok = hasattr(core, "scheduler")
        self.rows = []
        if not self.ok:
            return
        sch = core.scheduler.schedule

        def schedule(*a, **k):
            so = sch(*a, **k)
            nt = so.num_scheduled_tokens
            if nt:
                spec = getattr(so, "scheduled_spec_decode_tokens", {}) or {}
                ns = sum(1 for r in nt if r in spec)
                n1 = sum(1 for r, x in nt.items() if x == 1 and r not in spec)
                pre = [x for r, x in nt.items() if r not in spec and x > 1]
                self.rows.append((sum(nt.values()), n1, ns, len(pre), sum(pre)))
            return so
        core.scheduler.schedule = schedule

    def take(self):
        r, self.rows = self.rows, []
        if not r:
            return {}
        return dict(steps=len(r), mixed=sum(1 for x in r if x[3] and (x[1] or x[2])), prefill_only=sum(1 for x in r if x[3] and not (x[1] or x[2])),
                    decode_only=sum(1 for x in r if not x[3]), spec_req_steps=sum(x[2] for x in r), tokens=sum(x[0] for x in r),
                    prefill_tokens=sum(x[4] for x in r), max_tokens_step=max(x[0] for x in r))


def closed_loop(llm, SP, cell, tag, ids_of, deadline):
    """keep cell['c'] requests in flight until cell['r'] are done; per-request arrivals (wall clock after each engine step)"""
    from vllm.sampling_params import RequestOutputKind
    eng = llm.llm_engine
    C, P, N, R = cell["c"], cell["P"], cell["N"], cell["R"]
    mk = lambda: SP(max_tokens=N, min_tokens=N, ignore_eos=True, temperature=0.0, detokenize=False,   # noqa: E731
                    output_kind=RequestOutputKind.DELTA)
    live, done, nxt = {}, [], 0
    t_start = time.perf_counter()
    aborted = False
    while len(done) < R:
        while len(live) < C and nxt < R:
            rid = f"{tag}-{nxt}"
            eng.add_request(rid, dict(prompt_token_ids=ids_of(nxt)), mk())
            live[rid] = dict(t0=time.perf_counter(), ev=[])
            nxt += 1
        if not live:
            break
        outs = eng.step()
        t = time.perf_counter()
        for o in outs:
            r = live.get(o.request_id)
            if r is None:
                continue
            n = len(o.outputs[0].token_ids) if o.outputs else 0
            if n:
                r["ev"].append((t, n))
            if o.finished:
                r["t1"] = t
                done.append(live.pop(o.request_id))
        if deadline and time.time() > deadline:
            eng.abort_request(list(live))
            aborted = True
            break
    wall = time.perf_counter() - t_start
    recs = []
    for r in done:
        ev = r["ev"]
        if not ev:
            continue
        ttft = ev[0][0] - r["t0"]
        e2e = ev[-1][0] - r["t0"]
        ntok = sum(n for _, n in ev)
        itl = [b[0] - a[0] for a, b in zip(ev, ev[1:])]
        recs.append(dict(ttft=ttft, e2e=e2e, ntok=ntok, tpot=(e2e - ttft) / max(1, ntok - 1), itl=itl,
                         tok_per_ev=(ntok - ev[0][1]) / max(1, len(ev) - 1)))
    return dict(recs=recs, wall=wall, aborted=aborted, out_tok=sum(r["ntok"] for r in recs))


def summarize(runs):
    recs = [x for r in runs for x in r["recs"]]
    if not recs:
        return {}
    ms = lambda v: round(1e3 * v, 3)   # noqa: E731
    itl = sorted(x for r in recs for x in r["itl"])
    q = lambda xs, f: xs[min(len(xs) - 1, int(f * (len(xs) - 1)))] if xs else None   # noqa: E731
    return dict(n=len(recs), ttft_ms=ms(statistics.median(r["ttft"] for r in recs)), ttft_mean_ms=ms(statistics.mean(r["ttft"] for r in recs)),
                tpot_ms=ms(statistics.median(r["tpot"] for r in recs)), tpot_mean_ms=ms(statistics.mean(r["tpot"] for r in recs)),
                e2e_ms=ms(statistics.mean(r["e2e"] for r in recs)), itl_p50_ms=ms(q(itl, 0.5) or 0), itl_p99_ms=ms(q(itl, 0.99) or 0),
                tok_per_ev=round(statistics.mean(r["tok_per_ev"] for r in recs), 3),
                tok_s=round(sum(r["out_tok"] for r in runs) / sum(r["wall"] for r in runs), 1),
                aborted=any(r["aborted"] for r in runs))


def run(a):
    import torch
    import glm_kda as GK
    VK = GK.VK
    if any(m.startswith("ours") for m in a.modes.split(",")):
        from kda_b200 import jit
        jit.install()
        for c in a.cache.split(","):
            if c:
                print(json.dumps(jit.cache_install(c))[:400], flush=True)
        jit.install_hook("run")
    else:
        jit = None
    GK.install()
    from vllm import LLM, SamplingParams
    cells = parse_cells(a.cells)
    mx = max(c["P"] + c["N"] for c in cells) + a.k + 64
    kw = {}
    if a.mtp == "on":
        spec = dict(method="mtp", num_speculative_tokens=a.k)
        if a.alpha > 0:
            spec.update(rejection_sample_method="synthetic", synthetic_acceptance_length=a.alpha)
        kw["speculative_config"] = spec
    if not a.eager and a.capture:      # breakable CUDA graphs (Glm5Next default): sizes up to the chunk also cover prefill steps
        cs = sorted({int(x) for x in a.capture.split(",") if int(x) <= a.chunk})
        kw["compilation_config"] = dict(cudagraph_capture_sizes=cs, max_cudagraph_capture_size=max(cs))
    if a.sync_sched:
        kw["async_scheduling"] = False
    if a.moe_backend != "auto":       # kernel_config.moe_backend (config/kernel.py:122-140, 305)
        kw["kernel_config"] = dict(moe_backend=a.moe_backend)
    t0 = time.time()
    llm = LLM(model=a.model, load_format="dummy", skip_tokenizer_init=True, max_model_len=mx, max_num_batched_tokens=a.chunk,
              max_num_seqs=max([8] + [c["c"] + 4 for c in cells]), enable_prefix_caching=False, enforce_eager=bool(a.eager),
              gpu_memory_utilization=a.gpu_mem, seed=0, **kw)
    boot = time.time() - t0
    spy = SchedSpy(llm)
    free, total = torch.cuda.mem_get_info()
    meta = dict(kind="meta", model=a.model, standin=json.load(open(pathlib.Path(a.model) / "standin.json"))
                if (pathlib.Path(a.model) / "standin.json").exists() else None, mtp=a.mtp, k=a.k, alpha=a.alpha, boot_s=round(boot, 1),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(), chunk=a.chunk, eager=a.eager, capture=a.capture,
                gpu_mem=a.gpu_mem, free_gib_after_boot=round(free / 2 ** 30, 1), total_gib=round(total / 2 ** 30, 1),
                path_ninja=shutil.which("ninja"), moe_backend=a.moe_backend, tilelang_loaded=sys.modules.get("tilelang") is not None,
                split=VK.SPLIT, v3_cap=VK.V3_CAP, reuse=VK.REUSE_V3, sched_spy=spy.ok)
    print(json.dumps(meta), flush=True)
    out = open(a.out, "a")
    out.write(json.dumps(meta) + "\n")
    modes = a.modes.split(",")
    import random

    def ids_for(cell):
        def f(i):
            g = random.Random(cell["P"] * 1000003 + i)
            return [g.randrange(10, 4000) for _ in range(cell["P"])]
        return f

    if a.check and any(m != "vllm" for m in modes):     # the plugin's per-call check (o / final state vs vLLM's Triton chunk op)
        cm = [m for m in modes if m != "vllm"][0]
        VK.MODE, VK.CHECK, VK.CHECK_SCALE = cm, True, a.check_scale
        VK.STATS["check"].clear()
        P0 = min(c["P"] for c in cells)
        ck = dict(name="check", c=1, P=P0, N=4, R=1)
        closed_loop(llm, SamplingParams, ck, f"chk-{a.mtp}", ids_for(ck), a.deadline)
        closed_loop(llm, SamplingParams, ck, f"chk2-{a.mtp}", ids_for(ck), a.deadline)
        VK.CHECK = False
        ch = VK.STATS["check"]
        rec = dict(kind="check", mode=cm, P=P0, calls=len(ch), o_rel_max=max((c["o_rel"] for c in ch), default=None),
                   state_rel_max=max((c["state_rel"] or 0 for c in ch), default=None), glm=dict(GK.STATS))
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
        spy.take()
    for cell in cells:
        if a.deadline and time.time() > a.deadline - a.cell_margin:
            print(json.dumps(dict(kind="skip", cell=cell["name"], left_s=round(a.deadline - time.time()))), flush=True)
            continue
        GK.reset()
        f = ids_for(cell)
        st0 = dict(VK.STATS, **{"g_" + k: v for k, v in GK.STATS.items()})
        ev0 = len(jit.CACHE_EV) if jit else 0
        tw = time.time()
        for m in modes:                                   # warm-up: JIT / plugin call objects + graphs / vLLM autotune
            VK.MODE = m
            wc = dict(cell, R=min(cell["R"], 2 * cell["c"]), N=min(cell["N"], 16))
            closed_loop(llm, SamplingParams, wc, f"w-{cell['name']}-{m}", f, a.deadline)
        warm_s = time.time() - tw
        spy.take()
        runs = {m: [] for m in modes}
        sched = {m: [] for m in modes}
        for r in range(a.reps):
            for m in (modes if r % 2 == 0 else modes[::-1]):
                VK.MODE = m
                torch.cuda.synchronize()
                res = closed_loop(llm, SamplingParams, cell, f"{cell['name']}-{m}-{r}", f, a.deadline)
                torch.cuda.synchronize()
                runs[m].append(res)
                sched[m].append(spy.take())
        rec = dict(kind="cell", cell=cell["name"], c=cell["c"], P=cell["P"], N=cell["N"], R=cell["R"], mtp=a.mtp, k=a.k, alpha=a.alpha,
                   warm_s=round(warm_s, 1))
        for m in modes:
            s = summarize(runs[m])
            rec.update({f"{k_}_{m}": v for k_, v in s.items()})
            rec[f"sched_{m}"] = sched[m]
        for m in modes:
            if m != "vllm" and rec.get("ttft_ms_vllm") and rec.get(f"ttft_ms_{m}"):
                for k_ in ("ttft_ms", "ttft_mean_ms", "tpot_ms", "tpot_mean_ms", "e2e_ms", "itl_p99_ms"):
                    if rec.get(f"{k_}_vllm"):
                        rec[f"ratio_{k_}_{m}"] = round(rec[f"{k_}_{m}"] / rec[f"{k_}_vllm"], 4)
                rec[f"ratio_tok_s_{m}"] = round(rec[f"tok_s_{m}"] / rec["tok_s_vllm"], 4)
                rec[f"save_ttft_ms_{m}"] = round(rec["ttft_mean_ms_vllm"] - rec[f"ttft_mean_ms_{m}"], 3)
                rec[f"save_share_e2e_{m}"] = round((rec["ttft_mean_ms_vllm"] - rec[f"ttft_mean_ms_{m}"]) / rec["e2e_ms_vllm"], 5)
        st1 = dict(VK.STATS, **{"g_" + k: v for k, v in GK.STATS.items()})
        rec["plugin"] = {k_: st1[k_] - st0.get(k_, 0) for k_ in st1 if isinstance(st1[k_], int) and st1[k_] != st0.get(k_, 0)}
        rec["plugin_errors"] = VK.STATS["errors"][-3:]
        if jit:
            evs = jit.CACHE_EV[ev0:]
            rec["cute_kernels"], rec["cute_misses"] = len({e["kernel"] for e in evs}), len({e["kernel"] for e in evs if not e["hit"]})
        rec["mem_max_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        rec["v3_entries"] = len(VK._V3)
        print(json.dumps({k_: v for k_, v in rec.items() if not k_.startswith("sched_")}), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()
    out.write(json.dumps(dict(kind="stats", shapes=dict(list(VK.STATS["shapes"].items())[:60]), errors=VK.STATS["errors"][:20],
                              glm=GK.STATS)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build-cfg")
    b.add_argument("--src", default=str(HERE / "cfg" / "zai-org_GLM-5.3-Flash.config.json"))
    b.add_argument("--out", required=True)
    b.add_argument("--rank-of", type=int, default=4)
    b.add_argument("--layers", type=int, default=45)
    b.add_argument("--experts", type=int, default=288)
    b.add_argument("--quant", choices=("fp8", "bf16"), default="fp8")
    b.add_argument("--mhc", type=int, default=0)
    b.add_argument("--mlp-sparse", type=int, default=0)
    b.add_argument("--tiny", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--mtp", choices=("off", "on"), required=True)
    r.add_argument("--k", type=int, default=3)
    r.add_argument("--alpha", type=float, default=3.0, help="synthetic mean acceptance length (<= 0: the real rejection sampler)")
    r.add_argument("--modes", default="vllm,ours")
    r.add_argument("--cells", default="c1:p8192:n64:r4,c1:p8192:n512:r3,c1:p32768:n128:r3,c16:p2048:n256:r64,c32:p8192:n128:r96")
    r.add_argument("--reps", type=int, default=2)
    r.add_argument("--chunk", type=int, default=8192, help="max_num_batched_tokens (chunked prefill budget)")
    r.add_argument("--eager", type=int, default=0)
    r.add_argument("--capture", default="1,2,4,8,16,32,64,128",
                   help="cudagraph_capture_sizes (eager 0), tokens; the 'graph prefill' regime appends 2048,4096,8192 (a prefill step pads "
                        "to the next size and replays breakable piecewise graphs: only KDA _forward / DSA attention run eagerly)")
    r.add_argument("--sync-sched", action="store_true")
    r.add_argument("--moe-backend", default="auto", help="auto (box: no ninja on PATH -> no FlashInfer MoE JIT) | triton | cutlass | ...")
    r.add_argument("--gpu-mem", type=float, default=0.85)
    r.add_argument("--check", action="store_true")
    r.add_argument("--check-scale", type=float, default=1024.0)
    r.add_argument("--cache", default="")
    r.add_argument("--deadline", type=float, default=0)
    r.add_argument("--cell-margin", type=float, default=40.0, help="skip a cell when fewer seconds than this are left")
    a = ap.parse_args()
    if a.what == "build-cfg":
        build_cfg(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
