"""Whole-model prefill of Kimi-Linear-48B in vLLM 0.33.0, with vLLM's KDA prefill (Triton) vs ours (e2e/vllm_kda.py), one process.

  python e2e/vllm_model.py --model <dir with config.json> --out <jsonl> [--tiny] [--modes vllm,ours] [--check]
  TP n: python -m torch.distributed.run --standalone --nproc-per-node n e2e/vllm_model.py ...   (vLLM external_launcher: every rank runs
        this script with the same prompts; rank r writes <out stem>.r<r><suffix>; the venv's bin (ninja) goes on PATH right after LLM():
        the first all-reduce JITs FlashInfer's comm module, and the MoE backend is fixed by then -- e2e17's hazard is a PATH set earlier)

Dummy weights (load_format='dummy'; timing does not depend on values), token ids in (no tokenizer), max_tokens = 1, prefix caching off,
max_num_batched_tokens = the largest scenario (one prefill step per request set; --chunk N for vLLM's chunked prefill instead).
Per scenario and mode: warm-up, then --reps timed llm.generate calls (wall clock, synchronised) -> TTFT of the batch; the modes alternate
inside each rep (position bias).  --tiny: a 4-layer copy of the config (3 KDA + 1 MLA, 16 experts) for plumbing checks on any GPU.
mix_d<n> / mixc_d<n> (with --chunk C, best with --sync-sched): n decoding requests + fresh prompts of C - n tokens, one per step, i.e.
vLLM's mixed decode + prefill steps (mixc: the decodes finish one by one, new lens every step); per mode the median time of the mixed
steps (= their ITL) next to the whole run's time (ksc/plan/e2e/MIX_SPLIT.md).  mixj_d<n>: mixc whose long prompts are shortened by a
seeded U[0, 63] jitter that changes every rep (the same prompts for every mode of a rep): raw lens never repeat across reps, as in
serving, while their padded buckets mostly do (the bucketed-key A / B, MIX_SPLIT.md §10).
Mixed steps run MLA decode: --attn-backend picks vLLM's attention backend (e.g. CUTLASS_MLA: compiled into vLLM's _C; the default
FLASHINFER_MLA JIT-builds trtllm-gen fmha with ninja + a cubin download, b200r6 M: FileNotFoundError 'ninja'); --ninja-after-llm puts
the venv's bin on PATH right after LLM() at TP1 too (the MoE backend is fixed by then, as the TP > 1 rule).
--regime eager (default; = --eager 1, enforce_eager=True, the LLM() call of every earlier box) | graph (ksc/plan/e2e/GRAPH_TTFT.md):
enforce_eager=False -> vLLM 0.33 runs KimiLinearForCausalLM with breakable CUDA graphs (auto-enabled for the arch, compilation mode NONE:
no torch.compile, the model has no @support_torch_compile); a step of <= the largest capture size pads to the next size and replays one
graph segment per stretch between eager breaks (KDA _forward incl. our op, MLA attention).  --capture auto (default): the scenarios'
step token counts (a prefill of 8192 tokens replays the 8192 graph instead of running eagerly); 'default' = vLLM's own sizes (<=
min(2 * max_num_seqs, 1024) tokens on SM100: every 2K+ prefill step still eager; the old --eager 0); or a comma list.  The plugin counts,
per KDA call, the step's graph context (vllm_kda: cg_pw = inside a piecewise replay, cg_none = eager step, cg_cap = at capture time)."""
import argparse
import collections
import json
import os
import pathlib
import shutil
import statistics
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")       # the engine runs in this process: the patch reaches the layers
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")         # no JIT sampler build (ninja / nvcc); max_tokens = 1, same for both modes
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))


def _has_release():
    try:
        import kda_b200
        return callable(getattr(kda_b200, "release", None))
    except Exception:  # noqa: BLE001
        return None


def _counters(VK):
    """the plugin's integer counters (fresh_<world>, reused, graphed, bucket_saved, bucket_maps, split_*, v3_evicted, released ...)"""
    return {k: v for k, v in VK.STATS.items() if isinstance(v, int) and not isinstance(v, bool)}


def bcast(obj):
    """rank 0's value on every rank (a deadline decision must agree, or a rank waits in a collective forever)"""
    if WORLD == 1:
        return obj
    from vllm.distributed.parallel_state import get_world_group
    return get_world_group().broadcast_object(obj, src=0)

K = 1024
SCEN = {                                   # name -> list of prompt lengths (one generate call = one batch)
    "chunk2k": [2 * K], "chunk8k": [8 * K], "chunk16k": [16 * K], "long32k": [32 * K],
    "pack16x1k": [K] * 16, "mix8k": [4096, 2048, 1024, 512, 256, 256, 64, 32],
    # unaligned (real prompts are rarely multiples of 64; e2e14 sweep g: today they go to k8bet)
    "one2000": [2000], "one8100": [8100], "one16100": [16100], "one32700": [32700],
    "mixu8k": [3000, 2048, 1200, 900, 600, 300, 100, 44], "pack16u": [1000 + 7 * i for i in range(16)],
}
# mixed decode + prefill steps (MIX_SPLIT.md; needs --chunk C): step 1 prefills n short prompts (C / n tokens each: exactly the budget);
# then each step carries their n one-token decodes + one fresh prompt of C - n tokens (vLLM's mixed step, no growing context: MLA cost
# stays that of a C - n prefill), MIX_LONG of them, then a tail prompt of (C - n) / 2 (unaligned: the padded path).  'c' (churn): the
# decodes stop one by one (n -> 0 over the mixed steps: new lens every step).  name -> (n, churn)
MIXED = {f"mix{'c' if c else ''}_d{n}": (n, c) for n in (16, 64, 128, 512) for c in (False, True)}
MIXED.update({f"mixj_d{n}": (n, True) for n in (16, 64, 128, 512)})
MIX_LONG = 4


def mixed_reqs(name, chunk, g, SamplingParams, jitter=0):
    """(prompts, sampling params, total tokens) of a mixed scenario: the short prompts first (vLLM schedules running decodes before
    waiting prefills, FCFS among those).  mixj: the long prompts shortened by random.Random(jitter) draws in [0, 63] (jitter 0: none)"""
    import random
    import torch
    n, churn = MIXED[name]
    plen, per = max(16, chunk // n), chunk - n
    longs = [per] * MIX_LONG + [per // 2]
    if name.startswith("mixj") and jitter:
        rj = random.Random(jitter)
        longs = [x - rj.randint(0, 63) for x in longs]
    steps = len(longs)
    gen = [(2 + (i * steps) // n) if churn else steps + 2 for i in range(n)]
    tok = lambda m: dict(prompt_token_ids=torch.randint(10, 4000, (m,), generator=g).tolist())   # noqa: E731
    prompts = [tok(plen) for _ in range(n)] + [tok(m) for m in longs]
    sps = [SamplingParams(max_tokens=m, temperature=0.0, ignore_eos=True, detokenize=False) for m in gen]
    sps += [SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False) for _ in longs]
    return prompts, sps, max(plen, per) + steps + 4


class StepTimer:
    """per engine step: wall ms (the step returns after sampling: synchronised) and its request mix (from the scheduler's output)"""

    def __init__(self, llm):
        core = getattr(llm.llm_engine, "engine_core", None)
        core = getattr(core, "engine_core", core)
        self.ok = hasattr(core, "step_fn") and hasattr(core, "scheduler")
        self.rows, self.on, self.last = [], False, {}
        if not self.ok:
            return
        f, sch = core.step_fn, core.scheduler.schedule

        def step_fn():
            t = time.perf_counter()
            r = f()
            if self.on and self.last:
                import torch
                torch.cuda.synchronize()
                self.rows.append(dict(ms=(time.perf_counter() - t) * 1e3, **self.last))
            self.last = {}
            return r

        def schedule(*a, **k):
            so = sch(*a, **k)
            nt = list(so.num_scheduled_tokens.values())
            self.last = dict(n1=sum(1 for x in nt if x == 1), nbig=sum(1 for x in nt if x > 1), tok=sum(nt)) if nt else {}
            return so
        core.step_fn, core.scheduler.schedule = step_fn, schedule

    @staticmethod
    def summary(rows):
        mixed = [r["ms"] for r in rows if r["n1"] and r["nbig"]]
        dec = [r["ms"] for r in rows if r["n1"] and not r["nbig"]]
        return dict(mixed_steps=len(mixed), mixed_ms=round(statistics.median(mixed), 3) if mixed else None,
                    mixed_ms_all=[round(x, 3) for x in mixed], decode_ms=round(statistics.median(dec), 3) if dec else None)


def tiny_dir(src, dst):
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    c = json.load(open(pathlib.Path(src) / "config.json"))
    c.update(num_hidden_layers=4, num_experts=16, num_experts_per_token=4, vocab_size=4096)
    c["linear_attn_config"].update(kda_layers=[1, 2, 3], full_attn_layers=[4])
    json.dump(c, open(dst / "config.json", "w"), indent=1)
    for f in ("configuration_kimi.py", "generation_config.json"):
        if (pathlib.Path(src) / f).exists():
            shutil.copy(pathlib.Path(src) / f, dst / f)
    return str(dst)


def heads_dir(src, dst, h):
    """a copy of the config with h KDA heads per layer (--kda-heads: a TP rank's KDA call shapes [T, h, 128] at TP 1)"""
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    c = json.load(open(pathlib.Path(src) / "config.json"))
    c["linear_attn_config"]["num_heads"] = int(h)
    json.dump(c, open(dst / "config.json", "w"), indent=1)
    for f in ("configuration_kimi.py", "generation_config.json"):
        if (pathlib.Path(src) / f).exists():
            shutil.copy(pathlib.Path(src) / f, dst / f)
    return str(dst)


def capture_sizes(spec, scen, chunk):
    """--capture -> cudagraph_capture_sizes (sorted tokens) or None ('default': vLLM's own sizes).  auto: every step token count the
    scenarios produce -- a single-step scenario's total (its chunk budget and remainder with --chunk), a mixed scenario's budget"""
    if spec == "default":
        return None
    if spec != "auto":
        return sorted({int(x) for x in spec.split(",") if x.strip()})
    out = set()
    for s in scen:
        if s in MIXED:
            out.add(chunk)
            continue
        T = sum(SCEN[s])
        if chunk and T > chunk:
            out.add(chunk)
            if T % chunk:
                out.add(T % chunk)
        else:
            out.add(T)
    return sorted(out)


def graph_info(llm):
    """the engine's realised compilation config and its breakable CUDA graph entries (num_tokens -> graph segments / eager breaks)"""
    info = dict(breakable_env=os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH"))
    try:
        cc = llm.llm_engine.vllm_config.compilation_config
        info.update(cc_mode=getattr(cc.mode, "name", str(cc.mode)), cudagraph_mode=str(cc.cudagraph_mode),
                    capture_sizes=list(cc.cudagraph_capture_sizes or []), max_capture=cc.max_cudagraph_capture_size)
    except Exception as ex:  # noqa: BLE001
        info["cc_error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper as BW
        ent = []
        for w in list(BW._all_instances):
            for key, e in w.entries.items():
                bd = key[0] if isinstance(key, tuple) else key
                cap = e.capture
                ent.append(dict(num_tokens=getattr(bd, "num_tokens", None), graphs=cap.num_graphs if cap else None,
                                eager_breaks=cap.num_eager_breaks if cap else None))
        info["breakable_entries"] = sorted(ent, key=lambda d: (d["num_tokens"] or 0))
    except Exception as ex:  # noqa: BLE001
        info["breakable_error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--modes", default="vllm,ours")
    ap.add_argument("--scen", default="chunk16k,chunk8k,chunk2k,pack16x1k,mix8k,long32k")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--check", action="store_true", help="one checked pass per scenario first (vllm_kda.CHECK)")
    ap.add_argument("--chunk", type=int, default=0, help="max_num_batched_tokens (0: the largest scenario, no chunking)")
    ap.add_argument("--eager", type=int, default=1, help="legacy: 1 = --regime eager; 0 (without --regime) = graph with vLLM's own "
                    "capture sizes (--capture default)")
    ap.add_argument("--regime", choices=("eager", "graph"), default=None,
                    help="eager: enforce_eager=True (default); graph: breakable CUDA graphs with --capture sizes (GRAPH_TTFT.md)")
    ap.add_argument("--capture", default=None, help="graph regime: cudagraph_capture_sizes -- auto (default with --regime graph: the "
                    "scenarios' step token counts), default (vLLM's own sizes), or a comma list of tokens")
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--first-free", type=int, default=0, help="the first N scenarios start even past --deadline (a box phase that must "
                    "return at least one row after an unknown boot; the outer timeout still bounds it)")
    ap.add_argument("--gpu-mem", type=float, default=0.8)
    ap.add_argument("--check-scale", type=float, default=1.0, help="check pass at q / k / v / h0 x this (1024: real-activation scale)")
    ap.add_argument("--cache", default="", help="kda_b200 kernel cache tarball(s), comma separated")
    ap.add_argument("--sync-sched", action="store_true", help="async_scheduling=False (clean per-step times for the mix* scenarios)")
    ap.add_argument("--attn-backend", default="", help="vLLM attention backend (LLM(attention_backend=...)), e.g. CUTLASS_MLA / TRITON_MLA; "
                    "'' = vLLM's choice.  The same for every mode; recorded in meta")
    ap.add_argument("--kda-heads", type=int, default=0, help="KDA heads per layer (linear_attn_config.num_heads) in a copy of the "
                    "config: one TP rank's KDA shapes at TP 1 (32 / TP for Kimi-48B; MLA / MoE unchanged).  0 = the model's")
    ap.add_argument("--ninja-after-llm", action="store_true", help="the venv bin (ninja) on PATH right after LLM() also at TP1 (a lazy "
                    "FlashInfer JIT after the MoE choice can build; the MoE backend is already fixed)")
    a = ap.parse_args()
    regime = a.regime or ("eager" if a.eager else "graph")
    if a.capture is None:                  # --eager 0 alone keeps its old meaning (vLLM's sizes); --regime graph captures the steps
        a.capture = "auto" if a.regime == "graph" else "default"
    a.eager = int(regime == "eager")
    # GLM-5.3-Flash (Glm5NextForCausalLM / ForConditionalGeneration): its KDA layer has its own patch site (e2e/glm_kda.py, mtpab); a
    # config dir from `e2e/mtp_ablation.py build-cfg` (--rank-of 1 for a real TP run).  Its boot needs TileLang blocked in both regimes
    # (the tvm-ffi clash hits at GLM boot, mtp_ablation.py), and on a vast box FlashInfer's AOT fmha_gen + cubins and a CUDA 13.0 nvcc for
    # DeepGEMM: `source e2e/glm_env.sh` (PREREG_MTPAB.md, boxes mtpG1 / G1b).  No P + D (Kimi's layer only), no --tiny / --kda-heads.
    glm = any(str(x).startswith("Glm5Next") for x in json.load(open(pathlib.Path(a.model) / "config.json")).get("architectures") or [])
    assert not (glm and (a.tiny or a.kda_heads)), "--tiny / --kda-heads build Kimi configs (GLM: mtp_ablation.py build-cfg)"
    if (regime == "graph" or glm) and os.environ.get("KDA_BLOCK_TILELANG", "1") == "1" and "tilelang" not in sys.modules:
        # not enforce_eager -> JIT warmup on -> vLLM's JIT monitor (v1/worker/gpu_worker.py:1110-1137, utils/jit_monitor.py:82,465-472)
        # imports tilelang, whose apache-tvm-ffi 0.1.11 aborts against the CuTe-DSL pin 0.1.15.post1 ("TypeAttr __ffi_repr__ is already
        # registered for type index 132", gate job 952097; the same clash as e2e/mtp_ablation.py).  Kimi never uses TileLang; None makes
        # every probe see it uninstalled (the monitor then skips its TileLang hook only)
        sys.modules["tilelang"] = None
    import torch
    if WORLD > 1:
        torch.cuda.set_device(LOCAL)
        p = pathlib.Path(a.out)
        a.out = str(p.with_name(p.stem + f".r{RANK}" + p.suffix))
    import vllm_kda as VK
    if any(m in a.modes for m in ("ours",)):
        from kda_b200 import jit
        jit.install()
        for c in a.cache.split(","):
            if c:
                print(json.dumps(jit.cache_install(c))[:400], flush=True)
        jit.install_hook("run")
    GK = None
    if glm:
        import glm_kda as GK                 # patches Glm5NextLinearAttention._flashkda_prefill and runs VK.install()
        GK.install()
    else:
        VK.install()
    from vllm import LLM, SamplingParams
    model = tiny_dir(a.model, pathlib.Path(a.out).parent / "kimi48_tiny") if a.tiny else a.model
    if a.kda_heads:
        model = heads_dir(model, pathlib.Path(a.out).parent / f"{pathlib.Path(model).name}_kh{a.kda_heads}", a.kda_heads)
    scen = [s for s in a.scen.split(",") if s]
    assert a.chunk or not any(s in MIXED for s in scen), "mix* scenarios need --chunk (vLLM's chunked-prefill budget)"
    mixl = {s: mixed_reqs(s, a.chunk, torch.Generator().manual_seed(0), SamplingParams)[2] for s in scen if s in MIXED}
    mx = max(mixl.get(s) or sum(SCEN[s]) for s in scen)
    kw = dict(distributed_executor_backend="external_launcher") if WORLD > 1 else {}
    if a.sync_sched:
        kw["async_scheduling"] = False
    if a.attn_backend:
        kw["attention_backend"] = a.attn_backend
    cs = capture_sizes(a.capture, scen, a.chunk) if regime == "graph" else None
    if cs:                                 # vLLM drops sizes above max_num_batched_tokens; the max must equal the largest kept
        cs = [x for x in cs if x <= (a.chunk or mx + 64)]
        kw["compilation_config"] = dict(cudagraph_capture_sizes=cs, max_cudagraph_capture_size=max(cs))
    ninja_at_llm = shutil.which("ninja")
    t0 = time.time()
    llm = LLM(model=model, trust_remote_code=True, load_format="dummy", skip_tokenizer_init=True, tensor_parallel_size=WORLD,
              max_model_len=max(mx, 4096) + 64, max_num_batched_tokens=a.chunk or (mx + 64),
              max_num_seqs=max([32] + [MIXED[s][0] + 8 for s in scen if s in MIXED]),
              enable_prefix_caching=False, enforce_eager=bool(a.eager), gpu_memory_utilization=a.gpu_mem, seed=0, **kw)
    boot = time.time() - t0
    timer = StepTimer(llm) if mixl else None
    if WORLD > 1 or a.ninja_after_llm:
        VK._ninja_on_path()          # TP > 1: FlashInfer's all-reduce comm module JITs at the first all-reduce (opshare2: 'ninja' not
        #                              found); after LLM() the MoE backend is already chosen, so this cannot flip it (e2e17)
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False)
    out = open(a.out, "a")
    meta = dict(kind="meta", model=model, tiny=a.tiny, kda_heads=a.kda_heads or None, glm=glm, boot_s=round(boot, 1), torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                chunk=a.chunk or mx + 64, eager=a.eager, tp=WORLD, rank=RANK, path_ninja=shutil.which("ninja"),
                reuse=VK.REUSE_V3, small_h=VK.SMALL_H, split=VK.SPLIT, split_l=VK.SPLIT_L, split_op=VK.SPLIT_OP, v3_cap=VK.V3_CAP,
                sync_sched=a.sync_sched, attn_backend=a.attn_backend or "auto", ninja_at_llm=ninja_at_llm, ninja_after_llm=a.ninja_after_llm,
                bucket=VK.BUCKET, bucket_maps=VK.BUCKET_MAPS, cache_cap=VK.CACHE_CAP, split_rule=VK.SPLIT_RULE, split_nmin=VK.SPLIT_NMIN,
                split_stable=VK.SPLIT_STABLE, split_min=VK.SPLIT_MIN, kda_release=_has_release(), pd=VK.PD, pd_d=VK.PD_D,
                pd_cfg=list(VK.PD_CFG), pd_tmax=VK.PD_TMAX, pd_installed=VK._PD_ORIG[0] is not None,
                regime=regime, capture=cs if cs else ("default" if regime == "graph" else None))
    if regime == "graph":
        meta["tilelang_blocked"] = "tilelang" in sys.modules and sys.modules["tilelang"] is None
        meta["graph"] = graph_info(llm)
    print(json.dumps(meta), flush=True)
    out.write(json.dumps(meta) + "\n")
    modes = a.modes.split(",")
    g = torch.Generator().manual_seed(0)
    for i_s, s in enumerate(scen):
        VK.reset()                                         # per-scenario caches of every mode (e2e14: long32k OOM)
        if bcast(bool(a.deadline) and i_s >= a.first_free and time.time() > a.deadline):
            print("deadline: stop before", s, flush=True)
            break
        if s in MIXED:
            prompts, sps, T_ = mixed_reqs(s, a.chunk, g, SamplingParams)
            jit_ = s.startswith("mixj")
            reps_p = {r: mixed_reqs(s, a.chunk, torch.Generator().manual_seed(7 + r), SamplingParams, jitter=r + 1)[:2] if jit_
                      else (prompts, sps) for r in range(a.reps)}     # own generators: later scenarios keep their prompts
            rec = dict(kind="scen", scen=s, n_dec=MIXED[s][0], churn=MIXED[s][1], chunk=a.chunk, prefill=a.chunk - MIXED[s][0],
                       max_len=T_)
        else:
            lens = SCEN[s]
            prompts, sps = [dict(prompt_token_ids=torch.randint(10, 4000, (n,), generator=g).tolist()) for n in lens], sp
            rec = dict(kind="scen", scen=s, lens=lens, T=sum(lens))
            reps_p = {r: (prompts, sps) for r in range(a.reps)}
        if regime != "eager":
            rec["regime"] = regime
        VK.CHECK_SCALE = a.check_scale
        for cm in ([m for m in modes if m != "vllm"] if a.check else []):
            VK.MODE, VK.CHECK = cm, True
            VK.STATS["check"].clear()
            llm.generate(prompts, sps, use_tqdm=False)
            llm.generate(prompts, sps, use_tqdm=False)     # the second pass meets the reused / graphed paths
            VK.CHECK = False
            ch = VK.STATS["check"]
            sfx = "" if cm == "ours" else "_" + cm.replace(":", "_")
            rec["check_o_rel_max" + sfx] = max((c["o_rel"] for c in ch), default=None)
            rec["check_state_rel_max" + sfx] = max((c["state_rel"] or 0 for c in ch), default=None)
            rec["check_by_path" + sfx] = {pth: max(c["o_rel"] for c in ch if c.get("path") == pth) for pth in {c.get("path") for c in ch}}
            pdc = [c for c in ch if "pd_qkv_ndiff" in c]     # P + D: our conv vs vLLM's conv, bitwise (rows / conv states that differ)
            if pdc or cm in VK.PD_MODES or (VK.PD and cm == "ours"):
                rec["check_pd_calls" + sfx] = len(pdc)
                rec["check_pd_qkv_ndiff" + sfx] = sum(c["pd_qkv_ndiff"] for c in pdc)
                rec["check_pd_state_ndiff" + sfx] = sum(c["pd_state_ndiff"] for c in pdc)
                rec["check_pd_cover" + sfx] = all(c["pd_cover"] for c in pdc) if pdc else None
            spl = [c for c in ch if c.get("split")]
            if spl or s in MIXED:                           # mixed calls: the split's halves (short = vLLM's op on the exact gate)
                rec["check_split_calls" + sfx] = len(spl)
                for f_ in ("o_rel_short", "state_rel_short", "o_rel_long", "state_rel_long"):
                    rec[f"check_{f_}_max" + sfx] = max((c[f_] for c in spl), default=None)
        times = {m: [] for m in modes}
        steps = {m: [] for m in modes}
        before = dict(ours=VK.STATS["ours"], fallback=VK.STATS["fallback"], errors=len(VK.STATS["errors"]), reused=VK.STATS.get("reused", 0), graphed=VK.STATS.get("graphed", 0), rebound=VK.STATS.get("rebound", 0),
                      split=VK.STATS.get("split_calls", 0), evicted=VK.STATS.get("v3_evicted", 0))
        for m in modes:                                    # warm-up (JIT / autotune / plans)
            VK.MODE = m
            llm.generate(prompts, sps, use_tqdm=False)
        per_mode = {m: collections.Counter() for m in modes}      # plugin counters of the timed reps, per mode (rebuilds: fresh_*)
        for r in range(a.reps):
            pr, sr = reps_p[r]                             # mixj: new jittered prompts per rep, the same for every mode of the rep
            for m in (modes if r % 2 == 0 else modes[::-1]):
                VK.MODE = m
                if timer is not None:
                    timer.rows, timer.on = [], s in MIXED
                c0 = _counters(VK)
                torch.cuda.synchronize()
                t = time.perf_counter()
                llm.generate(pr, sr, use_tqdm=False)
                torch.cuda.synchronize()
                times[m].append((time.perf_counter() - t) * 1e3)
                per_mode[m].update({k_: v_ - c0.get(k_, 0) for k_, v_ in _counters(VK).items() if v_ != c0.get(k_, 0)})
                if timer is not None and timer.on:
                    steps[m] += timer.rows
                    timer.on = False
        rec.update({f"ms_{m}": round(statistics.median(v), 3) for m, v in times.items()})
        rec["counters"] = {m: dict(c) for m, c in per_mode.items() if c}
        if s in MIXED:                                     # ITL of the mixed steps = their step time (each decode gets one token)
            for m in modes:
                sm = StepTimer.summary(steps[m])
                rec.update({f"{k_}_{m}": v_ for k_, v_ in sm.items()})
            for m in modes:
                if m != "vllm" and rec.get("mixed_ms_vllm") and rec.get(f"mixed_ms_{m}"):
                    rec[f"mixed_ratio_{m}_vllm"] = round(rec[f"mixed_ms_{m}"] / rec["mixed_ms_vllm"], 4)
            if rec.get("mixed_ms_ours") and rec.get("mixed_ms_ours:nosplit"):
                rec["mixed_ratio_split_nosplit"] = round(rec["mixed_ms_ours"] / rec["mixed_ms_ours:nosplit"], 4)
            rec["step_timer"] = timer.ok
        rec.update({f"ms_{m}_all": [round(x, 3) for x in v] for m, v in times.items()})
        for m in times:
            if m != "vllm" and "vllm" in times:
                rec[f"ratio_{m}_vllm"] = round(statistics.median(times[m]) / statistics.median(times["vllm"]), 4)
        rec.update(ours_calls=VK.STATS["ours"] - before["ours"], reused=VK.STATS.get("reused", 0) - before["reused"],
                   graphed=VK.STATS.get("graphed", 0) - before["graphed"], rebound=VK.STATS.get("rebound", 0) - before.get("rebound", 0),
                   fallbacks=VK.STATS["fallback"] - before["fallback"], split_calls=VK.STATS.get("split_calls", 0) - before["split"],
                   v3_evicted=VK.STATS.get("v3_evicted", 0) - before["evicted"], v3_entries=len(VK._V3),
                   errors=VK.STATS["errors"][before["errors"]:][:3])
        if GK is not None:                                 # GLM: cumulative glm_kda counters (glm_routed > 0 = the plugin got the calls)
            rec["glm_stats"] = dict(GK.STATS)
        print(json.dumps({k: v for k, v in rec.items() if not k.endswith("_all") and not k.startswith("mixed_ms_all")}), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()
    out.write(json.dumps(dict(kind="stats", shapes=VK.STATS["shapes"], errors=VK.STATS["errors"][:20])) + "\n")


if __name__ == "__main__":
    main()
