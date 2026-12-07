"""opshare: how much of a vLLM 0.33 prefill (TTFT) goes to the linear-attention op, the rest of the linear-attention layer, full
attention, MoE / FFN, collectives and the rest -- whole model, dummy weights, one process per rank.

  TP 1:   python e2e/opshare.py --model <cfg dir> --label <name> --out <jsonl> [--modes vllm,ours] [--scen chunk8k,...]
  TP n:   python -m torch.distributed.run --standalone --nproc-per-node n e2e/opshare.py ...   (vLLM external_launcher: every rank runs
          this script with the same inputs; rank r writes <out stem>.r<r>.jsonl)

Per scenario (e2e/vllm_model.py SCEN, one generate call = one prefill step: max_num_batched_tokens = the largest scenario + 64):
  1. TTFT: per mode a warm-up call, then --reps timed llm.generate calls (synchronised wall clock), modes alternating inside each rep
     (position bias); same engine settings as e2e16 (dummy weights, enforce_eager, prefix caching off, no tokenizer, max_tokens 1).
     Kimi (model_type kimi_linear): modes vllm / ours (e2e/vllm_kda.py plugin v3: copy + pad64 + CUDA graph of our call).
     GDN models (Qwen3.5 / Qwen3-Next): vLLM's own GDN prefill only ('vllm'); the backend vLLM picked is recorded.
  2. one profiled call per mode (torch.profiler, CPU + CUDA activities) with module hooks that open record_function ranges around the
     decoder layers, their linear-attention / full-attention / FFN submodules and the linear-attention op; the trace is attributed by
     e2e/opshare_attr.py (launch -> innermost range).  The profiled call runs exactly the TTFT path (same eager engine, same plugin graph).
  3. optional check pass (--check-scen) for non-vllm modes: vllm_kda.CHECK (o / state vs vLLM's own kernel, per layer).

Step rows (--rows, e2e/fair0_scen.py; 12-06 fair0): serving-like engine steps "prefill piece(s) + N decodes" (SCENARIOS_REAL.md §5.1 /
§10), all in this one engine: prefix caching off, sync scheduling, max_num_batched_tokens = --budget (15360 + 128) for every row.  Per row
the requests (16-token decoders, max_tokens = 1 fillers, the pieces' prompts; fresh random ids per (row, rep, arm)) make the scheduler
put the row's composition into step k of each llm.generate call.  Per arm: --warm warm-up calls, then --reps (rows marked long:
--reps-long) timed calls, arms alternating inside each rep; of each call only step k is timed (e2e/fair0_scen.StepRec: synchronised
around that one engine step = schedule + forward + sample + update) -> median per arm, ratio vs 'vllm'.  The scheduler's actual
composition of step k (per request: scheduled tokens, tokens computed before, prompt tokens; decode count) is compared with the row's
spec on every timed and profiled call: any mismatch -> the row is INVALID (valid false + reasons).  Plugin STATS deltas of step k per arm
(calls, routed 'ours', fallback, errors; GLM: glm_routed / glm_ckpt): a non-vllm arm with fallbacks or errors, or with no routed call
(GLM: glm_routed 0 or glm_ckpt > 0), makes the row INVALID.  Profile (--profile-modes, default every mode): the profiler runs for step k
only (started / stopped in the step hook, the step inside the opshare::generate range) -> per class ms and fractions of the step's
median time.  Progress lines 'F0PROG' (flushed) per call, profile and row (the box's stall watchdog).
GLM-5.3-Flash (architectures Glm5Next*: e2e/mtp_ablation.py build-cfg configs): e2e/glm_kda.install() routes its KDA prefill
(Glm5NextLinearAttention._flashkda_prefill, the op range) to the plugin; TileLang is blocked at boot (as vllm_model.py).

Records (JSONL): meta (model, module classes, la backend, versions, scheduler), scen (TTFT per mode), step (step rows), prof (per class
ms / fractions, top kernels, cross-check), stats.  e2e/opshare_report.py makes the tables."""
import argparse
import gzip
import json
import os
import pathlib
import shutil
import statistics
import sys
import tempfile
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")       # the engine runs in this process: hooks / patches reach the layers
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")         # no JIT sampler build (as e2e16)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fair0_scen as FS  # noqa: E402
import opshare_attr as OA  # noqa: E402
from vllm_model import SCEN  # noqa: E402

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
LA_CLASS_RE = ("GatedDeltaNet", "DeltaAttention", "DeltaNet", "KDA", "Mamba", "LinearAttention")
OP_MODULE_CLASSES = ("ChunkGatedDeltaRule",)            # nn.Module ops of the GDN layer (vLLM CustomOp)
FFN_ATTRS = ("mlp", "block_sparse_moe", "feed_forward", "moe")
ATTN_ATTRS = ("linear_attn", "self_attn", "attention", "mixer", "attn")
GDN_TYPES = ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next")


def log(*a):
    print(f"[r{RANK}]", *a, flush=True)


def bcast(obj):
    """rank 0's value on every rank (deadline / skip decisions must agree, or a rank waits in a collective forever)"""
    if WORLD == 1:
        return obj
    from vllm.distributed.parallel_state import get_world_group
    return get_world_group().broadcast_object(obj, src=0)


def family(cfg_dir):
    c = json.load(open(pathlib.Path(cfg_dir) / "config.json"))
    mt = c.get("model_type", "")
    if any(str(x).startswith("Glm5Next") for x in c.get("architectures") or []):
        return "glm", c                    # GLM-5.3-Flash: KDA through e2e/glm_kda.py (its own patch site), plugin modes as Kimi
    return ("kda" if mt == "kimi_linear" else "gdn" if mt in GDN_TYPES else "other"), c


def prog(*a):
    """a progress line for the box's stall watchdog (it kills a run that prints none for 150 s after its first)"""
    print(f"[r{RANK}] F0PROG {time.strftime('%H:%M:%S')}", *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------- module ranges
def _is_la(m):
    n = type(m).__name__
    return any(s.lower() in n.lower() for s in LA_CLASS_RE)


def find_layers(model):
    """(name of the decoder stack module, its layers): the longest ModuleList named *layers whose members have an attention-like child"""
    import torch.nn as nn
    best = None
    for name, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and name.split(".")[-1] == "layers" and len(m) > 0:
            if any(getattr(m[0], a, None) is not None for a in ATTN_ATTRS):
                if best is None or len(m) > len(best[1]):
                    best = (name, m)
    if best is None:
        raise RuntimeError("no decoder layer list found")
    stack_name = best[0].rsplit(".", 1)[0] if "." in best[0] else ""
    return stack_name, best[1]


def describe(model):
    """module classes, layer counts and the linear-attention prefill backend vLLM chose (runs on the worker: llm.apply_model)"""
    stack, layers = find_layers(model)
    d = dict(model_class=type(model).__name__, stack=stack, n_layers=len(layers), la=0, attn=0, ffn=0, la_cls={}, attn_cls={}, ffn_cls={},
             la_backend={}, op_modules=0)
    for lyr in layers:
        for a in ATTN_ATTRS:
            m = getattr(lyr, a, None)
            if m is None:
                continue
            k = "la" if _is_la(m) else "attn"
            d[k] += 1
            d[k + "_cls"][type(m).__name__] = d[k + "_cls"].get(type(m).__name__, 0) + 1
            for attr in (("kda_prefill_backend", "gdn_prefill_backend", "prefill_backend") if k == "la" else ()):
                v = getattr(m, attr, None)
                if v is not None:
                    d["la_backend"][f"{type(m).__name__}.{attr}"] = str(v)
            break
        for a in FFN_ATTRS:
            m = getattr(lyr, a, None)
            if m is not None:
                d["ffn"] += 1
                d["ffn_cls"][type(m).__name__] = d["ffn_cls"].get(type(m).__name__, 0) + 1
                q = getattr(getattr(m, "experts", None), "quant_method", None)
                if q is not None:
                    d["moe_method"] = type(q).__name__
                break
    for _, m in model.named_modules():
        if type(m).__name__ in OP_MODULE_CLASSES:
            d["op_modules"] += 1
            v = getattr(m, "gdn_prefill_backend", None)
            if v is not None:
                d["la_backend"]["ChunkGatedDeltaRule.gdn_prefill_backend"] = str(v)
    return d


_HANDLES = []


def install_ranges(model):
    """forward pre / post hooks that open / close a record_function range per module class (idempotent per call; remove_ranges undoes)"""
    from torch.autograd.profiler import record_function
    stack, layers = find_layers(model)
    seen = set()

    def add(m, name):
        if id(m) in seen:
            return
        seen.add(id(m))
        st = []

        def pre(mod, args):
            rf = record_function(name)
            rf.__enter__()
            st.append(rf)

        def post(mod, args, out):
            if st:
                st.pop().__exit__(None, None, None)
        _HANDLES.append(m.register_forward_pre_hook(pre))
        _HANDLES.append(m.register_forward_hook(post, always_call=True))

    for lyr in layers:
        add(lyr, "opshare::layer")
        for a in ATTN_ATTRS:
            m = getattr(lyr, a, None)
            if m is not None:
                add(m, "opshare::la_mod" if _is_la(m) else "opshare::attn")
                break
        for a in FFN_ATTRS:
            m = getattr(lyr, a, None)
            if m is not None:
                add(m, "opshare::ffn")
                break
    if stack:
        add(model.get_submodule(stack), "opshare::model")
    for _, m in model.named_modules():
        if type(m).__name__ in OP_MODULE_CLASSES:
            add(m, "opshare::la_op")
    return len(_HANDLES)


def remove_ranges(model=None):
    while _HANDLES:
        _HANDLES.pop().remove()
    return 0


_WRAPPED = {}


def wrap_op_functions(fam, ninja):
    """the op range around the prefill FUNCTION vLLM calls (looked up at call time from its module): KDA chunk_kda_with_fused_gate
    (after vllm_kda.install(): the plugin = ours / vllm / check), GDN fi_ / fla_chunk_gated_delta_rule (paths that bypass the
    ChunkGatedDeltaRule module).  Ranges only record while the profiler runs.  ninja 'lazy': the venv's bin goes on PATH at the first GDN
    op call (after the MoE backend was chosen: e2e17's cubin-download trap), for FlashInfer's GDN JIT if it needs it."""
    from torch.autograd.profiler import record_function

    def wrap(mod, attr, first=None):
        f = getattr(mod, attr, None)
        if f is None or getattr(f, "_opshare", False):
            return False
        done = [False]

        def w(*a, **k):
            if first is not None and not done[0]:
                done[0] = True
                first()
            with record_function("opshare::la_op"):
                return f(*a, **k)
        w._opshare = True
        w.__wrapped__ = f
        setattr(mod, attr, w)
        _WRAPPED[f"{mod.__name__}.{attr}"] = True
        return True

    if fam == "kda":
        import vllm.models.kimi_k3.nvidia.ops.third_party.kda as KDA
        wrap(KDA, "chunk_kda_with_fused_gate")
    if fam == "glm":                       # the method glm_kda patched (vllm mode: FlashKDA inside it; plugin modes: vllm_kda.patched)
        from vllm.models.glm5next.common.kda import Glm5NextLinearAttention as GL
        f = GL._flashkda_prefill
        if not getattr(f, "_opshare", False):
            def wm(self, *a, **k):
                with record_function("opshare::la_op"):
                    return f(self, *a, **k)
            wm._opshare = True
            wm.__wrapped__ = f
            GL._flashkda_prefill = wm
            _WRAPPED["Glm5NextLinearAttention._flashkda_prefill"] = True
    if fam == "gdn":
        import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as Q
        first = None
        if ninja == "lazy":
            import vllm_kda as VK
            first = VK._ninja_on_path
        for attr in ("fi_chunk_gated_delta_rule", "fla_chunk_gated_delta_rule"):
            wrap(Q, attr, first)
    return sorted(_WRAPPED)


NOCP = [False]
NOCP_MAP = {}


def nocp_spec(spec):
    """mode 'ours:nocp': the arm the plugin can reuse + graph instead of a non-route world (cp: / sf: / ph: / cph:), which vllm_kda
    rebuilds on every layer call (G4: 0.8-1.4 ms host per fresh call).  cp:<split>_<arm> -> route:<arm> (the arm the CP runs per piece)
    when it is an arms.json arm, any other non-route world -> route:k8dhs."""
    from kda_b200 import arms as AR
    if spec is None or AR.arm(spec)["world"] == "route":
        return spec
    if spec.startswith("cp:") and "_" in spec:
        r = "route:" + spec[3:].split("_", 1)[1]
        if r in AR.ARMS:
            return r
    return "route:k8dhs"


def install_nocp():
    """wrap pack_inputs.padded_route (vllm_kda._ours_v3 looks it up at call time): with NOCP on, a call whose routed arm is not a route
    world gets nocp_spec's arm"""
    import pack_inputs as PK
    if getattr(PK.padded_route, "_opshare", False):
        return
    orig = PK.padded_route

    def pr(lens, H, pad=64):
        plens, spec = orig(lens, H, pad)
        if not NOCP[0]:
            return plens, spec
        from kda_b200 import arms as AR
        from ops import resolve_spec
        s0 = spec or AR.route_batch(list(plens), H, True) or resolve_spec(list(plens), H)
        s1 = nocp_spec(s0)
        NOCP_MAP[f"H{H} {len(lens)}x{sum(lens)}"] = f"{s0} -> {s1}"
        return plens, s1
    pr._opshare = True
    PK.padded_route = pr


# ---------------------------------------------------------------------------------------------------------------------- one profile
def _export(prof, keep_trace=None):
    """chrome trace of a finished profile -> opshare_attr attribution (+ the gz trace kept if asked)"""
    t0 = time.perf_counter()
    fd, tmp = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    prof.export_chrome_trace(tmp)
    res, rows = OA.attribute(OA.load(tmp))
    res["export_s"] = round(time.perf_counter() - t0, 2)
    if keep_trace:
        with open(tmp, "rb") as fi, gzip.open(keep_trace, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        res["trace"] = os.path.basename(keep_trace)
    os.unlink(tmp)
    return res, rows


def profiled_call(llm, prompts, sp, keep_trace=None):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    llm.apply_model(install_ranges)
    try:
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False, with_stack=False) as prof:
            t = time.perf_counter()
            with record_function(OA.GEN):
                llm.generate(prompts, sp, use_tqdm=False)
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t) * 1e3
    finally:
        llm.apply_model(remove_ranges)
    res, rows = _export(prof, keep_trace)
    res["prof_call_ms"] = round(wall, 3)
    return res, rows


def _rle(xs):
    """[1, 1, 1, 2048] -> [[1, 3], [2048, 1]] (KDA call lens in the records)"""
    out = []
    for x in xs or ():
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="dir with config.json (dummy weights)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="vllm")
    ap.add_argument("--scen", default=None, help="single-step SCEN rows (one generate call = one prefill step); default "
                    "chunk8k,chunk16k,mixu8k,chunk2k without --rows, none with --rows")
    ap.add_argument("--rows", default="", help="step rows (e2e/fair0_scen.py ORDER), comma list or 'all'")
    ap.add_argument("--budget", type=int, default=FS.C_DEF, help="step rows: max_num_batched_tokens (the one budget of every row)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--reps-long", type=int, default=2, help="timed reps of the step rows marked long (agent2k_ctx128k_d32)")
    ap.add_argument("--warm", type=int, default=2, help="step rows: warm-up calls per arm (the plugin graphs a shape on its 2nd call)")
    ap.add_argument("--profile", type=int, default=1, help="profiled calls per (scenario / row, profiled mode); 0 = TTFT only")
    ap.add_argument("--profile-modes", default="", help="the modes that get profiled calls ('' = every mode)")
    ap.add_argument("--keep-trace", default="chunk8k", help="scenarios / rows whose full chrome trace is kept (gz)")
    ap.add_argument("--check-scen", default="", help="scenarios with a check pass for the non-vllm modes (vllm_kda.CHECK)")
    ap.add_argument("--check-scale", type=float, default=1.0)
    ap.add_argument("--eager", type=int, default=1)
    ap.add_argument("--gpu-mem", type=float, default=0.7)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--max-seqs", type=int, default=32, help="max_num_seqs (raised to what the step rows need)")
    ap.add_argument("--sync-sched", type=int, default=-1, help="1: async_scheduling=False (clean step times), 0: vLLM's default, "
                    "-1 (default): 1 with --rows, else 0")
    ap.add_argument("--attn-backend", default="", help="vLLM attention backend (LLM(attention_backend=...)); step rows run MLA decode: "
                    "CUTLASS_MLA on B200 (FLASHINFER_MLA JIT-builds with ninja), TRITON_MLA on a 5090; '' = vLLM's choice")
    ap.add_argument("--deadline", type=float, default=0, help="epoch: no new scenario / row / rep / profile after it")
    ap.add_argument("--prof-reserve", type=float, default=25, help="s a profiled call + export needs (skip the profile if less is left)")
    ap.add_argument("--cache", default="", help="kda_b200 kernel cache tarball(s) (ours)")
    ap.add_argument("--ninja", default="lazy", choices=("lazy", "never"), help="GDN models: venv bin on PATH at the first GDN op call")
    ap.add_argument("--mm-off", action="store_true", help="multimodal arch: limit_mm_per_prompt 0 (text-only cfgs need nothing)")
    ap.add_argument("--tiny", action="store_true", help="Kimi: vllm_model.tiny_dir (4 layers, 16 experts) for plumbing checks")
    a = ap.parse_args()
    fam, cfg = family(a.model)
    if fam == "glm" and os.environ.get("KDA_BLOCK_TILELANG", "1") == "1" and "tilelang" not in sys.modules:
        # GLM boot: vLLM's JIT monitor imports tilelang, whose apache-tvm-ffi aborts against the CuTe-DSL pin (vllm_model.py, mtp_ablation.py)
        sys.modules["tilelang"] = None
    import torch
    if WORLD > 1:
        torch.cuda.set_device(LOCAL)
    modes = [m for m in a.modes.split(",") if m]
    prof_modes = [m for m in (a.profile_modes.split(",") if a.profile_modes else modes) if m in modes]
    rows = FS.row_names(a.rows) if a.rows else []
    if a.scen is None:
        a.scen = "" if rows else "chunk8k,chunk16k,mixu8k,chunk2k"
    scen = [s for s in a.scen.split(",") if s]
    if rows:
        if a.budget != FS.C_DEF:
            FS.ROWS = FS.build_rows(a.budget)
        for n in rows:                     # the spec and the simulator must agree before anything is booted
            pred, _ = FS.predict(FS.ROWS[n], a.budget)
            if not pred or not FS.same(pred, FS.ROWS[n].want):
                raise SystemExit(f"row {n}: simulated step {FS.ROWS[n].k} = {FS.short(pred)} != spec {FS.short(FS.ROWS[n].want)}")
        big = [s for s in scen if sum(SCEN[s]) > (a.chunk or a.budget)]
        if big:
            raise SystemExit(f"SCEN rows {big} exceed the step budget {a.chunk or a.budget}: they would not be one step")
        if set(scen) & set(rows):
            raise SystemExit(f"{sorted(set(scen) & set(rows))} both in --scen and --rows (different scenarios, same name)")
    if not scen and not rows:
        raise SystemExit("nothing to run: --scen / --rows")
    out_path = pathlib.Path(a.out)
    if WORLD > 1:
        out_path = out_path.with_name(out_path.stem + f".r{RANK}" + out_path.suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = open(out_path, "a")
    label = a.label or pathlib.Path(a.model).name
    t_start = time.time()

    def emit(rec):
        rec = dict(dict(kind=rec.get("kind")), **rec, label=label, tp=WORLD, rank=RANK)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps({k: v for k, v in rec.items() if k not in ("top", "xcheck", "kda_lens", "kda_lens_pred", "comp_actual")
                          and not k.endswith("_all")})[:900], flush=True)

    VK = GK = None
    if fam in ("kda", "glm"):
        import vllm_kda as VK
        if "ours" in ",".join(modes):
            from kda_b200 import jit
            jit.install()
            for c in a.cache.split(","):
                if c:
                    log(json.dumps(jit.cache_install(c))[:400])
            jit.install_hook("run")
        if fam == "glm":
            import glm_kda as GK           # patches Glm5NextLinearAttention._flashkda_prefill and runs VK.install()
            GK.install()
        else:
            VK.install()
    elif any(m != "vllm" for m in modes):
        raise SystemExit(f"modes {modes}: only 'vllm' exists for {fam} models (no plugin)")
    wrapped = wrap_op_functions(fam, a.ninja)
    from vllm import LLM, SamplingParams
    model = a.model
    if a.tiny and fam == "kda":
        from vllm_model import tiny_dir
        model = tiny_dir(a.model, out_path.parent / f"{label}_tiny")
    R = {n: FS.ROWS[n] for n in rows}
    mx = max([sum(SCEN[s]) for s in scen] + [r.max_len() for r in R.values()] + [0])
    chunk = a.chunk or (a.budget if rows else mx + 64)
    max_seqs = max([a.max_seqs] + [r.max_seqs(a.budget) + 8 for r in R.values()])
    sync = bool(rows) if a.sync_sched < 0 else bool(a.sync_sched)
    kw = {}
    if WORLD > 1:
        kw["distributed_executor_backend"] = "external_launcher"
    if a.mm_off:
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if sync:
        kw["async_scheduling"] = False
    if a.attn_backend:
        kw["attention_backend"] = a.attn_backend
    t0 = time.time()
    llm = LLM(model=model, trust_remote_code=True, load_format="dummy", skip_tokenizer_init=True, tensor_parallel_size=WORLD,
              max_model_len=max(mx, 4096) + 64, max_num_batched_tokens=chunk, max_num_seqs=max_seqs,
              enable_prefix_caching=False, enforce_eager=bool(a.eager), gpu_memory_utilization=a.gpu_mem, seed=0, **kw)
    boot = time.time() - t0
    prog(f"boot done {boot:.0f} s")
    if WORLD > 1 and fam in ("kda", "glm") and not shutil.which("ninja"):
        # opshare2 (12-05): at TP > 1 vLLM's first all-reduce JITs FlashInfer's comm module (trtllm_mnnvl_ar), which needs ninja.
        # The MoE backend is chosen during LLM() above, so putting the venv bin on PATH now cannot flip it (the e2e17 hazard).
        _vb = os.path.dirname(sys.executable)
        if os.path.exists(os.path.join(_vb, "ninja")):
            os.environ["PATH"] = _vb + os.pathsep + os.environ.get("PATH", "")
    sr = FS.StepRec(llm, window=OA.GEN) if rows else None
    if rows and not sr.ok:
        raise SystemExit("step rows: no engine-core step hook (VLLM_ENABLE_V1_MULTIPROCESSING must be 0)")
    sched = None
    if rows:
        sc = sr.core.scheduler
        scfg = llm.llm_engine.vllm_config.scheduler_config
        ccfg = llm.llm_engine.vllm_config.cache_config
        sched = dict(max_num_scheduled_tokens=sc.max_num_scheduled_tokens, max_num_batched_tokens=scfg.max_num_batched_tokens,
                     long_prefill_token_threshold=scfg.long_prefill_token_threshold, async_scheduling=scfg.async_scheduling,
                     chunked_prefill=scfg.enable_chunked_prefill, prefill_interval=getattr(sc, "local_prefill_interval", None),
                     aligned_split=getattr(sc, "need_mamba_block_aligned_split", None), mamba_cache_mode=getattr(ccfg, "mamba_cache_mode", None),
                     prefix_caching=ccfg.enable_prefix_caching, max_num_running_reqs=sc.max_num_running_reqs,
                     step_fn=sr.orig_step, batch_queue=getattr(sr.core, "batch_queue", None) is not None)
        sched["sim_assumptions_ok"] = (sched["max_num_scheduled_tokens"] == a.budget and not sched["long_prefill_token_threshold"]
                                       and not sched["async_scheduling"] and not sched["aligned_split"] and not sched["prefix_caching"]
                                       and sched["prefill_interval"] in (None, 1) and not sched["batch_queue"] and sched["chunked_prefill"])
        if not sched["sim_assumptions_ok"]:
            log("!! scheduler differs from fair0_scen.simulate's assumptions -- step rows will likely be INVALID:", sched)
    desc = llm.apply_model(describe)[0]
    import vllm
    try:
        import flashinfer
        fiv = flashinfer.__version__
    except Exception:  # noqa: BLE001
        fiv = None
    emit(dict(kind="meta", model=str(model), family=fam, model_type=cfg.get("model_type"), arch=(cfg.get("architectures") or [None])[0],
              boot_s=round(boot, 1), torch=torch.__version__, vllm=vllm.__version__, flashinfer=fiv, gpu=torch.cuda.get_device_name(),
              n_gpu_visible=torch.cuda.device_count(), chunk=chunk, eager=a.eager, modes=modes, wrapped=wrapped, desc=desc,
              path_ninja=shutil.which("ninja"), rows=rows, scen=scen, budget=a.budget if rows else None, sync_sched=sync,
              attn_backend=a.attn_backend or "auto", max_num_seqs=max_seqs, max_model_len=max(mx, 4096) + 64, sched=sched,
              profile_modes=prof_modes, glm=fam == "glm", v2_runner=getattr(llm.llm_engine.vllm_config, "use_v2_model_runner", None), tilelang_blocked=sys.modules.get("tilelang", 0) is None,
              pd=getattr(VK, "PD", None), small_h=getattr(VK, "SMALL_H", None), split_rule=getattr(VK, "SPLIT_RULE", None)))
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False)
    g = torch.Generator().manual_seed(0)
    gen = torch.Generator().manual_seed(1)                 # step rows' token ids (fresh per call); SCEN rows keep generator g
    rows_out = gzip.open(out_path.with_name(out_path.stem + "_rows.jsonl.gz"), "at")
    chk = {s for s in a.check_scen.split(",") if s}

    def set_mode(m):
        if VK is not None:
            VK.MODE = "ours" if m == "ours:nocp" else m
            NOCP[0] = m == "ours:nocp"

    def block(ms, s, lens, prompts, rec):
        """check (non-vllm modes, if asked), 2 warm-ups per mode, --reps alternating timed calls, the profiled calls"""
        if VK is not None and s in chk:
            VK.CHECK_SCALE = a.check_scale
            for cm in [m for m in ms if m != "vllm"]:
                set_mode(cm)
                VK.CHECK = True
                VK.STATS["check"].clear()
                llm.generate(prompts, sp, use_tqdm=False)
                llm.generate(prompts, sp, use_tqdm=False)     # the second pass meets the reused / graphed paths
                VK.CHECK = False
                ch = VK.STATS["check"]
                sfx = "" if cm == "ours" else "_" + cm.replace(":", "_")
                rec["check_o_rel_max" + sfx] = max((c["o_rel"] for c in ch), default=None)
                rec["check_state_rel_max" + sfx] = max((c["state_rel"] or 0 for c in ch), default=None)
                rec["check_n" + sfx] = len(ch)
                rec["check_paths" + sfx] = sorted({str(c.get("path")) for c in ch})
                prog(f"scen {s} check {cm}")
        times = {m: [] for m in ms}
        before = dict(VK.STATS) if VK is not None else {}
        before_err = len(VK.STATS["errors"]) if VK is not None else 0
        tw = time.time()
        for m in ms:                                       # warm-up (JIT / autotune / plans / graph capture of ours on its 2nd call)
            set_mode(m)
            llm.generate(prompts, sp, use_tqdm=False)
            llm.generate(prompts, sp, use_tqdm=False)
            prog(f"scen {s} warm {m}")
        rec["warm_s_" + "_".join(x.replace(":", "_") for x in ms)] = round(time.time() - tw, 2)
        for r in range(a.reps):
            for m in (ms if r % 2 == 0 else ms[::-1]):
                set_mode(m)
                torch.cuda.synchronize()
                t = time.perf_counter()
                llm.generate(prompts, sp, use_tqdm=False)
                torch.cuda.synchronize()
                times[m].append((time.perf_counter() - t) * 1e3)
            prog(f"scen {s} rep {r + 1}/{a.reps}")
        rec.update({f"ms_{m}": round(statistics.median(v), 3) for m, v in times.items() if v})
        rec.update({f"ms_{m}_all": [round(x, 3) for x in v] for m, v in times.items()})
        if VK is not None:
            sfx = "" if ms != ["ours:nocp"] else "_nocp"
            rec.update({"ours_calls" + sfx: VK.STATS["ours"] - before.get("ours", 0),
                        "fallbacks" + sfx: VK.STATS["fallback"] - before.get("fallback", 0),
                        "graphed" + sfx: VK.STATS.get("graphed", 0) - before.get("graphed", 0),
                        "errors" + sfx: VK.STATS["errors"][before_err:][:3], "nocp_map": dict(NOCP_MAP)})
            if GK is not None:
                rec["glm_stats" + sfx] = dict(GK.STATS)
        for m in [x for x in ms if x in prof_modes]:
            for p in range(a.profile):
                if bcast(bool(a.deadline) and time.time() > a.deadline - a.prof_reserve):
                    log("deadline: no profile for", s, m)
                    break
                set_mode(m)
                keep = None
                if s in a.keep_trace.split(",") and p == 0:
                    keep = str(out_path.with_name(f"trace_{label}_tp{WORLD}_{s}_{m.replace(':', '_')}.r{RANK}.json.gz"))
                prog(f"scen {s} profile {m} start")
                res, rows_ = profiled_call(llm, prompts, sp, keep)
                prog(f"scen {s} profile {m} done (export {res.get('export_s')} s)")
                res.update(kind="prof", scen=s, mode=m, rep=p, T=sum(lens), B=len(lens), ttft_ms=rec.get(f"ms_{m}"))
                if res.get("ttft_ms"):
                    tt = res["ttft_ms"]
                    res["frac_ttft"] = {c: round(v / tt, 4) for c, v in res["ms"].items()}
                    res["frac_ttft"]["gap"] = round((tt - res["busy_ms"]) / tt, 4)
                emit(res)
                rows_out.write(json.dumps(dict(label=label, tp=WORLD, rank=RANK, scen=s, mode=m, rep=p, rows=rows_)) + "\n")
                rows_out.flush()

    # ------------------------------------------------------------------------------------------------------------ step rows
    def snap():
        """the plugin's integer counters (+ the error count; GLM: glm_kda's counters)"""
        d = {}
        if VK is not None:
            d = {k: v for k, v in VK.STATS.items() if isinstance(v, int) and not isinstance(v, bool)}
            d["errors_n"] = len(VK.STATS["errors"])
        if GK is not None:
            d.update({k: v for k, v in GK.STATS.items() if isinstance(v, int) and not k.endswith("_max")})
        return d

    def delta(s0, s1):
        if s0 is None or s1 is None:
            return {}
        d = {k: v - s0.get(k, 0) for k, v in s1.items() if v != s0.get(k, 0) and k != "errors_n"}
        if VK is not None and s1.get("errors_n", 0) > s0.get("errors_n", 0):
            d["errors"] = VK.STATS["errors"][s0["errors_n"]:s1["errors_n"]][:3]
        return d

    def pre(i):                                            # the KDA call lens the plugin reads (non-vllm arms), per step
        VK._LENS[0] = VK._LENS[1] = None

    def post(i):
        return dict(kda_lens=_rle(VK._LENS[1])) if VK._LENS[1] is not None else {}

    def row_call(m, row, sps, prof=None):
        """one llm.generate of the row's requests (fresh ids) in mode m; step row.k timed (and profiled if prof)"""
        set_mode(m)
        prompts = [dict(prompt_token_ids=torch.randint(10, 4000, (r.plen,), generator=gen).tolist()) for r in row.reqs]
        s0 = snap()
        sr.arm(row.k, prof=prof, snap=snap, pre=pre if VK is not None else None, post=post if VK is not None else None)
        try:
            torch.cuda.synchronize()
            t = time.perf_counter()
            llm.generate(prompts, sps, use_tqdm=False)
            torch.cuda.synchronize()
            gms = (time.perf_counter() - t) * 1e3
        finally:
            steps = sr.disarm()
        tg = next((x for x in steps if x.get("target")), None)
        return dict(steps=steps, tg=tg, gen_ms=gms, gen_d=delta(s0, snap()), n_steps=len(steps),
                    comp=FS.comp_of(tg["sched"]) if tg else None, ms=tg["ms"] if tg else None,
                    step_d=delta(tg["s0"], tg["s1"]) if tg else {})

    def row_block(name, ms, rec):
        row = R[name]
        reps = a.reps_long if row.long else a.reps
        sps = [SamplingParams(max_tokens=r.max_tokens, temperature=0.0, ignore_eos=True, detokenize=False) for r in row.reqs]
        bad = rec.setdefault("invalid", [])
        est = {}
        tw = time.time()
        for m in ms:                                       # warm-up: JIT / autotune / plans / the plugin's graph on a shape's 2nd call
            for w in range(a.warm):
                t = time.time()
                c = row_call(m, row, sps)
                est[m] = time.time() - t
                if c["comp"] is None or not FS.same(c["comp"], row.want):
                    rec.setdefault("warm_comp_bad", []).append(f"{m}: {FS.short(c['comp'])}")
                prog(f"row {name} warm {m} {w + 1}/{a.warm}: generate {c['gen_ms']:.1f} ms, step {row.k} {c['ms'] or 0:.2f} ms "
                     f"({c['n_steps']} steps)")
        rec["warm_s_" + "_".join(x.replace(":", "_") for x in ms)] = round(time.time() - tw, 2)
        times, gms = {m: [] for m in ms}, {m: [] for m in ms}
        comps = {m: [] for m in ms}
        st_step = {m: {} for m in ms}
        st_gen = {m: {} for m in ms}
        lens_seen = {}
        nsteps = set()

        def acc(d, x):
            for k, v in x.items():
                if k == "errors":
                    d.setdefault("errors", []).extend(v[: max(0, 3 - len(d.get("errors", [])))])
                elif isinstance(v, int):
                    d[k] = d.get(k, 0) + v

        for r in range(reps):
            if bcast(bool(a.deadline) and time.time() + sum(est.get(m, 0) for m in ms) > a.deadline):
                log("deadline: row", name, "stops after", r, "reps")
                rec["deadline_cut_at_rep"] = r
                break
            for m in (ms if r % 2 == 0 else ms[::-1]):
                t = time.time()
                c = row_call(m, row, sps)
                est[m] = time.time() - t
                nsteps.add(c["n_steps"])
                gms[m].append(c["gen_ms"])
                acc(st_gen[m], c["gen_d"])
                if c["tg"] is None:
                    bad.append(f"{m} rep {r}: step {row.k} never ran ({c['n_steps']} steps)")
                    rec["comp_bad"] = rec.get("comp_bad", 0) + 1
                    continue
                times[m].append(c["ms"])
                acc(st_step[m], c["step_d"])
                if c["comp"] not in comps[m]:
                    comps[m].append(c["comp"])
                if not FS.same(c["comp"], row.want):
                    bad.append(f"{m} rep {r}: step {row.k} = {FS.short(c['comp'])} != {FS.short(row.want)}")
                    rec["comp_bad"] = rec.get("comp_bad", 0) + 1
                if m not in lens_seen and any("kda_lens" in x for x in c["steps"]):
                    lens_seen[m] = [x.get("kda_lens") for x in c["steps"]]
            prog(f"row {name} rep {r + 1}/{reps}: step ms " + " ".join(f"{m} {times[m][-1]:.2f}" for m in ms if times[m]))
        for m in ms:
            if times[m]:
                rec[f"ms_{m}"] = round(statistics.median(times[m]), 3)
                rec[f"gen_ms_{m}"] = round(statistics.median(gms[m]), 3)
            rec[f"ms_{m}_all"] = [round(x, 3) for x in times[m]]
            rec[f"reps_{m}"] = len(times[m])
            if not times[m]:
                bad.append(f"{m}: no timed step")
        rec.setdefault("comp_actual", {}).update(comps)
        rec.setdefault("n_steps", []).extend(sorted(nsteps - set(rec.get("n_steps", []))))
        rec.setdefault("stats_step", {}).update(st_step)
        rec.setdefault("stats_gen", {}).update(st_gen)
        if lens_seen:
            rec.setdefault("kda_lens", {}).update(lens_seen)
            pred = rec["kda_lens_pred"]
            rec.setdefault("kda_lens_ok", {}).update({m: v == pred for m, v in lens_seen.items()})
        for m in ms:                                       # validity of the non-vllm arms (counted in the measured step only)
            if m == "vllm" or not times[m]:
                continue
            d = st_step[m]
            if d.get("fallback", 0):
                bad.append(f"{m}: {d['fallback']} fallback(s) in step {row.k}")
            if d.get("errors"):
                bad.append(f"{m}: errors {d['errors'][:2]}")
            if fam == "kda" and not d.get("ours", 0):
                bad.append(f"{m}: no routed plugin call in step {row.k}")
            if fam == "glm" and (not d.get("glm_routed", 0) or d.get("glm_ckpt", 0)):
                bad.append(f"{m}: glm_routed {d.get('glm_routed', 0)} glm_ckpt {d.get('glm_ckpt', 0)} in step {row.k}")
        if GK is not None:
            rec.setdefault("glm_stats", {}).update({m: dict(dict(glm_routed=0, glm_ckpt=0), **{k: v for k, v in st_step[m].items()
                                                                                             if k.startswith("glm_")}) for m in ms})
            rec["glm_stats_cum"] = dict(GK.STATS)
        for m in [x for x in ms if x in prof_modes]:       # the measured step only, under the profiler
            for p in range(a.profile):
                if bcast(bool(a.deadline) and time.time() > a.deadline - a.prof_reserve - est.get(m, 0)):
                    log("deadline: no profile for", name, m)
                    rec.setdefault("prof_skipped", []).append(m)
                    break
                keep = None
                if name in a.keep_trace.split(",") and p == 0:
                    keep = str(out_path.with_name(f"trace_{label}_tp{WORLD}_{name}_{m.replace(':', '_')}.r{RANK}.json.gz"))
                prog(f"row {name} profile {m} start")
                from torch.profiler import ProfilerActivity, profile
                prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False, with_stack=False)
                llm.apply_model(install_ranges)
                try:
                    c = row_call(m, row, sps, prof=prof)
                finally:
                    llm.apply_model(remove_ranges)
                if c["tg"] is None:
                    bad.append(f"{m} profile: step {row.k} never ran")
                    rec["comp_bad"] = rec.get("comp_bad", 0) + 1
                    prog(f"row {name} profile {m} failed")
                    continue
                res, rows_ = _export(prof, keep)
                ok = FS.same(c["comp"], row.want)
                if not ok:
                    bad.append(f"{m} profile: step {row.k} = {FS.short(c['comp'])} != {FS.short(row.want)}")
                    rec["comp_bad"] = rec.get("comp_bad", 0) + 1
                tt = rec.get(f"ms_{m}")
                res.update(kind="prof", scen=name, row=name, step=True, k=row.k, mode=m, rep=p, T=c["comp"]["tok"], B=c["comp"]["n_seq"],
                           ttft_ms=tt, step_ms=tt, prof_call_ms=round(c["ms"], 3), comp_ok=ok, comp=FS.short(c["comp"]),
                           prof_stats=c["step_d"])
                if tt:
                    res["frac_step"] = {cl: round(v / tt, 4) for cl, v in res["ms"].items()}
                    res["frac_step"]["gap"] = round((tt - res["busy_ms"]) / tt, 4)
                if p == 0:
                    rec[f"share_{m}"] = dict(frac_step=res.get("frac_step"), frac_busy=res.get("frac_busy"), busy_ms=res["busy_ms"],
                                             wall_ms=res.get("wall_ms"), ms=res["ms"], prof_step_ms=res["prof_call_ms"])
                emit(res)
                rows_out.write(json.dumps(dict(label=label, tp=WORLD, rank=RANK, scen=name, mode=m, rep=p, rows=rows_)) + "\n")
                rows_out.flush()
                prog(f"row {name} profile {m} done (export {res['export_s']} s, busy {res['busy_ms']:.2f} ms)")

    alt = [m for m in modes if m != "ours:nocp"]
    seq = [m for m in modes if m == "ours:nocp"]
    if seq:
        install_nocp()
    for name in rows:
        if VK is not None:
            VK.reset()
        if bcast(bool(a.deadline) and time.time() > a.deadline):
            log("deadline: stop before row", name)
            prog(f"deadline: stop before row {name}")
            break
        row = R[name]
        prog(f"row {name} start (k {row.k}, {len(row.reqs)} requests, reps {a.reps_long if row.long else a.reps})")
        pred, pcomps = FS.predict(row, a.budget)
        rec = dict(kind="step", row=name, scen=name, k=row.k, n_dec=row.n_dec, budget=a.budget, long=row.long, note=row.note,
                   comp_want=row.want, comp_pred=pred, comp_pred_steps=[FS.short(c) for c in pcomps], n_steps_pred=len(pcomps),
                   kda_lens_pred=[_rle(FS.kda_call(c, 1)["lens"]) if c["n_dec"] < c["n_seq"] else None for c in pcomps],
                   T=pred["tok"], B=pred["n_seq"], lens=[1] * pred["n_dec"] + [p[0] for p in pred["pieces"]], invalid=[])
        tr = time.time()
        row_block(name, alt, rec)
        for m in seq:                                      # isolated: the plugin's per-shape cache is keyed without the arm
            if bcast(bool(a.deadline) and time.time() > a.deadline - 2 * a.prof_reserve):
                log("deadline: no", m, "block for", name)
                break
            VK.reset()
            row_block(name, [m], rec)
            VK.reset()
        for m in modes:
            if m != "vllm" and rec.get("ms_vllm") and rec.get(f"ms_{m}"):
                rec[f"ratio_{m.replace(':', '_')}_vllm"] = round(rec[f"ms_{m}"] / rec["ms_vllm"], 4)
        rec["comp_ok"] = not rec.get("comp_bad") and any(rec.get(f"reps_{m}") for m in modes)
        rec["valid"] = not rec["invalid"]
        rec["row_s"] = round(time.time() - tr, 1)
        emit(rec)
        prog(f"row {name} end: {'VALID' if rec['valid'] else 'INVALID'} in {rec['row_s']} s; "
             + " ".join(f"{m} {rec.get('ms_' + m)}" for m in modes))
    for s in scen:
        if VK is not None:
            VK.reset()
        lens = SCEN[s]
        prompts = [dict(prompt_token_ids=torch.randint(10, 4000, (n,), generator=g).tolist()) for n in lens]
        if bcast(bool(a.deadline) and time.time() > a.deadline):
            log("deadline: stop before", s)
            prog(f"deadline: stop before scen {s}")
            break
        prog(f"scen {s} start")
        rec = dict(kind="scen", scen=s, lens=lens, T=sum(lens))
        block(alt, s, lens, prompts, rec)
        for m in seq:                                      # isolated: the plugin's per-shape cache is keyed without the arm
            if bcast(bool(a.deadline) and time.time() > a.deadline - 2 * a.prof_reserve):
                log("deadline: no", m, "block for", s)
                break
            VK.reset()
            block([m], s, lens, prompts, rec)
            VK.reset()
        for m in modes:
            if m != "vllm" and rec.get("ms_vllm") and rec.get(f"ms_{m}"):
                rec[f"ratio_{m.replace(':', '_')}_vllm"] = round(rec[f"ms_{m}"] / rec["ms_vllm"], 4)
        emit(rec)
        prog(f"scen {s} end")
    rows_out.close()
    if VK is not None:
        emit(dict(kind="stats", shapes=VK.STATS["shapes"], errors=VK.STATS["errors"][:20], fallback=VK.STATS["fallback"],
                  ours=VK.STATS["ours"], glm=dict(GK.STATS) if GK is not None else None))
    emit(dict(kind="end", wall_s=round(time.time() - t0, 1)))
    prog("end")
    out.close()


if __name__ == "__main__":
    main()
