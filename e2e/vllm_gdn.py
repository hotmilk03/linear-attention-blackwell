"""Run vLLM 0.33's GDN prefill (Qwen3.5 / Qwen3-Next, QwenGatedDeltaNetAttention) through kda_b200 -- the GDN twin of e2e/vllm_kda.py.
Plan, model and decision rules: ksc/plan/gdn/GDN_E2E.md.

What vLLM calls (qwen_gdn_linear_attn._forward_core, prefill): fused_post_conv_prep (one Triton kernel: q / k [T, H_qk, 128] l2-normalised,
v [T, H_v, 128], g [T, H_v] fp32 log-decay -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b) fp32), then the CustomOp
ChunkGatedDeltaRule -> the module global fi_chunk_gated_delta_rule (B200: FlashInfer GDN, CP at B = 1) or fla_chunk_gated_delta_rule
(elsewhere), on initial_state = ssm_state[idx] [N, H_v, 128 V, 128 K] fp32.  Decodes of a mixed step are split out by vLLM itself.

install() replaces three module globals of qwen_gdn_linear_attn (looked up at call time):
  fused_post_conv_prep        in the pooled modes ('ours', 'ref'), for an eligible shape: vLLM's own Triton kernel launched into buffers
                              the plugin owns per (T, H_qk, H_v) (PREP_SHA guards the replica) -> every layer of every step hands the op
                              the same pointers: no q / k / v copy, one CUDA graph per shape.  v / g / beta are bitwise vLLM's; q / k are
                              left raw (APPLY_L2NORM off) because our kernel l2-normalises in kernel with the prep's own formula: one
                              normalisation, as in vLLM (twice is not idempotent when |x|^2 is not >> 1e-6); vLLM's op on these buffers
                              (fallback / check) is called with use_qk_l2norm_in_kernel=True
  fi_chunk_gated_delta_rule   -> _op (ours / ref / fallback to the original)
  fla_chunk_gated_delta_rule  -> _op

MODE
  'vllm'       the original everywhere (the plugin only counts calls)
  'ours'       kda_b200 (api.make_call: P44_ SG + SGS + GVM arm at 16/32) on the pooled buffers: gate / beta conversion (e2e/gdn_pack.py)
               + the kernel replayed as one CUDA graph per shape (captured at the shape's second call), the state copied into the call's
               in / out state; o = the call's output rows [0, T) (tail padding: identity tokens), final state = the call's state
  'ours:copy'  the same with vLLM's own prep (fresh buffers): q / k / v / g / beta copied into the shape's buffers first (the KDA v3
               pattern; GDN_E2E.md section 3 prices it NO-GO -- kept as the A / B arm of the in-place design)
  'ref'        the pooled flow with vLLM's own Triton fla op in place of our kernel, on the gate / beta ours computes (lb * sigmoid(z),
               sigmoid(beta logit)) and the padded buffers: runs the plumbing on GPUs without the CuTe kernels
  'ref:copy'   'ref' on copies
  'ours:l2'    GDN L2 (ksc/plan/gdn/GDN_E2E.md section 5): vLLM's post-conv prep is skipped.  The prep replacement makes no q / k / v pass:
               q / k / v are row-strided views of the conv output [T, (2 H_qk + H_v) 128] (token stride 8192 at 16/32), and one gate
               pass (gdn_pack.gate_ab) turns a / b into the shape's z / beta logits (bitwise the pooled prep + convert).  The kernel is
               the persistent generator's stride-specialised variant (forward.py qkv_ts: the token strides are in its key), launched by
               forward.fwd under the arm's knobs with no call object holding the views (as e2e/inplace.py's ZC).  Pointer stability:
               while an L2 mode is active, vLLM's causal_conv1d_fn allocates from one private torch.cuda.MemPool (the conv output is
               the layer's only large allocation there, freed before the next layer's conv -> the same block every layer); a CUDA graph
               per shape replays when the conv pointer equals the captured one (captured at its second sighting, <= L2_CAPTURES per
               shape), else an eager launch (l2_miss).  T not a multiple of 64 (the arm's padded tail), another layout or another
               gate layout: the pooled prep instead (STATS['l2fb'] by reason: pad / layout / gate / gva).  A fallback to the original
               op after an L2 prep first writes vLLM's own g / beta into the pooled buffers it returned (l2_fill).
  'ref:l2'     the L2 plumbing with vLLM's Triton fla op in place of our kernel (any CUDA GPU): bitwise 'ref' on T % 64 == 0 shapes
CHECK        also run the original op on the inputs ours used (q / k / v, the clamped bf16 gate, the bf16 beta logits) and record the
             relative error of o and of the final state; + vs the model's own gate (informational: the clamp / rounding effect)
CHECK_FP32   the first N checked calls with T <= FP32_MAX_T also get an fp64 sequential recurrence on the same inputs: the original's
             own error next to ours ('fp32_pass': ours within 2x the original's error + 1e-6)
CHECK_SCALE  v and h0 x this (power of 2: exact) for the checked calls, o / final state divided back (dummy weights: tiny activations)
POLICY       'go' (default): only the GO cells of GDN_E2E.md -- B = 1, H_qk / H_v 16 / 32, T >= MIN_T, a route-world arm with the P44_ SG
             path; everything else runs the original (counted by reason).  'all': any routable B = 1 shape (cp / sf worlds are rebuilt
             per call on this branch: no CP call reuse here)
Fallbacks are counted in STATS['fb'] by reason (vllm modes too: 'mode').  GDN_PLUGIN_{MODE, POLICY, MIN_T, CACHE, GRAPH, GVM} set the
defaults from the environment.

  python e2e/vllm_gdn.py selftest            any CUDA GPU with vLLM: the pooled prep == vLLM's prep bitwise; ref vs the original + fp64;
                                             L2: ref:l2 == ref bitwise (o, final state, z / beta logits), the conv pool's pointer under
                                             vLLM's own causal_conv1d_fn, L2 fallbacks (pad; use_cp after an L2 prep == the pooled path)
  CUTE_DSL_ARCH=sm_100a python e2e/vllm_gdn.py dry [--cache tgz] [--modes ours,ours:l2]      spoofed B200: the 'ours' flow (pool hit,
                                             SG / GVM arm, kernel on the pool pointers, capture on the 2nd call, graph replays, fallback
                                             reasons, LRU); 'ours:l2': the kernel on the conv output's views, its stride-specialised
                                             variant, capture / replay on the pooled conv pointer; with --cache: every kernel must hit
  CUTE_DSL_ARCH=sm_100a python e2e/vllm_gdn.py precompile <stage dir> <out.tgz> [--shapes 16/32:8192,...] [--modes ours,ours:l2]
                                             spoofed B200: build the kernels the plugin's calls hit (the same make_call path) -> tgz
  python e2e/vllm_gdn.py l2bitwise [--cache tgz] [--pair ours,ours:l2] [--shapes 16/32:8192,...] [--no-check]
                                             B200: 4 layers per shape in each mode (fresh / captured / graphed), o / final state bitwise
                                             equal per layer, each checked vs vLLM's Triton fla; --pair ref,ref:l2 rehearses it anywhere"""
import collections
import hashlib
import inspect
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

QMOD = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
PREP_SHA = "3dee45291792d5bd"         # sha256[:16] of vLLM 0.33.0's fused_post_conv_prep source: _prep_into mirrors its launch
LB = -5.0
MODES = ("vllm", "ours", "ours:copy", "ref", "ref:copy", "ours:l2", "ref:l2")
POOLED = ("ours", "ref", "ours:l2", "ref:l2")
L2_MODES = ("ours:l2", "ref:l2")
L2_CAPTURES = 4                       # L2 graphs captured per shape before it stays eager (the conv pool did not hold its pointer)
MODE = os.environ.get("GDN_PLUGIN_MODE", "vllm")
CHECK = False
CHECK_SCALE = 1.0
CHECK_FP32 = 0
FP32_MAX_T = 4096
POLICY = os.environ.get("GDN_PLUGIN_POLICY", "go")
GO_SHAPES = {(16, 32)}                # (H_qk, H_v) per rank with a GO verdict (GDN_E2E.md section 2): Qwen3.5-4B / 9B / 35B-A3B TP1
MIN_T = int(os.environ.get("GDN_PLUGIN_MIN_T", "256"))
CAP = int(os.environ.get("GDN_PLUGIN_CACHE", "4"))
GRAPH = os.environ.get("GDN_PLUGIN_GRAPH", "1") == "1"
GVM = os.environ.get("GDN_PLUGIN_GVM", "1") == "1"
STATS = dict(calls=0, ours=0, fallback=0, fb={}, shapes={}, errors=[], check=[], prep_pooled=0, prep_orig=0, inplace=0, copied=0,
             fresh=0, rebuild=0, captured=0, graphed=0, eager=0, evicted=0, path=None, prep_l2=0, l2=0, l2fb={}, l2_fill=0, l2_miss=0,
             l2_ptrs={})
_ORIG = {}
_POOL = [None]                        # L2: the conv output's private torch.cuda.MemPool
_PREP_OK = [False]
_E = collections.OrderedDict()        # (T, H_qk, H_v) -> Entry (LRU, CAP)
_DEC = {}                             # (T, H_qk, H_v) -> None (ours) or the fallback reason; the routed arm per shape
_S = [None]
_NINJA = [False]


# ----------------------------------------------------------------------------------------------------------------------------- helpers
def _fb(why):
    STATS["fallback"] += 1
    STATS["fb"][why] = STATS["fb"].get(why, 0) + 1


def _inc(name, k=1):
    STATS[name] = STATS.get(name, 0) + k


def _stream():
    if _S[0] is None:
        _S[0] = torch.cuda.Stream()
    return _S[0]


def _lazy_ninja():
    """FlashInfer's GDN JIT may want ninja.  The venv's bin goes on PATH at the first GDN op call -- after the model was built, so vLLM's
    MoE backend is already chosen (e2e17: ninja on PATH at engine start flips it to FlashInfer TRTLLM / cubin downloads)"""
    if _NINJA[0]:
        return
    _NINJA[0] = True
    import shutil
    if shutil.which("ninja") is None and os.path.exists(os.path.join(os.path.dirname(sys.executable), "ninja")):
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
        STATS["ninja_added"] = True


def _prep_sha(f):
    try:
        return hashlib.sha256(inspect.getsource(f).encode()).hexdigest()[:16]
    except (OSError, TypeError):
        return None


def _num_prefills():
    """the step's prefill count from vLLM's forward context (any GDN layer's metadata; host ints, no sync), None outside a step"""
    try:
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata
    except Exception:  # noqa: BLE001
        return None
    if isinstance(md, dict):
        for m in md.values():
            if hasattr(m, "num_prefills") and hasattr(m, "prefill_state_indices"):
                return int(m.num_prefills)
    return None


def _decide(T, HQ, HV):
    """None (ours runs this B = 1 shape) or the fallback reason; cached per shape (host only).  Also keeps the shape's routed arm."""
    key = (T, HQ, HV)
    d = _DEC.get(key)
    if d is not None:
        return d["why"]
    why, info = None, {}
    if T < MIN_T:
        why = "small"
    elif HV % HQ:
        why = "gva"
    elif POLICY == "go" and (HQ, HV) not in GO_SHAPES:
        why = "policy"
    else:
        import pack_inputs as PK
        from kda_b200 import api, arms as AR
        plens, spec = PK.padded_route([T], HV, 64)
        Tp = int(plens[0])
        spec = spec or AR.route_batch([Tp], HV, True)
        if spec is None:
            why = "unrouted"
        else:
            a = AR.arm(spec)
            rep = HV // HQ
            sg = api._sg_arm(a, 1, rep if GVM else 1) is not None
            info = dict(spec=spec, Tp=Tp, world=a["world"], sg=sg, reuse=a["world"] == "route")
            if POLICY == "go" and not (sg and a["world"] == "route"):
                why = "no_sg_route"
    _DEC[key] = dict(why=why, **info)
    return why


class Entry:
    """one B = 1 call shape (T, H_qk, H_v): the buffers the pooled prep writes (q / k / v Tp rows, rows >= T zero; g / beta fp32), the
    converted z / beta logits, a zero A_log / dt_bias (the gate is lb * sigmoid(z)), and (MODE ours) the call object + its CUDA graph"""

    def __init__(self, T, HQ, HV, dev):
        d = _DEC[(T, HQ, HV)]
        self.T, self.HQ, self.HV, self.Tp, self.spec = T, HQ, HV, d["Tp"], d["spec"]
        self.reuse = d["reuse"]
        Tp, bf, f32 = self.Tp, torch.bfloat16, torch.float32
        with torch.inference_mode(False):
            self.q = torch.zeros(1, Tp, HQ, 128, dtype=bf, device=dev)
            self.k = torch.zeros(1, Tp, HQ, 128, dtype=bf, device=dev)
            self.v = torch.zeros(1, Tp, HV, 128, dtype=bf, device=dev)
            self.g = torch.zeros(Tp, HV, dtype=f32, device=dev)
            self.beta = torch.zeros(Tp, HV, dtype=f32, device=dev)
            self.z = torch.empty(1, Tp, HV, dtype=bf, device=dev)
            self.bl = torch.empty(1, Tp, HV, dtype=bf, device=dev)
            self.st = torch.zeros(1, HV, 128, 128, dtype=f32, device=dev)
            self.A = torch.zeros(HV, dtype=f32, device=dev)
            self.dt = torch.zeros(HV * 128, dtype=f32, device=dev)
        self.c, self.graph, self.failed, self.refresh = None, None, False, False
        self.l2 = None                # L2: the launcher (_L2) and its pointer-keyed graph
        self.cur = None               # L2: (conv output, a, b, A_log, dt_bias) of the call between its prep and its op (dropped after)

    def views(self, L):
        """the prep's outputs: q / k [L, H_qk, 128], v [L, H_v, 128], g / beta [L, H_v] (prefixes: contiguous)"""
        return self.q[0, :L], self.k[0, :L], self.v[0, :L], self.g[:L], self.beta[:L]

    def holds(self, q, k, v, g, beta):
        return (q.data_ptr() == self.q.data_ptr() and k.data_ptr() == self.k.data_ptr() and v.data_ptr() == self.v.data_ptr()
                and g.data_ptr() == self.g.data_ptr() and beta.data_ptr() == self.beta.data_ptr())

    def free(self):
        if self.graph is not None:
            self.graph.reset()
        if self.l2 is not None and self.l2.graph is not None:
            self.l2.graph.reset()
        self.__dict__.clear()


def _entry(T, HQ, HV, dev):
    key = (T, HQ, HV)
    e = _E.get(key)
    if e is not None:
        _E.move_to_end(key)
        return e
    e = _E[key] = Entry(T, HQ, HV, dev)
    if CAP > 0 and len(_E) > CAP:
        if _S[0] is not None:
            _S[0].synchronize()
        torch.cuda.current_stream().synchronize()
        while len(_E) > CAP:
            _, e0 = _E.popitem(last=False)
            e0.free()
            _inc("evicted")
    return e


def reset():
    """drop every shape (buffers, call objects, graphs) and the per-shape decisions (between scenarios)"""
    torch.cuda.synchronize()
    for e in _E.values():
        e.free()
    _E.clear()
    _DEC.clear()
    _POOL[0] = None                   # L2: the conv pool (its graphs are gone with the entries)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------------------- the prep
def _prep_into(e, conv_output, a, b, A_log, dt_bias, H, apply_l2norm):
    """vLLM 0.33.0's fused_post_conv_prep, its outputs in e's buffers (same Triton kernel, grid and meta-parameters)"""
    import triton
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import _fused_post_conv_kernel
    L, HV, K, V = int(conv_output.shape[0]), int(A_log.shape[0]), 128, 128
    q, k, v, g, beta = e.views(L)
    _fused_post_conv_kernel[(triton.cdiv(L, 16), H + HV)](
        mixed_qkv_ptr=conv_output, a_ptr=a, b_ptr=b, A_log_ptr=A_log, dt_bias_ptr=dt_bias, q_ptr=q, k_ptr=k, v_ptr=v, g_ptr=g,
        beta_ptr=beta, stride_x_tok=conv_output.stride(0), stride_a_tok=a.stride(0), stride_b_tok=b.stride(0), stride_q_tok=q.stride(0),
        stride_k_tok=k.stride(0), stride_v_tok=v.stride(0), L=L, H=H, HV=HV, K=K, V=V, APPLY_L2NORM=apply_l2norm, L2NORM_EPS=1e-6,
        OUTPUT_G_EXP=False, SOFTPLUS_THRESHOLD=20.0, BLOCK_T=16, BK=triton.next_power_of_2(K), BV=triton.next_power_of_2(V),
        num_warps=4, num_stages=2)
    return q, k, v, g, beta


def pooled_prep(conv_output, a, b, A_log, dt_bias, num_k_heads, head_k_dim, head_v_dim, apply_l2norm=True, output_g_exp=False):
    """vLLM's prep into the shape's buffers, with ONE difference: q / k are written raw (APPLY_L2NORM off: exact copies of the conv
    output's columns) and our kernel l2-normalises them (rsqrt(|x|^2 + 1e-6), the prep's own formula), so the pair normalises once, as
    vLLM does.  (Normalising twice is not idempotent when |x|^2 is not >> 1e-6 -- dummy weights: 74x in o.)  Every call of vLLM's own op
    on these buffers therefore passes use_qk_l2norm_in_kernel=True (_op / _check)."""
    orig = _ORIG["prep"]
    args = (conv_output, a, b, A_log, dt_bias, num_k_heads, head_k_dim, head_v_dim, apply_l2norm, output_g_exp)
    if (MODE not in POOLED or not _PREP_OK[0] or output_g_exp or not apply_l2norm or head_k_dim != 128 or head_v_dim != 128
            or conv_output.dtype != torch.bfloat16 or torch.cuda.is_current_stream_capturing()):
        STATS["prep_orig"] += 1
        return orig(*args)
    L, HQ, HV = int(conv_output.shape[0]), int(num_k_heads), int(A_log.shape[0])
    npf = _num_prefills()
    if (npf is not None and npf != 1) or int(conv_output.shape[1]) != (2 * HQ + HV) * 128 or _decide(L, HQ, HV) is not None:
        STATS["prep_orig"] += 1
        return orig(*args)
    e = _entry(L, HQ, HV, conv_output.device)
    if MODE in L2_MODES:
        why = _l2_why(e, conv_output, a, b, dt_bias)
        if why is None:
            STATS["prep_l2"] += 1
            return _l2_prep(e, conv_output, a, b, A_log, dt_bias)
        STATS["l2fb"][why] = STATS["l2fb"].get(why, 0) + 1
    STATS["prep_pooled"] += 1
    return _prep_into(e, conv_output, a, b, A_log, dt_bias, HQ, False)


# ------------------------------------------------------------------------------------------------------------------- L2 (prep skipped)
def _conv_pool():
    if _POOL[0] is None:
        _POOL[0] = torch.cuda.MemPool()
    return _POOL[0]


def _conv_pooled(fn):
    """vLLM's causal_conv1d_fn with its allocations (the conv output) from the L2 pool while an L2 mode is active (not inside someone's
    graph capture); every other mode calls it as is"""
    if getattr(fn, "_gdn_pooled", False):
        return fn

    def wrapped(*a, **kw):
        if MODE not in L2_MODES or torch.cuda.is_current_stream_capturing():
            return fn(*a, **kw)
        with torch.cuda.use_mem_pool(_conv_pool()):
            return fn(*a, **kw)
    wrapped._gdn_pooled = True
    wrapped._gdn_orig = fn
    return wrapped


def _l2_why(e, conv, a, b, dt_bias):
    """None (this pooled-prep call can skip the prep) or the reason it takes the pooled prep instead"""
    L, HV = int(conv.shape[0]), e.HV
    if L != e.Tp:
        return "pad"                  # the arm runs a padded tail (identity tokens): rows the conv output does not have
    if conv.stride(1) != 1 or conv.stride(0) % 8 or conv.data_ptr() % 16:
        return "layout"               # the kernel's TMA: unit channel stride, 16 B aligned rows
    if tuple(a.shape) != (L, HV) or tuple(b.shape) != (L, HV) or a.stride(-1) != 1 or b.stride(-1) != 1 or dt_bias.numel() != HV:
        return "gate"                 # gdn_pack.gate_ab's layout (vLLM's: [L, H_v] column slices, one dt_bias per head)
    if e.HQ != HV and not (GVM and 2 <= HV // e.HQ <= 15):
        return "gva"                  # q / k would need the host repeat (a copy): no L2
    return None


def _l2_prep(e, conv, a, b, A_log, dt_bias):
    """the L2 prep: z / beta logits from a / b (one pass; bitwise convert(vLLM's g, vLLM's beta)), q / k / v = views of the conv output
    (q / k raw: the kernel / vLLM's op with use_qk_l2norm_in_kernel=True normalise once).  g / beta returned are the shape's pooled
    buffers, NOT written here: only a fallback to the original op reads them (_l2_fill writes vLLM's own values first)."""
    import gdn_pack as GP
    L, HQ, HV = int(conv.shape[0]), e.HQ, e.HV
    GP.gate_ab(a, b, A_log, dt_bias, e.z, e.bl, L)
    e.cur = (conv, a, b, A_log, dt_bias)
    seen = e.__dict__.setdefault("conv_seen", set())            # diagnostics: distinct conv output pointers of this shape (pool held?)
    if len(seen) < 64:
        seen.add(conv.data_ptr())
    STATS["l2_ptrs"][f"{HQ}/{HV} T{L}"] = len(seen)
    P = HQ * 128
    return (conv[:, :P].unflatten(1, (HQ, 128)), conv[:, P:2 * P].unflatten(1, (HQ, 128)), conv[:, 2 * P:].unflatten(1, (HV, 128)),
            e.g[:L], e.beta[:L])


def _l2_of(q, k, v, g, beta):
    """the shape entry when the op's inputs are the views an L2 prep returned for this call, else None"""
    if q.dim() != 4 or v.dim() != 4:
        return None
    e = _E.get((int(q.shape[1]), int(q.shape[2]), int(v.shape[2])))
    if e is None or e.cur is None:
        return None
    p, P = e.cur[0].data_ptr(), e.HQ * 128 * 2
    ok = (q.data_ptr() == p and k.data_ptr() == p + P and v.data_ptr() == p + 2 * P and g.data_ptr() == e.g.data_ptr()
          and beta.data_ptr() == e.beta.data_ptr())
    return e if ok else None


def _l2_fill(e):
    """before the original op runs on an L2 call's inputs (fallback / check): vLLM's own g / beta into the pooled buffers the L2 prep
    returned (the pooled prep's launch; it rewrites the shape's raw q / k / v copies too, which no L2 call reads)"""
    if e.cur is None:
        return
    conv, a, b, A_log, dt_bias = e.cur
    _prep_into(e, conv, a, b, A_log, dt_bias, e.HQ, False)
    _inc("l2_fill")


# ----------------------------------------------------------------------------------------------------------------------------- the op
def _copy_in(e, q, k, v, g, beta, T):
    e.q[:, :T].copy_(q.reshape(1, T, e.HQ, 128))
    e.k[:, :T].copy_(k.reshape(1, T, e.HQ, 128))
    e.v[:, :T].copy_(v.reshape(1, T, e.HV, 128))
    e.g[:T].copy_(g.reshape(T, e.HV))
    e.beta[:T].copy_(beta.reshape(T, e.HV))


def _ours(e, T, st):
    """kda_b200 on e's buffers (side stream; vLLM's stream waits for it).  Returns (o [1, T, H_v, 128] view of the call's output, final
    state = the call's state tensor); both valid until the shape's next call (vLLM consumes them before its next GDN layer)."""
    import kda_b200
    import gdn_pack as GP
    S = _stream()
    cur = torch.cuda.current_stream()
    S.wait_stream(cur)
    try:
        with torch.inference_mode(False), torch.cuda.stream(S):
            if e.c is None:
                e.st.copy_(st)
                GP.convert(e.g, e.beta, e.z, e.bl, T)
                c = kda_b200.make_call(e.q, e.k, e.v, e.z, e.bl, e.A, e.dt, initial_state=e.st, spec=e.spec, cu_seqlens=[e.Tp])
                c()
                e.refresh = bool(getattr(c, "refresh_gdn", None)) and not (c.sg and (c.gvm or e.HQ == e.HV))
                STATS["sg"], STATS["gvm"], STATS["arm"] = bool(c.sg), bool(c.gvm), str(c.spec)
                if e.reuse:
                    e.c = c
                    _inc("fresh")
                    STATS["path"] = "fresh"
                else:
                    _inc("rebuild")
                    STATS["path"] = "rebuild"
            else:
                c = e.c
                c.st.copy_(st)                  # RouteCall: h0 in / final state out in place (its produce() copy is skipped)

                def body():
                    GP.convert(e.g, e.beta, e.z, e.bl, T)
                    if e.refresh:
                        c.refresh_gdn()
                    c.main()
                if GRAPH and e.graph is None and not e.failed:
                    try:
                        gr = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gr, stream=S):
                            body()
                        e.graph = gr
                        _inc("captured")
                    except Exception as ex:  # noqa: BLE001  eager stays right (own buffers)
                        e.failed = True
                        STATS["errors"].append(f"graph {e.HQ}/{e.HV} T{T}: {type(ex).__name__}: {str(ex)[:200]}")
                if e.graph is not None:
                    e.graph.replay()
                    _inc("graphed")
                    STATS["path"] = "graph"
                else:
                    body()
                    _inc("eager")
                    STATS["path"] = "eager"
            return c.out[:, :T], (c.st if c.st is not None else c.fin_box[0])
    finally:
        cur.wait_stream(S)


class _L2:
    """one shape's L2 launch: the routed arm's SG (+ GVM) variant, its plan, own out / state buffers, and a CUDA graph keyed by the q / k
    / v pointers it was captured with.  Holds no input tensor (a held conv output would move the next layer's pool block)."""

    def __init__(self, e, dev):
        from kda_b200 import api, arms as AR, jit
        jit.install()
        rep = e.HV // e.HQ
        a = api._sg_arm(AR.arm(e.spec), 1, rep if GVM else 1)
        if a is None or a["world"] != "route" or (rep > 1 and not (int(a["knobs"]["p44"]) >> 4) & 1):
            raise RuntimeError(f"L2: {e.spec} has no route SG{' + GVM' if rep > 1 else ''} arm")
        self.AR, self.a, self.F = AR, a, api._module(a)
        with torch.inference_mode(False):
            self.plan = self.F.make_plan([0, e.Tp], e.HV, dev)
            self.out = torch.empty(1, e.Tp, e.HV, 128, dtype=torch.bfloat16, device=dev)
            self.st = torch.zeros(1, e.HV, 128, 128, dtype=torch.float32, device=dev)
        self.graph, self.ptrs, self.last, self.captures, self.failed = None, None, None, 0, False

    def launch(self, e, q, k, v):
        """forward.fwd as api.RouteCall._main_sg runs it for a GVM call (h0 in place: initial = final = self.st); q / k / v row-strided
        -> forward.py picks the kernel variant of their token strides"""
        with self.AR.knobs(self.F, self.a), torch.cuda.device(q.device):
            self.F.fwd(q, k, v, e.z, e.bl, 128 ** -0.5, self.out, e.A, e.dt, LB, initial_state=self.st, final_state=self.st,
                       cu_seqlens=self.plan[0], plan=self.plan)


def _ours_l2(e, T, st, q, k, v):
    """kda_b200 on the conv output's views (side stream; vLLM's stream waits for it): replay the shape's graph when the pointers are the
    captured ones, capture at their second sighting, else eager.  Returns (o view of the launcher's output, its state)."""
    S = _stream()
    cur = torch.cuda.current_stream()
    S.wait_stream(cur)
    try:
        with torch.inference_mode(False), torch.cuda.stream(S):
            fresh = e.l2 is None
            if fresh:
                e.l2 = _L2(e, q.device)
                STATS["sg"], STATS["gvm"] = True, bool((int(e.l2.a["knobs"]["p44"]) >> 4) & 1)
                STATS["arm"] = str(e.spec) + "~l2"
            L = e.l2
            L.st.copy_(st)
            ptrs = (q.data_ptr(), k.data_ptr(), v.data_ptr())
            if L.graph is not None and L.ptrs == ptrs:
                L.graph.replay()
                _inc("graphed")
                STATS["path"] = "l2-graph"
            elif GRAPH and not L.failed and L.last == ptrs and L.captures < L2_CAPTURES:
                try:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, stream=S):
                        L.launch(e, q, k, v)
                    if L.graph is not None:
                        L.graph.reset()
                    L.graph, L.ptrs = gr, ptrs
                    L.captures += 1
                    gr.replay()
                    _inc("captured")
                    STATS["path"] = "l2-capture"
                except Exception as ex:  # noqa: BLE001  eager stays right
                    L.failed = True
                    STATS["errors"].append(f"l2 graph {e.HQ}/{e.HV} T{T}: {type(ex).__name__}: {str(ex)[:200]}")
                    L.launch(e, q, k, v)
                    _inc("eager")
                    STATS["path"] = "l2-eager"
            else:
                if L.graph is not None:
                    _inc("l2_miss")             # the conv pointer moved since the capture (the pool did not hold)
                L.launch(e, q, k, v)
                _inc("fresh" if fresh else "eager")
                STATS["path"] = "l2-fresh" if fresh else "l2-eager"
            L.last = ptrs
            return L.out[:, :T], L.st
    finally:
        cur.wait_stream(S)


def _ref(e, T, st, qkv=None):
    """vLLM's own Triton op (the original fla chunk_gated_delta_rule) on e's padded buffers with the gate / beta ours computes (qkv: an
    L2 call's views of the conv output, its z / beta logits already written by the L2 prep)"""
    import gdn_pack as GP
    if qkv is None:
        GP.convert(e.g, e.beta, e.z, e.bl, T)
    q, k, v = qkv if qkv is not None else (e.q, e.k, e.v)
    gq = LB * torch.sigmoid(e.z.float())
    bq = torch.sigmoid(e.bl.float())
    cu = torch.tensor([0, e.Tp], dtype=torch.int32, device=e.q.device)
    o, fin = _ORIG["fla"](q, k, v, gq, bq, initial_state=st.clone(), output_final_state=True, cu_seqlens=cu,
                          use_qk_l2norm_in_kernel=True)
    STATS["path"] = "ref" if qkv is None else "ref-l2"
    return o[:, :T], fin


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def seq_ref(q, k, v, g, beta, st, scale=128 ** -0.5):
    """fp64 token-sequential gated delta rule (V-major state, GVA by k-head h // rep, q / k l2-normalised as the kernels do:
    x / sqrt(|x|^2 + 1e-6)): S = S exp(g); S += beta (v - S k) k^T; o = scale S q"""
    T, HQ, HV = q.shape[1], q.shape[2], v.shape[2]
    rep = HV // HQ

    def l2(x):
        x = x[0].double()
        return (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(rep, 1)
    qf, kf = l2(q), l2(k)
    vf, gf, bf = v[0].double(), g.reshape(T, HV).double(), beta.reshape(T, HV).double()
    S = st.reshape(HV, 128, 128).double().clone()
    o = torch.empty(T, HV, 128, dtype=torch.float64, device=q.device)
    for t in range(T):
        S.mul_(gf[t].exp().view(HV, 1, 1))
        u = bf[t].view(HV, 1) * (vf[t] - torch.einsum("hvk,hk->hv", S, kf[t]))
        S.add_(u.unsqueeze(-1) * kf[t].unsqueeze(1))
        o[t] = torch.einsum("hvk,hk->hv", S, qf[t]) * scale
    return o.unsqueeze(0), S.unsqueeze(0)


def _check(run_orig, e, q, k, v, g, beta, st, T, o, fin, key, qkv=None):
    """the original op on the inputs ours used vs ours; + vs the model's own gate; + (CHECK_FP32) an fp64 sequential reference.  The
    original l2-normalises q / k here (use_qk_l2norm_in_kernel=True), as our kernel does with whatever q / k it gets: raw on the pooled
    path (= vLLM's semantics: one normalisation), vLLM-normalised on the copy path (normalised twice, like ours there).  qkv: an L2
    call's views of the conv output (raw q / k; g / beta written by _l2_fill before this)."""
    gq = (LB * torch.sigmoid(e.z[:, :T].float())).contiguous()
    bq = torch.sigmoid(e.bl[:, :T].float()).contiguous()
    qv, kv, vv = qkv if qkv is not None else (e.q[:, :T], e.k[:, :T], e.v[:, :T])
    o0, f0 = run_orig(q=qv, k=kv, v=vv, g=gq, beta=bq, initial_state=st.clone(), use_qk_l2norm_in_kernel=True)
    o1, f1 = run_orig(q=qv, k=kv, v=vv, g=g.reshape(1, T, e.HV), beta=beta.reshape(1, T, e.HV), initial_state=st.clone(),
                      use_qk_l2norm_in_kernel=True)
    rec = dict(shape=key, path=STATS.get("path"), mode=MODE, raw_qk=qkv is not None or e.holds(q, k, v, g, beta), l2=qkv is not None,
               o_rel=_rel(o, o0), state_rel=_rel(fin, f0), o_rel_model=_rel(o, o1),
               state_rel_model=_rel(fin, f1), gate_clamped=float((g.reshape(-1) < LB).float().mean()))
    if CHECK_FP32 > 0 and T <= FP32_MAX_T and STATS.get("fp32_done", 0) < CHECK_FP32:
        _inc("fp32_done")
        o2, f2 = seq_ref(qv, kv, vv, gq, bq, st)
        rec.update(err_orig=_rel(o0, o2), err_ours=_rel(o, o2), st_err_orig=_rel(f0, f2), st_err_ours=_rel(fin, f2))
        rec["fp32_pass"] = (rec["err_ours"] <= 2 * rec["err_orig"] + 1e-6) and (rec["st_err_ours"] <= 2 * rec["st_err_orig"] + 1e-6)
    STATS["check"].append(rec)


def _pooled_raw(q, k, v, g, beta):
    """the call's q / k / v / g / beta are a shape entry's buffers (written by pooled_prep: q / k raw, not yet l2-normalised)"""
    if q.dim() != 4 or v.dim() != 4:
        return False
    e = _E.get((int(q.shape[1]), int(q.shape[2]), int(v.shape[2])))
    return e is not None and e.holds(q, k, v, g, beta)


def _op(run_orig, q, k, v, g, beta, st, out_final, cu, why):
    STATS["calls"] += 1
    _lazy_ninja()
    l2e = _l2_of(q, k, v, g, beta)           # L2: q / k / v are the conv output's views, g / beta the unwritten pooled buffers
    if l2e is not None or _pooled_raw(q, k, v, g, beta):   # vLLM's op on raw q / k must normalise them itself (the prep left them raw)
        run_orig0 = run_orig

        def run_orig(**over):
            return run_orig0(**dict(dict(use_qk_l2norm_in_kernel=True), **over))
    if l2e is None:
        return _op_body(run_orig, None, q, k, v, g, beta, st, out_final, cu, why)
    run_orig1 = run_orig

    def run_orig(**over):
        """every original-op run on an L2 call's inputs (fallbacks, error, check): vLLM's own g / beta written first, and q / k / v as
        contiguous copies -- FlashInfer GDN's wrapper (fi_chunk_gated_delta_rule) views q / k as [-1, 128] rows (l2norm_fwd), which a
        row-strided conv-output view cannot give.  Our kernel keeps reading the views."""
        _l2_fill(l2e)
        for n_, x_ in (("q", q), ("k", k), ("v", v)):
            over[n_] = over.get(n_, x_).contiguous()
        return run_orig1(**over)
    try:
        return _op_body(run_orig, l2e, q, k, v, g, beta, st, out_final, cu, why)
    finally:
        l2e.cur = None                        # drop the conv output: the next layer's conv gets the pool's block again


def _op_body(run_orig, l2e, q, k, v, g, beta, st, out_final, cu, why):
    if MODE == "vllm":
        _fb("mode")
        return run_orig()
    assert MODE in MODES, f"GDN plugin MODE {MODE!r}: one of {MODES}"
    if why is None:
        if torch.cuda.is_current_stream_capturing():
            why = "capturing"
        elif q.dim() != 4 or q.shape[0] != 1 or q.dtype != torch.bfloat16 or k.shape != q.shape or v.dim() != 4:
            why = "layout"
        elif q.shape[-1] != 128 or v.shape[-1] != 128:
            why = "head_dim"
        elif cu is not None and cu.numel() != 2:
            why = "batch"
    if why is None:
        T, HQ, HV = int(q.shape[1]), int(q.shape[2]), int(v.shape[2])
        if g.numel() != T * HV or beta.numel() != T * HV or (st is not None and tuple(st.shape) != (1, HV, 128, 128)):
            why = "shape"
        else:
            why = _decide(T, HQ, HV)
    if why:
        _fb(why)
        return run_orig()
    key = f"{HQ}/{HV} T{T}"
    STATS["shapes"][key] = STATS["shapes"].get(key, 0) + 1
    dev = q.device
    st = (st.float().contiguous() if st is not None else torch.zeros(1, HV, 128, 128, dtype=torch.float32, device=dev))
    qkv = None
    try:
        e = _entry(T, HQ, HV, dev)
        pooled = e.holds(q, k, v, g, beta)
        with torch.inference_mode(False):
            if l2e is e:
                qkv = (q, k, v)                # L2: the kernel reads the conv output's views (no copy, no prep pass)
                _inc("l2")
            elif not pooled:
                _copy_in(e, q, k, v, g, beta, T)
                _inc("copied")
            else:
                _inc("inplace")
            s = CHECK_SCALE if CHECK else 1.0
            if s != 1.0:
                if qkv is not None:
                    with torch.inference_mode():     # L2: v is vLLM's conv-output view (an inference tensor), scaled in place, no copy
                        v.mul_(s)
                else:
                    e.v[:, :T].mul_(s)
                st = st * s
            if MODE.startswith("ref"):
                o, fin = _ref(e, T, st, qkv)
            elif qkv is not None:
                o, fin = _ours_l2(e, T, st, q, k, v)
            else:
                o, fin = _ours(e, T, st)
    except Exception as ex:  # noqa: BLE001  record, run the original (vLLM's state is untouched: ours writes only its own buffers)
        STATS["errors"].append(f"{key}: {type(ex).__name__}: {str(ex)[:300]}")
        _fb("error")
        return run_orig()
    if CHECK:
        _check(run_orig, e, q, k, v, g, beta, st, T, o, fin, key, qkv)
    if s != 1.0:
        o, fin = o / s, fin / s
    STATS["ours"] += 1
    return o, (fin if out_final else None)


def patched_fi(q, k, v, g, beta, initial_state, output_final_state, cu_seqlens=None, use_qk_l2norm_in_kernel=True,
               state_checkpoints=None, checkpoint_cu_starts=None, checkpoint_every_n_tokens=0, use_cp="auto"):
    orig = _ORIG["fi"]
    base = dict(q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, state_checkpoints=state_checkpoints,
                checkpoint_cu_starts=checkpoint_cu_starts, checkpoint_every_n_tokens=checkpoint_every_n_tokens, use_cp=use_cp)

    def run_orig(**over):
        kw = dict(base, **over)
        if "q" in over:                      # a check call: its own final state
            kw["output_final_state"] = True
        return orig(**kw)
    why = "checkpoints" if state_checkpoints is not None else ("use_cp" if use_cp != "auto" else None)
    return _op(run_orig, q, k, v, g, beta, initial_state, output_final_state, cu_seqlens, why)


def patched_fla(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None, chunk_indices=None,
                chunk_offsets=None, use_qk_l2norm_in_kernel=False, core_attn_out=None):
    orig = _ORIG["fla"]
    base = dict(scale=scale, initial_state=initial_state, output_final_state=output_final_state, cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices, chunk_offsets=chunk_offsets, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                core_attn_out=core_attn_out)

    def run_orig(**over):
        x = dict(q=q, k=k, v=v, g=g, beta=beta)
        kw = dict(base)
        for n in list(over):
            if n in x:
                x[n] = over.pop(n)
        kw.update(over)
        if x["q"] is not q:                  # a check call: own output tensor and final state
            kw.update(output_final_state=True, core_attn_out=None)
        return orig(x["q"], x["k"], x["v"], x["g"], x["beta"], **kw)
    why = None
    if scale is not None and abs(float(scale) - q.shape[-1] ** -0.5) > 1e-6:
        why = "scale"
    elif core_attn_out is not None:
        why = "core_attn_out"
    return _op(run_orig, q, k, v, g, beta, initial_state, output_final_state, cu_seqlens, why)


def install():
    """patch qwen_gdn_linear_attn's prep / op globals (idempotent); in the process that runs the model (VLLM_ENABLE_V1_MULTIPROCESSING=0)"""
    import importlib
    import kda_b200.api as API
    API.GVM = GVM
    Q = importlib.import_module(QMOD)
    if "fi" not in _ORIG:
        _ORIG["fi"], _ORIG["fla"], _ORIG["prep"] = Q.fi_chunk_gated_delta_rule, Q.fla_chunk_gated_delta_rule, Q.fused_post_conv_prep
        _PREP_OK[0] = _prep_sha(_ORIG["prep"]) == PREP_SHA
        STATS["prep_sha_ok"] = _PREP_OK[0]
        Q.fi_chunk_gated_delta_rule, Q.fla_chunk_gated_delta_rule, Q.fused_post_conv_prep = patched_fi, patched_fla, pooled_prep
        conv = getattr(Q, "causal_conv1d_fn", None)       # L2: the conv output from a private pool while an L2 mode is active
        if conv is not None:
            Q.causal_conv1d_fn = _conv_pooled(conv)
        STATS["conv_pooled"] = conv is not None
    return Q


def summary():
    keys = ("calls", "ours", "fallback", "fb", "prep_pooled", "prep_orig", "inplace", "copied", "fresh", "rebuild", "captured", "graphed",
            "eager", "evicted", "sg", "gvm", "arm", "prep_sha_ok", "ninja_added", "prep_l2", "l2", "l2fb", "l2_fill", "l2_miss",
            "conv_pooled", "l2_ptrs")
    return {k_: (dict(STATS[k_]) if isinstance(STATS.get(k_), dict) else STATS.get(k_)) for k_ in keys} | dict(errors=STATS["errors"][:5])


# ------------------------------------------------------------------------------------------------------------- $0 checks (any CUDA GPU)
def _layer_inputs(T, HQ, HV, dev, seed=0, scale=0.5):
    """one GDN layer's prefill tensors as _forward_core holds them before the prep: conv output [T, (2 H_qk + H_v) 128] bf16 (post-SiLU
    scale), a / b [T, H_v] bf16 (column slices made contiguous by vLLM), A_log / dt_bias [H_v] fp32, the gathered state"""
    gen = torch.Generator(device=dev).manual_seed(seed)
    conv = (torch.randn(T, (2 * HQ + HV) * 128, generator=gen, device=dev) * scale).bfloat16()
    a = (torch.randn(T, HV, generator=gen, device=dev) * 2).bfloat16()
    b = (torch.randn(T, HV, generator=gen, device=dev) * 2).bfloat16()
    A_log = torch.log(torch.empty(HV, device=dev).uniform_(0.5, 16, generator=gen))
    dt = torch.empty(HV, device=dev).uniform_(-4, 1, generator=gen)
    st = torch.randn(1, HV, 128, 128, generator=gen, device=dev) * 0.1
    return conv, a, b, A_log, dt, st


def _one_layer(Q, T, HQ, HV, dev, seed=0, cu_lens=None):
    conv, a, b, A_log, dt, st = _layer_inputs(T, HQ, HV, dev, seed)
    q, k, v, g, beta = Q.fused_post_conv_prep(conv, a, b, A_log, dt, HQ, 128, 128, True, False)
    lens = cu_lens or [T]
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(len(lens))], dtype=torch.int32, device=dev)
    st = st.repeat(len(lens), 1, 1, 1)
    return (q, k, v, g, beta, st, cu), Q.fi_chunk_gated_delta_rule(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0),
                                                                   beta.unsqueeze(0), initial_state=st, output_final_state=True,
                                                                   cu_seqlens=cu, use_qk_l2norm_in_kernel=False)


def _selftest():
    """(1) pooled prep: v / g / beta bitwise == vLLM's prep, q / k bitwise == the conv output's raw columns (left for the kernel's one
    l2norm); (2) MODE ref through patched_fi with the original = vLLM's fla (fi -> fla stand-in on GPUs where FlashInfer GDN is not the
    backend), --check (+ fp64 on T <= 2048): o / state vs the original within its own error; (3) the same call vs vLLM's own path on
    the same gate (its prep's normalised q / k, use_qk_l2norm_in_kernel=False) -- incl. a dummy-weight-scale case (|q|^2 << 1e-6, where
    normalising twice is not idempotent); (4) ref:copy (vLLM-normalised q / k copied in) vs ref; (5) fallback reasons"""
    global MODE, CHECK, CHECK_FP32, POLICY
    dev = torch.device("cuda")
    Q = install()
    _ORIG["fi"] = _fla_as_fi                          # the original op on this GPU: vLLM's Triton fla (FlashInfer GDN needs sm90 / sm100)
    ok = _PREP_OK[0]
    print(f"SELFTEST prep sha ok {_PREP_OK[0]}")
    for (T, HQ, HV, sc) in ((2048, 16, 32, 0.5), (2000, 16, 32, 0.5), (1024, 16, 16, 0.5), (8192, 16, 32, 0.5), (2048, 16, 32, 1e-5)):
        POLICY = "all" if (HQ, HV) not in GO_SHAPES else "go"
        conv, a, b, A_log, dt, st = _layer_inputs(T, HQ, HV, dev, scale=sc)
        vp = _ORIG["prep"](conv, a, b, A_log, dt, HQ, 128, 128, True, False)       # vLLM's prep (q / k normalised)
        MODE = "ref"
        got = Q.fused_post_conv_prep(conv, a, b, A_log, dt, HQ, 128, 128, True, False)
        raw_q, raw_k = conv[:, :HQ * 128].reshape(T, HQ, 128), conv[:, HQ * 128:2 * HQ * 128].reshape(T, HQ, 128)
        same = (torch.equal(got[0], raw_q) and torch.equal(got[1], raw_k) and all(torch.equal(x, y) for x, y in zip(got[2:], vp[2:])))
        pooled = _E.get((T, HQ, HV)) is not None and _E[(T, HQ, HV)].holds(*got)
        ok &= same and pooled
        CHECK, CHECK_FP32 = True, (1 if T <= 2048 else 0)
        STATS["check"].clear()
        STATS["fp32_done"] = 0
        q, k, v, g, beta = got
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        o, fin = Q.fi_chunk_gated_delta_rule(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), beta.unsqueeze(0),
                                             initial_state=st, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
        torch.cuda.synchronize()
        CHECK = False
        ch = STATS["check"][-1] if STATS["check"] else {}
        e = _E[(T, HQ, HV)]                           # vLLM's own path on the same (clamped bf16) gate / beta
        gq, bq = LB * torch.sigmoid(e.z[:, :T].float()), torch.sigmoid(e.bl[:, :T].float())
        ov, fv = _ORIG["fla"](vp[0].unsqueeze(0), vp[1].unsqueeze(0), vp[2].unsqueeze(0), gq, bq, initial_state=st.clone(),
                              output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
        rv_o, rv_s = _rel(o, ov), _rel(fin, fv)
        good = (bool(ch) and ch["o_rel"] < 2e-2 and ch["state_rel"] < 2e-2 and ch.get("fp32_pass", True) and ch.get("raw_qk")
                and rv_o < 1e-2 and rv_s < 1e-2)
        ok &= good
        print(f"SELFTEST {HQ}/{HV} T{T} x{sc} (Tp {e.Tp}): prep q/k raw + v/g/beta bitwise {same} pooled {pooled} | ref vs orig o "
              f"{ch.get('o_rel', -1):.2e} st {ch.get('state_rel', -1):.2e} | vs vLLM's path o {rv_o:.2e} st {rv_s:.2e} | vs model gate o "
              f"{ch.get('o_rel_model', -1):.2e} | fp64: orig {ch.get('err_orig', -1):.2e} ours {ch.get('err_ours', -1):.2e} st orig "
              f"{ch.get('st_err_orig', -1):.2e} ours {ch.get('st_err_ours', -1):.2e} pass {ch.get('fp32_pass')} -> {'OK' if good else 'FAIL'}")
    # copy path (ref:copy) on vLLM's own prep outputs (q / k normalised by the prep, then again by the op, as ours would) vs ref (pooled:
    # raw q / k, normalised once): equal up to the second normalisation's rounding at this |q|
    MODE, POLICY = "ref", "go"
    conv, a, b, A_log, dt, st = _layer_inputs(2048, 16, 32, dev, seed=3)
    q, k, v, g, beta = Q.fused_post_conv_prep(conv, a, b, A_log, dt, 16, 128, 128, True, False)
    cu = torch.tensor([0, 2048], dtype=torch.int32, device=dev)
    o1, f1 = Q.fi_chunk_gated_delta_rule(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), beta.unsqueeze(0),
                                         initial_state=st, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
    o1, f1 = o1.clone(), f1.clone()
    vp = _ORIG["prep"](conv, a, b, A_log, dt, 16, 128, 128, True, False)
    MODE = "ref:copy"
    c0 = STATS["copied"]
    o2, f2 = Q.fi_chunk_gated_delta_rule(*(x.unsqueeze(0) for x in vp), initial_state=st, output_final_state=True, cu_seqlens=cu,
                                         use_qk_l2norm_in_kernel=False)
    r_o, r_s = _rel(o2, o1), _rel(f2, f1)
    same = r_o < 5e-3 and r_s < 5e-3 and STATS["copied"] == c0 + 1
    ok &= same
    print(f"SELFTEST ref:copy vs ref (pooled): o {r_o:.2e} st {r_s:.2e} copied {STATS['copied'] - c0} -> {'OK' if same else 'FAIL'}")
    # fallbacks
    MODE, POLICY = "ref", "go"
    fb0 = dict(STATS["fb"])
    _one_layer(Q, 2048, 16, 16, dev)                       # policy
    _one_layer(Q, 128, 16, 32, dev)                        # small
    _one_layer(Q, 2048, 16, 32, dev, cu_lens=[1024, 1024])  # batch
    conv, a, b, A_log, dt, st = _layer_inputs(2048, 16, 32, dev)
    q, k, v, g, beta = Q.fused_post_conv_prep(conv, a, b, A_log, dt, 16, 128, 128, True, False)
    Q.fi_chunk_gated_delta_rule(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), beta.unsqueeze(0), initial_state=st,
                                output_final_state=True, cu_seqlens=torch.tensor([0, 2048], dtype=torch.int32, device=dev),
                                use_qk_l2norm_in_kernel=False, use_cp=False)   # use_cp
    d = {k_: STATS["fb"].get(k_, 0) - fb0.get(k_, 0) for k_ in set(STATS["fb"]) | set(fb0)}
    want = {"policy": 1, "small": 1, "batch": 1, "use_cp": 1}
    good = all(d.get(k_, 0) == v_ for k_, v_ in want.items())
    ok &= good and not STATS["errors"]
    print(f"SELFTEST fallbacks {d} (want {want}) errors {STATS['errors'][:3]} -> {'OK' if good else 'FAIL'}")
    reset()
    ok &= _selftest_l2(Q, dev)
    reset()
    print("GDN_PLUGIN_SELFTEST_OK" if ok else "GDN_PLUGIN_SELFTEST_FAIL")
    return ok


def _l2_layer(Q, T, HQ, HV, dev, seed=0, scale=0.5, **op_kw):
    """one layer's prep + op through the patched globals: (o, final state, z, beta logits, L2 call?) as clones.  In an L2 mode the conv
    output comes from the plugin's conv pool (as the wrapped causal_conv1d_fn allocates it) and dies here (the pool hands it out again)"""
    conv, a, b, A_log, dt, st = _layer_inputs(T, HQ, HV, dev, seed=seed, scale=scale)
    if MODE in L2_MODES:
        with torch.cuda.use_mem_pool(_conv_pool()):
            conv1 = torch.empty_like(conv)
        conv = conv1.copy_(conv)
        del conv1
    q, k, v, g, beta = Q.fused_post_conv_prep(conv, a, b, A_log, dt, HQ, 128, 128, True, False)
    l2 = _l2_of(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), beta.unsqueeze(0)) is not None
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    o, fin = Q.fi_chunk_gated_delta_rule(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), beta.unsqueeze(0),
                                         initial_state=st, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=False, **op_kw)
    torch.cuda.synchronize()
    e = _E.get((T, HQ, HV))
    return o.clone(), fin.clone(), e.z.clone() if e else None, e.bl.clone() if e else None, l2


def _selftest_l2(Q, dev):
    """GDN L2 on this GPU (the original op = vLLM's Triton fla): (1) ref:l2 == ref bitwise (o, final state, z / beta logits) on T % 64 == 0
    shapes (q / k / v read as views of the conv output, the gate pass vs the pooled prep + convert), incl. the dummy-weight scale and a
    16 / 16 shape; (2) a checked ref:l2 call (+ fp64): the L2 views and the g / beta written for the check (l2_fill); (3) fallbacks:
    T 2000 -> the pooled prep ('pad', == ref bitwise), use_cp after an L2 prep -> the original op on vLLM's own g / beta (== ref's
    fallback bitwise), the conv output dropped after the op; (4) the conv pool under vLLM's own causal_conv1d_fn: one pointer per shape
    over the layers in an L2 mode"""
    global MODE, CHECK, CHECK_FP32, POLICY, CHECK_SCALE
    ok = True
    for (T, HQ, HV, sc) in ((2048, 16, 32, 0.5), (8192, 16, 32, 0.5), (2048, 16, 32, 1e-5), (1024, 16, 16, 0.5), (2000, 16, 32, 0.5)):
        POLICY = "all" if (HQ, HV) not in GO_SHAPES else "go"
        res = {}
        l2fb0 = dict(STATS["l2fb"])
        for m in ("ref", "ref:l2"):
            MODE = m
            res[m] = _l2_layer(Q, T, HQ, HV, dev, scale=sc)
        same = all(torch.equal(x, y) for x, y in zip(res["ref"][:4], res["ref:l2"][:4]))
        want_l2 = T % 64 == 0
        pad = STATS["l2fb"].get("pad", 0) - l2fb0.get("pad", 0)
        good = same and not res["ref"][4] and res["ref:l2"][4] == want_l2 and pad == (0 if want_l2 else 1)
        ok &= good
        print(f"SELFTEST L2 {HQ}/{HV} T{T} x{sc}: ref:l2 == ref bitwise (o, state, z, beta logits) {same} | L2 call {res['ref:l2'][4]} "
              f"(want {want_l2}) l2fb pad {pad} -> {'OK' if good else 'FAIL'}")
    # (2) checked L2 call (+ fp64 at T 2048)
    MODE, POLICY = "ref:l2", "go"
    CHECK, CHECK_FP32 = True, 1
    STATS["check"].clear()
    STATS["fp32_done"] = 0
    f0 = STATS["l2_fill"]
    _l2_layer(Q, 2048, 16, 32, dev, seed=5)
    CHECK = False
    ch = STATS["check"][-1] if STATS["check"] else {}
    good = bool(bool(ch) and ch.get("l2") and ch.get("raw_qk") and ch["o_rel"] < 2e-2 and ch["state_rel"] < 2e-2 and ch.get("fp32_pass")
                and ch["o_rel_model"] < 2e-2 and STATS["l2_fill"] > f0)
    ok &= good
    print(f"SELFTEST L2 check: l2 {ch.get('l2')} path {ch.get('path')} o {ch.get('o_rel', -1):.2e} st {ch.get('state_rel', -1):.2e} vs model "
          f"gate o {ch.get('o_rel_model', -1):.2e} | fp64 orig {ch.get('err_orig', -1):.2e} ours {ch.get('err_ours', -1):.2e} pass "
          f"{ch.get('fp32_pass')} | l2_fill +{STATS['l2_fill'] - f0} -> {'OK' if good else 'FAIL'}")
    # (2b) the box's check: CHECK_SCALE 1024 under torch.inference_mode (vLLM's conv output is an inference tensor: v is scaled in
    # place), the original op = the strict fi stand-in (q / k / v viewed as rows, as FlashInfer's wrapper does): ref vs ref:l2 bitwise
    CHECK_SCALE, res, recs, e0 = 1024.0, {}, {}, len(STATS["errors"])
    for m in ("ref", "ref:l2"):
        MODE, CHECK, CHECK_FP32 = m, True, 0
        STATS["check"].clear()
        with torch.inference_mode():
            res[m] = _l2_layer(Q, 2048, 16, 32, dev, seed=6)
        recs[m] = STATS["check"][-1] if STATS["check"] else {}
    CHECK, CHECK_SCALE = False, 1.0
    same = all(torch.equal(x, y) for x, y in zip(res["ref"][:2], res["ref:l2"][:2]))
    r2 = recs["ref:l2"]
    good = bool(same and r2.get("l2") and r2.get("o_rel", 1) < 2e-2 and r2.get("state_rel", 1) < 2e-2 and len(STATS["errors"]) == e0
                and res["ref:l2"][4])
    ok &= good
    print(f"SELFTEST L2 check x1024 (inference mode, strict fi stand-in): ref:l2 == ref bitwise {same} | check l2 {r2.get('l2')} o "
          f"{r2.get('o_rel', -1):.2e} st {r2.get('state_rel', -1):.2e} | new errors {STATS['errors'][e0:][:2]} -> {'OK' if good else 'FAIL'}")
    # (3) a fallback after an L2 prep: the original op on the views + vLLM's own g / beta == the pooled path's fallback, bitwise
    fb0, f0 = dict(STATS["fb"]), STATS["l2_fill"]
    res = {}
    for m in ("ref", "ref:l2"):
        MODE = m
        res[m] = _l2_layer(Q, 2048, 16, 32, dev, seed=7, use_cp=False)
    same = all(torch.equal(x, y) for x, y in zip(res["ref"][:2], res["ref:l2"][:2]))
    e = _E.get((2048, 16, 32))
    d = STATS["fb"].get("use_cp", 0) - fb0.get("use_cp", 0)
    good = bool(same and d == 2 and res["ref:l2"][4] and STATS["l2_fill"] == f0 + 1 and e is not None and e.cur is None)
    ok &= good
    print(f"SELFTEST L2 fallback use_cp: == ref's fallback bitwise {same} | use_cp +{d} l2_fill +{STATS['l2_fill'] - f0} conv dropped "
          f"{e is not None and e.cur is None} -> {'OK' if good else 'FAIL'}")
    # (4) the conv pool with vLLM's own causal_conv1d_fn (Q's global is the plugin's wrapper): pointer per layer, other allocations between
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn as conv_orig
    T, dim = 2048, (2 * 16 + 32) * 128
    w = torch.randn(dim, 4, device=dev)
    cs = torch.zeros(2, dim, 3, device=dev).bfloat16()          # slot 0 is vLLM's NULL_BLOCK_ID (skipped): use slot 1
    kw = dict(conv_states=cs, query_start_loc=torch.tensor([0, T], dtype=torch.int32, device=dev),
              cache_indices=torch.ones(1, dtype=torch.int32, device=dev), has_initial_state=torch.zeros(1, dtype=torch.bool, device=dev),
              activation="silu")
    seen, junk, same, strides = {}, [], True, set()
    for m in ("ref", "ref:l2"):
        MODE = m
        ptrs = set()
        for layer in range(8):
            proj = torch.randn(T, dim + 256, device=dev).bfloat16()          # in_proj output: q / k / v columns + others
            junk.append(torch.empty(int(torch.randint(1, 32, (1,))) << 20, dtype=torch.uint8, device=dev))
            cs.zero_()
            out = Q.causal_conv1d_fn(proj[:, :dim].transpose(0, 1), w, None, **kw).transpose(0, 1)
            if layer == 0:
                cs.zero_()
                same &= torch.equal(out, conv_orig(proj[:, :dim].transpose(0, 1), w, None, **kw).transpose(0, 1))
            ptrs.add(out.data_ptr())
            strides.add(tuple(out.stride()))    # informational: [T, dim] row-major (L2's layout) or not; vLLM's real layout -> l2fb
            del out, proj
            if len(junk) > 3:
                junk.pop(0)
        seen[m] = len(ptrs)
    good = bool(seen["ref:l2"] == 1 and same and STATS.get("conv_pooled"))
    ok &= good
    print(f"SELFTEST L2 conv pool (vLLM causal_conv1d_fn): distinct conv output pointers over 8 layers: {seen} (want ref:l2 1), wrapper == "
          f"vLLM's conv {same} | conv output [T, {dim}] strides {sorted(strides)} (L2 needs (x, 1)) -> {'OK' if good else 'FAIL'}")
    ok &= not STATS["errors"]
    print(f"SELFTEST L2 errors {STATS['errors'][:3]} l2 {STATS['l2']} prep_l2 {STATS['prep_l2']} l2fb {STATS['l2fb']}")
    MODE = "ref"
    return ok


def _l2_bitwise(pair=("ours", "ours:l2"), shapes=("16/32:8192", "16/32:2048", "16/32:16384"), cache=None, layers=4, check=True):
    """box (B200; on any GPU with pair ref,ref:l2 as a rehearsal): per shape, `layers` layers of distinct inputs through the patched prep +
    op in MODE pair[0], then the same layers in MODE pair[1] (each mode from a reset: fresh, captured, graphed calls); per layer o /
    final state must be bitwise equal; check: CHECK on (x1), each call's o / state vs vLLM's Triton fla on the same inputs (its Triton JIT
    costs box seconds: off there, the model run's --check covers it).  The original op (fallbacks / the check) is vLLM's Triton fla, so
    no FlashInfer GDN JIT is needed."""
    global MODE, CHECK, CHECK_FP32, POLICY
    dev = torch.device("cuda")
    if any(m.startswith("ours") for m in pair):
        from kda_b200 import jit
        jit.install()
        for c_ in (cache or "").split(","):
            if c_:
                print("CACHE", {k_: v_ for k_, v_ in jit.cache_install(c_).items() if k_ != "versions"}, flush=True)
        jit.install_hook("run")
    Q = install()
    _ORIG["fi"] = _fla_as_fi
    POLICY, ok = "go", True
    for sh in shapes:
        hk, _, t = sh.partition(":")
        HQ, HV = (int(x) for x in hk.split("/"))
        T = int(t)
        res, stats = {}, {}
        for m in pair:
            reset()
            MODE, CHECK, CHECK_FP32 = m, bool(check), 0
            STATS["check"].clear()
            n0 = {k_: STATS.get(k_, 0) for k_ in ("l2", "inplace", "fresh", "captured", "graphed", "eager", "fallback", "l2_miss")}
            res[m] = [_l2_layer(Q, T, HQ, HV, dev, seed=s_)[:2] for s_ in range(layers)]
            CHECK = False
            stats[m] = {k_: STATS.get(k_, 0) - v_ for k_, v_ in n0.items()}
            stats[m]["o_rel_max"] = max((c["o_rel"] for c in STATS["check"]), default=None)
            stats[m]["state_rel_max"] = max((c["state_rel"] for c in STATS["check"]), default=None)
        same = [torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(res[pair[0]], res[pair[1]])]
        good = all(same) and not STATS["errors"] and all(s_["fallback"] == 0 for s_ in stats.values())
        good &= not check or all(s_["o_rel_max"] is not None and s_["o_rel_max"] < 2e-2 and s_["state_rel_max"] < 2e-2 for s_ in stats.values())
        ok &= good
        print(f"L2BITWISE {sh}: {pair[0]} == {pair[1]} bitwise per layer {same} | {stats} -> {'OK' if good else 'FAIL'}", flush=True)
    print(f"L2BITWISE errors {STATS['errors'][:3]}")
    reset()
    print("GDN_L2_BITWISE_OK" if ok else "GDN_L2_BITWISE_FAIL")
    return ok


def _fla_as_fi(q, k, v, g, beta, initial_state, output_final_state, cu_seqlens=None, use_qk_l2norm_in_kernel=True,
               state_checkpoints=None, checkpoint_cu_starts=None, checkpoint_every_n_tokens=0, use_cp="auto"):
    """fi_chunk_gated_delta_rule's contract on vLLM's Triton fla op (the $0 checks' stand-in for FlashInfer GDN), incl. its layout
    demand: vLLM's wrapper runs l2norm_fwd, x.view(-1, x.shape[-1]), on q / k (here on v too), which raises on a row-strided view (the
    gdnl2b box crash: the L2 check handed it the conv-output views)"""
    for x_ in (q, k, v):
        x_.view(-1, x_.shape[-1])
    return _ORIG["fla"](q, k, v, g, beta, initial_state=initial_state, output_final_state=output_final_state, cu_seqlens=cu_seqlens,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


def _spoofed(fn, real, spoofed):
    """fn run with the real device properties (Triton passes build for / run on this GPU, not the spoofed B200)"""
    def w(*a, **kw):
        torch.cuda.get_device_properties, torch.cuda.get_device_capability = real
        try:
            return fn(*a, **kw)
        finally:
            torch.cuda.get_device_properties, torch.cuda.get_device_capability = spoofed
    return w


def _dry_l2_layer(Q, T, HQ, HV, dev, seed=0, cu_lens=None):
    """one L2-mode layer as vLLM runs it: the conv output allocated from the plugin's conv pool (as the wrapped causal_conv1d_fn does),
    prep + op; returns only host values (the conv output and its views die here, as at the end of vLLM's _forward_core)"""
    conv0, a, b, A_log, dt, st = _layer_inputs(T, HQ, HV, dev, seed)
    with torch.cuda.use_mem_pool(_conv_pool()):
        conv = torch.empty_like(conv0)
    conv.copy_(conv0)
    del conv0
    q, k, v, g, beta = Q.fused_post_conv_prep(conv, a, b, A_log, dt, HQ, 128, 128, True, False)
    lens = cu_lens or [T]
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(len(lens))], dtype=torch.int32, device=dev)
    Q.fi_chunk_gated_delta_rule(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), beta.unsqueeze(0),
                                initial_state=st.repeat(len(lens), 1, 1, 1), output_final_state=True, cu_seqlens=cu,
                                use_qk_l2norm_in_kernel=False)
    torch.cuda.synchronize()
    return conv.data_ptr()


def _dry(shapes, cache=None, hook="check", modes=("ours",)):
    """spoofed B200: the 'ours' / 'ours:l2' flows end to end, kernels compile-checked (hook 'check': a cache hit or miss, no-op launch) or
    built (hook 'precompile').  Per mode and shape: 3 steps x 4 layers of prep + op.  'ours': expect fresh 1 / captured 1 / graphed rest,
    kernel on the pool's q pointer, sg / gvm, no copy.  'ours:l2' on a T % 64 == 0 GO shape: every call L2, the kernel on the conv
    output's q / k / v views (pointers = conv + 0 / H_qk 256 B / 2 H_qk 256 B, token stride (2 H_qk + H_v) 128), the kernel key of that
    stride, one conv pointer over the 12 layers (the pool), fresh 1 / captured 1 / graphed 10; other T: the pooled prep (l2fb pad) and
    the 'ours' counts.  Non-GO shapes: their fallback reason (L2: g / beta written first, l2_fill)."""
    global MODE
    from kda_b200 import api, arms as AR, jit
    import gdn_pack as GP
    dev = torch.device("cuda")
    real = (torch.cuda.get_device_properties, torch.cuda.get_device_capability)
    jit.install()
    if cache:
        for c_ in cache.split(","):
            print("CACHE", {k_: v_ for k_, v_ in jit.cache_install(c_).items() if k_ != "versions"})
    Q = install()                       # vLLM imported with the real device (its platform / Triton probes) ...
    import triton
    triton.runtime.driver.active.get_current_target()   # ... and Triton's driver made now: it binds torch's capability getter at init
    jit.spoof_b200()
    jit.install_hook(hook)
    spoofed = (torch.cuda.get_device_properties, torch.cuda.get_device_capability)
    global _prep_into
    GP.convert = _spoofed(GP.convert, real, spoofed)
    GP.gate_ab = _spoofed(GP.gate_ab, real, spoofed)
    _prep_into = _spoofed(_prep_into, real, spoofed)
    _ORIG["prep"] = _spoofed(_ORIG["prep"], real, spoofed)

    def fi_stub(q, k, v, g, beta, initial_state, output_final_state, **kw):   # FlashInfer cannot run here: the fallback's shape only
        _inc("stub_calls")
        return torch.zeros_like(v), (initial_state.clone() if output_final_state else None)
    _ORIG["fi"] = fi_stub
    seen = []

    def spy(F):
        if getattr(F, "_gdn_spy", False):
            return
        f0 = F.fwd

        def fwd(q, k, v, *a, **kw):
            seen.append((q.data_ptr(), k.data_ptr(), v.data_ptr(), int(q.stride(1)), int(v.stride(1))))
            return f0(q, k, v, *a, **kw)
        F.fwd, F._gdn_spy = fwd, True
    ok, recs = True, []
    CNT = ("fresh", "captured", "graphed", "eager", "inplace", "copied", "fallback", "stub_calls", "l2", "l2_fill", "l2_miss", "prep_l2")
    for mode in modes:
        MODE = mode
        l2m = mode in L2_MODES
        for sh in shapes:
            hk, _, rest = sh.partition(":")
            HQ, HV = (int(x) for x in hk.split("/"))
            lens = [int(x) for x in rest.split("+")]
            T = sum(lens)
            n0 = {k_: STATS.get(k_, 0) for k_ in CNT}
            fb0, l2fb0 = dict(STATS["fb"]), dict(STATS["l2fb"])
            ev0 = len(jit.CACHE_EV)
            why = _decide(T, HQ, HV) if len(lens) == 1 else "batch"
            d = _DEC.get((T, HQ, HV), {})
            F = None
            if d.get("spec"):
                F = api._module(AR.arm(d["spec"]))
                spy(F)
            hits, convs = [], []
            S_ = (2 * HQ + HV) * 128
            for step in range(3):
                for layer in range(4):
                    n_seen = len(seen)
                    if l2m:
                        p = _dry_l2_layer(Q, T, HQ, HV, dev, seed=layer, cu_lens=lens if len(lens) > 1 else None)
                        convs.append(p)
                        if len(seen) > n_seen:
                            qp, kp, vp, qs, vs = seen[-1]
                            e = _E.get((T, HQ, HV))
                            if T % 64 == 0:   # L2: the kernel on the conv output's views
                                hits.append(qp == p and kp == p + HQ * 256 and vp == p + 2 * HQ * 256 and qs == S_ and vs == S_)
                            else:             # the pooled prep: the kernel on the pool's q
                                hits.append(e is not None and qp == e.q.data_ptr())
                    else:
                        (q, k, v, g, beta, st, cu), (o, fin) = _one_layer(Q, T, HQ, HV, dev, seed=layer,
                                                                          cu_lens=lens if len(lens) > 1 else None)
                        torch.cuda.synchronize()
                        if len(seen) > n_seen:
                            e = _E.get((T, HQ, HV))
                            hits.append(e is not None and seen[-1][0] == e.q.data_ptr() == q.data_ptr())
            dd = {k_: STATS.get(k_, 0) - v_ for k_, v_ in n0.items()}
            fbd = {k_: STATS["fb"].get(k_, 0) - fb0.get(k_, 0) for k_ in STATS["fb"] if STATS["fb"].get(k_, 0) != fb0.get(k_, 0)}
            l2fbd = {k_: STATS["l2fb"].get(k_, 0) - l2fb0.get(k_, 0) for k_ in STATS["l2fb"]
                     if STATS["l2fb"].get(k_, 0) != l2fb0.get(k_, 0)}
            ev = jit.CACHE_EV[ev0:]
            ts = sorted({k_[-1][1] for k_ in (F._COMPILED if F is not None else {})
                         if isinstance(k_[-1], tuple) and k_[-1][:1] == ("ts",)})
            rec = dict(mode=mode, shape=sh, why=why, spec=d.get("spec"), Tp=d.get("Tp"), sg=STATS.get("sg") if why is None else None,
                       gvm=STATS.get("gvm") if why is None else None, counts=dd, fb=fbd, l2fb=l2fbd,
                       kernel_on_pool=f"{sum(hits)}/{len(hits)}", conv_ptrs=len(set(convs)), ts_keys=ts, kernels=len(ev),
                       misses=sum(not e_["hit"] for e_ in ev), compile_s=round(sum(e_.get("s", 0) for e_ in ev), 1))
            if why is None and l2m and T % 64 == 0:
                good = (dd["l2"] == 12 and dd["prep_l2"] == 12 and dd["fresh"] == 1 and dd["captured"] == 1 and dd["graphed"] == 10
                        and dd["eager"] == 0 and dd["l2_miss"] == 0 and dd["inplace"] == 0 and dd["copied"] == 0 and len(hits) == 2
                        and all(hits) and rec["conv_ptrs"] == 1 and (S_, S_, S_) in ts and rec["sg"] and (rec["gvm"] or HQ == HV))
            elif why is None:
                good = (dd["fresh"] == 1 and dd["captured"] == 1 and dd["graphed"] == 11 and dd["inplace"] == 12 and dd["copied"] == 0
                        and len(hits) >= 1 and all(hits) and rec["sg"] and (rec["gvm"] or HQ == HV) and dd["l2"] == 0)
                if l2m:
                    good &= l2fbd == {"pad": 12}
            else:
                good = dd["fallback"] == 12 and dd["stub_calls"] == 12 and fbd.get(why, 0) == 12
                if l2m and why == "batch":
                    good &= dd["l2_fill"] == 12     # the L2 prep ran (one prefill per step is vLLM's rule; here: cu decides)
            if why is None and hook == "check" and cache:
                good &= rec["misses"] == 0
            rec["ok"] = bool(good)
            ok &= good
            recs.append(rec)
            print("DRY", rec, flush=True)
        reset()
    print(f"DRY errors {STATS['errors'][:3]}")
    ok &= not STATS["errors"]
    reset()
    return ok, recs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("selftest", "dry", "precompile", "l2bitwise"))
    ap.add_argument("stage", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--shapes", default="16/32:8192,16/32:2048,16/32:16384,16/32:8100,16/16:8192,16/32:4096+4096,16/48:8192,16/32:128")
    ap.add_argument("--cache", default="")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--modes", default="ours", help="dry / precompile: the plugin modes run over the shapes (ours, ours:l2)")
    ap.add_argument("--pair", default="ours,ours:l2", help="l2bitwise: the two modes compared bitwise (ref,ref:l2 on a non-B200 GPU)")
    ap.add_argument("--no-check", action="store_true", help="l2bitwise: bitwise only (no Triton fla reference / JIT)")
    a = ap.parse_args()
    if a.what == "l2bitwise":
        shp = a.shapes if a.shapes != ap.get_default("shapes") else "16/32:8192,16/32:2048,16/32:16384"
        sys.exit(0 if _l2_bitwise(tuple(a.pair.split(",")), tuple(shp.split(",")), cache=a.cache or None, check=not a.no_check) else 1)
    modes = tuple(m for m in a.modes.split(",") if m)
    assert all(m in ("ours", "ours:l2") for m in modes), f"--modes {a.modes}: ours / ours:l2"
    global POLICY
    if a.policy:
        POLICY = a.policy
    if a.what == "selftest":
        sys.exit(0 if _selftest() else 1)
    if a.what == "dry":
        ok, _ = _dry(a.shapes.split(","), cache=a.cache or None, modes=modes)
        print("GDN_PLUGIN_DRY_OK" if ok else "GDN_PLUGIN_DRY_FAIL")
        sys.exit(0 if ok else 1)
    import pathlib
    from kda_b200 import jit
    ok, recs = _dry(a.shapes.split(","), hook="precompile", modes=modes)
    kern = sorted({f"{e_['module']}/{e_['kernel']}" for e_ in jit.CACHE_EV})
    man = jit.cache_pack(pathlib.Path(a.stage), pathlib.Path(a.out), kern)
    print(f"GDN_PLUGIN_PRECOMPILE {len(kern)} kernels -> {a.out} (arch {man['arch']}); flow {'OK' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "precompile":     # the JIT dir lives under the stage dir (before flashinfer is imported)
        os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(os.path.abspath(sys.argv[2])))
    main()
