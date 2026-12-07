"""Run vLLM's KDA prefill through kda_b200 (model level, R2-A of the e2e study).

vLLM 0.33.0 (KimiLinearForCausalLM and Kimi-K3 share vllm/models/kimi_k3/nvidia/kda.py) picks the KDA prefill backend per layer:
FlashKDA (vllm._flashkda_C) for a bounded gate, FlashInfer only on request, else the Triton `chunk_kda_with_fused_gate`.  Kimi-Linear-48B
has the unbounded softplus gate, so vLLM runs the Triton path.  The layer gathers the batch's states from its pool into a compact
[N, H, V, K] tensor (zero rows where a sequence has no state), calls the prefill, and scatters the returned final state back — the same
contract as kda_b200.kda_prefill.  The layer imports the prefill function at call time, so replacing the package attribute is enough.

  install()        patch vllm.models.kimi_k3.nvidia.ops.third_party.kda.chunk_kda_with_fused_gate (in the process that runs the model:
                   VLLM_ENABLE_V1_MULTIPROCESSING=0)
  MODE             'vllm' (the original), 'ours' (kda_b200), 'ref' (fla chunk_kda on the same clamped gate and state: runs the
                   plumbing on GPUs without the CuTe kernels), 'ours:nosplit' ('ours' without the mixed-step split, for A / B),
                   'fi:<backend>[@lb][+g]' (FlashInfer recurrent_kda via e2e/ops.py _FI: the model's own gate, or with '@lb' the gate
                   ours runs; '+g' = copy + own CUDA graph as ours), 'sota:<arm>[+g]' (the scoreboard arms, bounded gate)
                   any mode + '~fb1' / '~fb0': with e2e/pack_inputs.FASTB on / off (in-process A / B; see the arm suffix at the end)
  CHECK           True: also run the original on the clamped gate (z, A_log 0, dt_bias 0, lower_bound -5 -> lb * sigmoid(z), the same
                   gate ours computes) and record the relative error of o and of the final state (layout / state plumbing check)
  STATS            counters, per-call shapes, errors, check results; cg_pw / cg_none / cg_cap = calls inside a vLLM piecewise (breakable)
                   graph replay / in an eager step / at graph capture time (vllm_model.py --regime graph, ksc/plan/e2e/GRAPH_TTFT.md)

The unbounded gate is clamped at -5 first (e2e/gate_remap.py; E0: inside the noise floor); a bounded gate with lower bound -5 goes in as
is.  Anything ours does not cover (head dim, other bounds, H not a multiple of 8 -- unless KDA_PLUGIN_SMALL_H=1: H 1 / 2 / 4 at B = 1)
falls back to the original and is counted.  KDA_PLUGIN_REUSE=route restores the old per-call rebuild of the cp / sf / ph worlds.

Mixed decode + prefill steps (ksc/plan/e2e/MIX_SPLIT.md).  With any prefill in a step, vLLM 0.33 sends every non-spec token through this
op, so each running decode arrives as a 1-token sequence with h0.  KDA_PLUGIN_SPLIT=1 (default) takes the sequences of <= SPLIT_L
(KDA_PLUGIN_SPLIT_L, default 1) tokens out of our call: they run vLLM's own recurrent op (KDA_PLUGIN_SPLIT_OP 'recurrent' =
fused_recurrent_kda, the same recurrence and gate semantics as vLLM's decode-only fused_recurrent_kda_packed_decode, on the model's raw
gate; 'packed' = that decode-only op on a packed q|k|v copy; 'chunk' = the original chunk op on the subset), in place on their rows of
the call's state tensor; the rest is our call (modes 'ours*' and 'ref').  Outputs and final states come back in the call's order;
contiguous token runs are sliced (zero copy), anything else is gathered / scattered.  A call whose sequences are all short runs the
original; KDA_PLUGIN_SPLIT_MIN (default 1) = the fewest short sequences worth a split.  KDA_PLUGIN_SPLIT_RULE 'fit' (default): below
n_min(H, N) decodes (N = the call's prefill tokens; B200 fit, MIX_SPLIT.md §11) a call whose lens were already seen in more than
KDA_PLUGIN_SPLIT_STABLE (20) calls runs unsplit (steady state: the split's host cost exceeds its gain), a call with new lens splits
(churn: the unsplit object would be a rebuild); 'min' = split from SPLIT_MIN on (the 71aba6d rule).
KDA_PLUGIN_V3_CACHE (default 8 per key namespace; <= 0 unbounded) bounds the v3 call cache (LRU; an evicted entry's graph and buffers
are freed after the side stream is synchronised, then kda_b200.release(c) when the package has it).  KDA_PLUGIN_BUCKET=1 (default): the
v3 key is the padded route (padded lens + the B = 1 nearest-cell arm) instead of the raw lens, so every raw length that pads to the
same lens and arm reuses one call object and its graph; per raw lens only the pack map / gather index change (KDA_PLUGIN_BUCKET_MAPS
of them kept per entry).  MODE 'ours:nobucket' = 'ours' with raw-lens keys (A / B).  KDA_PLUGIN_CACHE (default = V3_CACHE) bounds the
other per-shape caches (_CALLS, _EAGER, _SG, inplace._ZC) the same way.
P + D (ksc/plan/e2e/PD_LEVER.md; section 'P + D' below): install() also patches KimiGatedDeltaNetAttention._forward.  While P + D is on
(KDA_PLUGIN_PD=1 for MODE 'ours', default ON since 12-06 box pd4 for calls <= KDA_PLUGIN_PD_TMAX = 4096 tokens; KDA_PLUGIN_PD=0 turns it
off; MODE 'ours:pd' / 'ours:pdall' / 'ref:pd' for same-process A / B), a non-spec prefill step skips vLLM's
three conv launches: the plugin gets the pre-conv q / k / v rows and the conv arguments, its pack does the conv + SiLU + conv-state
update bitwise as vLLM's (e2e/pack_inputs._pack_conv), and the gated o-norm reads our output and writes core_attn_out (no DtoD copy).
Off: the patched _forward calls vLLM's own function (identical launches).
KDA_PLUGIN_LEAN=1 (section 'LEAN', results/lean/LEAN.md): the plugin call's host time; KDA_PLUGIN_CPP=1 (section 'CPP',
results/cpp/CPP.md; implies LEAN): its reuse calls through one C++ op (e2e/cpp/kda_cpp.so); arm suffixes '~ln1' / '~ln0', '~cpp' / '~cpp0'."""
import collections
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

MODE = "vllm"
CHECK = False
CHECK_SCALE = 1.0     # the check pass multiplies q / k / v / h0 by this (power of 2: exact) and divides o / final state back
STATS = dict(calls=0, ours=0, fallback=0, shapes={}, errors=[], check=[])
LB = -5.0
_ORIG = [None]
_LENS = [None, None]


def _lens(cu, T):
    """the B sequence lengths of a call; one host read (a GPU -> CPU sync) per vLLM step: every KDA layer of a step gets the same
    cu_seqlens, so the lengths are kept for the step's forward context (held by a weak reference: a new step is a new object)"""
    if cu is None:
        return [int(T)]
    try:
        import weakref
        from vllm.forward_context import get_forward_context
        fc = get_forward_context()
    except Exception:  # noqa: BLE001
        fc = None
    key = (cu.data_ptr(), cu.numel(), int(T))
    if fc is not None and _LENS[0] is not None and _LENS[0][0]() is fc and _LENS[0][1] == key:
        return _LENS[1]
    lens = [int(x) for x in cu.diff().tolist()]
    _LENS[0], _LENS[1] = ((weakref.ref(fc), key) if fc is not None else None), lens
    return lens


REUSE = True          # one call object per (lens, H): its own input / state buffers (vLLM's tensors are copied in)
GRAPH = True          # ... and a CUDA graph of it, captured on the second call of the shape (after the eager warm call)
_CALLS = collections.OrderedDict()


# ------------------------------------------------------------------------------------------------ bounded caches + the release hook
def _release(c):
    """an evicted / reset call object to kda_b200.release(c) (the peer's HY lifetime fix: forgets c's per-call HY entries and the shared
    per-shape ones no other live call uses; idempotent, c() still works after it).  Absent before that merge: a no-op."""
    if c is None:
        return
    try:
        import kda_b200
    except Exception:  # noqa: BLE001
        return
    rel = getattr(kda_b200, "release", None)
    if rel is None:
        return
    try:
        n = rel(c)
        STATS["released"] = STATS.get("released", 0) + 1
        STATS["released_shared"] = STATS.get("released_shared", 0) + int(n or 0)
    except Exception as ex:  # noqa: BLE001  never fatal: the entry is dropped either way
        STATS["errors"].append(f"release: {type(ex).__name__}: {str(ex)[:200]}")


def _lru_hit(d, key):
    v = d.get(key)
    if v is not None:
        d.move_to_end(key)
    return v


def _lru_put(d, key, val, cap, free, S=None, stat="cache_evicted"):
    """d[key] = val as the most recent entry; beyond cap (> 0) the oldest entries are freed (free(v)) after S (the side stream their
    packs / replays / graphs ran on) is synchronised; the new entry is never evicted"""
    d[key] = val
    d.move_to_end(key)
    if cap <= 0 or len(d) <= cap:
        return
    if S is not None:
        S.synchronize()
    while len(d) > cap:
        _, v = d.popitem(last=False)
        free(v)
        STATS[stat] = STATS.get(stat, 0) + 1


def _free_call(c):
    """a v2 / eager call object: its graph (if any), then the release hook"""
    gr = getattr(c, "graph", None)
    if gr is not None:
        gr.reset()
        c.graph = None
    _release(c)


def _ours_call(q, k, v, g, beta, A_log, dt, st, lens, graw=None):
    """kda_b200 on vLLM's tensors, the serving analogue of the e2e harness's graph-captured call objects.  Runs outside inference_mode
    (vLLM's model runs in it; the kernels' plan caches read tensor versions).  The call object owns its inputs (q, k, v, g, beta, A_log,
    dt, state): the routed arms' eager fast paths and graphs keep device-side pointers to them (e2e11: rebinding new tensors into a reused
    hybrid call object read stale inputs, o rel 0.71), so vLLM's tensors are copied in -- q / k / v need that copy anyway (vLLM's conv
    output is strided; its own Triton path makes them contiguous too).  Returns (out, final state): the object's buffers, valid until the
    next call of the same shape (vLLM consumes both before the next KDA layer)."""
    import kda_b200
    from kda_b200 import arms as AR
    from ops import resolve_spec
    H = q.shape[2]
    key = (tuple(lens), H)
    src = (q, k, v, g, beta, A_log, dt)          # g None: graw = (raw gate, A_log, dt_bias) is remapped into the call's own z buffer
    cur = torch.cuda.current_stream()
    if _S[0] is None:
        _S[0] = torch.cuda.Stream()
    S = _S[0]
    S.wait_stream(cur)                  # vLLM's tensors are ready
    try:
        with torch.inference_mode(False), torch.cuda.stream(S):
            if MODE == "ours:eager":
                return _ours_eager(kda_b200, AR, resolve_spec, H, key, src, st, lens, graw)
            return _ours_on_stream(kda_b200, AR, resolve_spec, H, key, src, st, lens, S, graw)
    finally:
        cur.wait_stream(S)              # out / state ready for vLLM; vLLM's inputs are not reused before our reads are done


_S = [None]


PAD = 64              # v3: each sequence padded at its tail to a multiple of PAD (identity tokens) -> the chunk-64 arms; 0 = no padding
# v3 reuse rule (cpreuse, 12-05): which call objects are kept per shape and CUDA-graphed from the shape's second call
#   'all'   every call object that can take new inputs (kda_b200.reusable: route, cp / sf, ph); cph / cph0 / pad are still rebuilt per call
#   'route' the old rule: the route world only (cp / sf / ph rebuilt on every layer call: ~0.85 ms host + ~18 GPU->CPU syncs per call,
#           opshare2b Kimi TP2 chunk8k 1.206x vLLM).  MODE 'ours:rebuild' runs 'route' next to 'ours' in one process (A / B).
REUSE_V3 = os.environ.get("KDA_PLUGIN_REUSE", "all")
# 'ours:nosplit': 'ours' with the mixed-step split off; 'ours:nobucket': 'ours' with raw-lens v3 keys (A / B); 'ours:pd': 'ours' + P + D
# (calls <= KDA_PLUGIN_PD_TMAX padded tokens); 'ours:pdall': P + D at every length
V3_MODES = ("ours", "ours:nopad", "ours:rebuild", "ours:nosplit", "ours:nobucket", "ours:pd", "ours:pdall")
# H 1 / 2 / 4 per rank (Kimi-Linear 32 KDA heads at TP 8+): off = vLLM's own kernel (the old guard H % 8 == 0); on = B = 1 calls go to
# the v3 path (ph arms: reused + graphed; cph arms at 2K / 4K: rebuilt per call until cph.py has refresh()), B > 1 stays vLLM's
SMALL_H = os.environ.get("KDA_PLUGIN_SMALL_H", "0") == "1"
# v3 cache: an LRU of at most V3_CAP call objects (each: 4 x Tp x H x 128 bf16 inputs + state + output + a CUDA graph); in serving the
# lens change from step to step, so an unbounded dict grows by one entry per step (MIX_SPLIT.md 3).  <= 0: unbounded (the old behaviour)
V3_CAP = int(os.environ.get("KDA_PLUGIN_V3_CACHE", "8"))      # per key namespace (bucket / raw x pad x reuse rule): A / B modes in one
_V3 = collections.OrderedDict()                                 # process keep their own entries (one namespace in serving)
CACHE_CAP = int(os.environ.get("KDA_PLUGIN_CACHE", str(V3_CAP)))   # _CALLS / _EAGER / _SG / inplace._ZC (LRU, same freeing)
# bucketed v3 keys (MIX_SPLIT.md §10): one call object per padded route (padded lens, B = 1 nearest-cell arm) -- the call is built on the
# padded lens only, so every raw lens of the bucket reuses it (and its graph: the graph captures c() alone; the pack writes all Tp rows
# from the raw lens' map every call).  Same arm, same launches, same kernel inputs as the raw-key build: outputs bitwise equal.
BUCKET = os.environ.get("KDA_PLUGIN_BUCKET", "1") == "1"
BUCKET_MAPS = int(os.environ.get("KDA_PLUGIN_BUCKET_MAPS", "4"))   # raw-lens pack maps kept per entry (a step's layers share one)
_BKEY = collections.OrderedDict()       # (lens, H, pad) -> (plens, spec0): the padded route of a raw lens (64 entries)
# mixed decode + prefill split (module docstring; MIX_SPLIT.md)
SPLIT = os.environ.get("KDA_PLUGIN_SPLIT", "1") == "1"
SPLIT_L = int(os.environ.get("KDA_PLUGIN_SPLIT_L", "1"))
SPLIT_OP = os.environ.get("KDA_PLUGIN_SPLIT_OP", "recurrent")
SPLIT_MIN = int(os.environ.get("KDA_PLUGIN_SPLIT_MIN", "1"))   # split only with >= this many short sequences (fewer: they stay in our call)
# the split threshold (MIX_SPLIT.md §11, b200r6 B microbench): n_min(H, N) = SPLIT_NMIN[H] at N <= 2048 prefill tokens, 1 at N >= 8192,
# log-linear in N between (H not listed: H >= 32 -> 32's, else 16's).  Below it a call splits only while its lens are new (<= SPLIT_STABLE
# calls seen: churn, where the unsplit object would be a rebuild); 'min' = the old rule (SPLIT_MIN only)
SPLIT_RULE = os.environ.get("KDA_PLUGIN_SPLIT_RULE", "fit")
SPLIT_NMIN = {int(h): int(n) for h, n in (x.split(":") for x in os.environ.get("KDA_PLUGIN_SPLIT_NMIN", "32:29,16:87").split(",") if x)}
SPLIT_STABLE = int(os.environ.get("KDA_PLUGIN_SPLIT_STABLE", "20"))   # one Kimi-Linear step = 20 KDA layer calls
_SPLITC = collections.OrderedDict()     # (lens, L, min) -> split plan (+ its device index tensors); one step's layers share it


def split_nmin(H, N):
    """the fewest decodes worth a split at H heads and N prefill tokens (the 'fit' rule)"""
    a = SPLIT_NMIN.get(H)
    if a is None:
        a = SPLIT_NMIN.get(32 if H >= 32 else 16, 1)
    if N <= 2048:
        return a
    if N >= 8192:
        return 1
    return max(1, round(a + (1 - a) * (math.log2(N) - 11) / 2))


def _keep_v3(c, rule):
    """the v3 cache keeps call object c (reused + graphed for later calls of its shape) under reuse rule `rule`"""
    from kda_b200 import arms as AR
    import kda_b200
    if not c.h0:
        return False
    if rule == "route":
        return AR.arm(c.spec)["world"] == "route"
    assert rule == "all", f"KDA_PLUGIN_REUSE {rule!r}: 'all' or 'route'"
    return kda_b200.reusable(c)


def _free_v3(e):
    """drop one v3 cache entry: its CUDA graph (exec + private pool), kda_b200.release(c) (when the package has it), every buffer it
    owns.  The caller has synchronised the side stream: none of the entry's packs / replays (stream S) or reads of its outputs (ordered
    before S) can still be in flight."""
    if _CPPH:                                      # CPP: its programs that name this entry go with it (they hold its buffers)
        _cpp_forget(e=e)
    gr = e.get("graph")
    if gr is not None:
        gr.reset()
    for L in (e.get("lean") or {}).values():       # LEAN: the entry's short-layout sub-entries (their graphs replay its call)
        if L.get("graph") is not None:
            L["graph"].reset()
        L.clear()
    _release(e.get("c"))
    e.clear()


def _v3_evict(S, ns=None):
    """LRU bound of _V3: at most V3_CAP entries per key namespace ns (the most recent -- the caller's own -- is never evicted)"""
    if V3_CAP <= 0:
        return
    mine = [k for k, e in _V3.items() if e.get("ns") == ns]
    if len(mine) <= V3_CAP:
        return
    S.synchronize()
    for k in mine[:len(mine) - V3_CAP]:
        _free_v3(_V3.pop(k))
        STATS["v3_evicted"] = STATS.get("v3_evicted", 0) + 1


def _bucket_of(lens, H, pad):
    """(padded lens, spec0) of a raw lens: e2e/pack_inputs.padded_route (spec0: the nearest measured cell's arm of an unaligned B = 1 call,
    chosen by its RAW length -- it is part of the bucket key, so no raw lens ever changes arm); cached, one step's layers share it"""
    k = (tuple(lens), H, pad)
    r = _BKEY.get(k)
    if r is None:
        import pack_inputs as PK
        plens, spec0 = PK.padded_route(lens, H, pad)
        r = _BKEY[k] = (tuple(int(x) for x in plens), spec0)
        while len(_BKEY) > 64:
            _BKEY.popitem(last=False)
    return r


def _layout_dev(lens, plens, dev):
    """pack_inputs.layout's (map, idx, padded?) of raw lens on the padded lens plens, the same values / dtypes, built on the host and
    copied from pinned memory without a stream sync (layout()'s torch.tensor(..., device) syncs the stream: a drained GPU per new map)"""
    import numpy as np
    mp = np.full(int(sum(plens)), -1, dtype=np.int32)
    idx = np.empty(int(sum(lens)), dtype=np.int64)
    so = po = 0
    for n, pn in zip(lens, plens):
        n, pn = int(n), int(pn)
        mp[po:po + n] = np.arange(so, so + n, dtype=np.int32)
        idx[so:so + n] = np.arange(po, po + n, dtype=np.int64)
        so, po = so + n, po + pn

    def dev_t(a):
        t = torch.from_numpy(a)
        return t.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else t.to(dev)
    return dev_t(mp), dev_t(idx), [int(x) for x in plens] != [int(x) for x in lens]


def _ours_v3(q, k, v, g, beta, A, dt, st, lens, graw, pad, rule=None, odst=None, bucket=None, pd=None):
    """ours, plugin v3 (MODE 'ours'; 'ours:nopad' = pad 0; 'ours:rebuild' = reuse rule 'route'; 'ours:nobucket' = raw-lens keys): one
    fused pack pass (e2e/pack_inputs.py: q / k / v / beta copied, the gate remapped, sequences tail-padded to a multiple of 64 with
    identity tokens) into the call's own buffers, the routed call on the padded lengths, a CUDA graph of it from the second call of a key
    (every reusable world under rule 'all'; the route world only under 'route'), the real tokens' output gathered back when padded.
    graw = (raw gate, A_log, dt_bias): remapped in the pack (kernel A = 0, dt = 0, the same for every layer); None: g is already the
    bounded-gate input and A_log / dt_bias (per layer) are copied into the call's own A / dt on every reuse, then c.refresh().
    odst: a [1, T, H, 128] view to write the output into (the split's slice of the merged output); None: the call's own buffer.
    bucket (default BUCKET): key = (padded lens, spec0) -- one entry serves every raw lens of the bucket, each with its own pack map /
    gather index (e['maps'], BUCKET_MAPS per entry, built without a sync); False: key = the raw lens (the 71aba6d behaviour, code
    unchanged).  The cache is an LRU of V3_CAP entries per namespace (_v3_evict).
    pd (P + D, a _PD / _PDSub): q / k / v are vLLM's PRE-conv rows; the pack is _pack_conv (conv + SiLU + vLLM's conv-state update,
    per raw lens a block table next to the map).  A fresh build packs without the state write and writes the states after c()
    succeeded (an exception before that leaves vLLM's conv states as they were: the caller can still run vLLM's conv)."""
    import kda_b200
    from kda_b200 import arms as AR
    from ops import resolve_spec
    import pack_inputs as PK
    H, T = q.shape[2], q.shape[1]
    rule = rule or REUSE_V3
    bucket = BUCKET if bucket is None else bucket
    if bucket:
        plens_t, spec0 = _bucket_of(lens, H, pad)
        key = (plens_t, spec0, H, pad, rule, "b")
    else:
        key = (tuple(lens), H, pad, rule)
    ns = (MODE, "b" if bucket else "r", pad, rule)   # LRU namespace: one per A / B mode (serving runs one); shared keys stay shared
    cur = torch.cuda.current_stream()
    if _S[0] is None:
        _S[0] = torch.cuda.Stream()
    S = _S[0]
    S.wait_stream(cur)
    try:
        with torch.inference_mode(False), torch.cuda.stream(S):
            e = _V3.get(key)
            if e is not None:
                _V3.move_to_end(key)

            def raw_map(e):
                """(mp, idx, padded) of this call's raw lens: the entry's own (raw keys) or its per-raw-lens map (bucket)"""
                if not bucket:
                    return e["mp"], e["idx"], e["padded"]
                mk = tuple(lens)
                m = e["maps"].get(mk)
                if m is None:
                    m = e["maps"][mk] = _layout_dev(lens, e["plens"], q.device)
                    STATS["bucket_maps"] = STATS.get("bucket_maps", 0) + 1
                    while len(e["maps"]) > max(1, BUCKET_MAPS):
                        e["maps"].popitem(last=False)    # its tensors are only read on S (stream-ordered reuse of the memory)
                else:
                    e["maps"].move_to_end(mk)
                return m

            def pd_blk(e):
                """P + D: the _pack_conv block table of this call's raw lens on the entry's padded lens (cached per raw lens)"""
                d = e.setdefault("pdblk", collections.OrderedDict())
                mk = (tuple(lens), PD_CFG[0])
                b = d.get(mk)
                if b is None:
                    b = d[mk] = PK.to_dev(PK.conv_blocks(lens, e["plens"], PD_CFG[0]), q.device)
                    while len(d) > max(1, BUCKET_MAPS):
                        d.popitem(last=False)
                else:
                    d.move_to_end(mk)
                return b

            def do_pack(e, mp, wstate=True):
                if pd is not None:
                    pd.pack(pd_blk(e), q, k, v, graw[0] if graw is not None else g, beta, graw[1] if graw is not None else None,
                            graw[2] if graw is not None else None, e["own"], remap=graw is not None, wstate=wstate)
                    if pd.taps is not None:          # CHECK: the conv'd rows this call consumes, in token order
                        pd.tap(e["own"][:3], raw_map(e)[1] if raw_map(e)[2] else None)
                    return
                if graw is not None:
                    PK.pack(mp, q, k, v, graw[0], beta, graw[1], graw[2], e["own"], remap=True)
                else:
                    PK.pack(mp, q, k, v, g, beta, None, None, e["own"], remap=False)

            if e is None or e["c"] is None:
                if bucket:
                    plens = list(plens_t)
                    Tp = sum(plens)
                    e = dict(maps=collections.OrderedDict(), plens=plens)
                    mp, idx, padded = raw_map(e)
                else:
                    plens0, spec0 = PK.padded_route(lens, H, pad)
                    plens, mp, idx, padded = PK.layout(lens, pad, q.device, plens=plens0)
                    Tp = len(mp)
                    e = dict(mp=mp, idx=idx, padded=padded, plens=plens)
                bf = torch.bfloat16
                own = [torch.empty(1, Tp, H, 128, dtype=bf, device=q.device) for _ in range(4)]
                own.append(torch.empty(1, Tp, H, dtype=bf, device=q.device))
                e.update(own=own, A=torch.zeros_like(A) if graw is not None else A.clone(),
                         dt=torch.zeros_like(dt) if graw is not None else dt.clone(), own_st=st.clone(), c=None, graph=None, failed=False,
                         obuf=None, ns=ns)  # obuf: the gathered output when padded (allocated at first use: the split writes into odst)
                do_pack(e, mp, wstate=False)
                spec = spec0 or AR.route_batch(list(plens), H, True) or resolve_spec(list(plens), H)
                c = kda_b200.make_call(*own, e["A"], e["dt"], initial_state=e["own_st"], spec=spec, cu_seqlens=list(plens))
                c()
                if pd is not None:                  # P + D: the conv states, now that the fresh build ran (see the docstring)
                    pd.pack(pd_blk(e), q, k, v, None, None, None, None, e["own"][:3], remap=False, wstate=True, rows=False)
                    _inc("pd_state_deferred")
                STATS["path"] = "fresh"
                STATS["fresh_" + AR.arm(c.spec)["world"]] = STATS.get("fresh_" + AR.arm(c.spec)["world"], 0) + 1
                if _keep_v3(c, rule):      # it reads e's buffers in place (+ refresh() for what it laid out): kept, graphed next time
                    e["c"] = c
                    _V3[key] = e
                    _v3_evict(S, ns)
            else:
                c = e["c"]
                if bucket and tuple(lens) not in e["maps"]:
                    STATS["bucket_saved"] = STATS.get("bucket_saved", 0) + 1    # a raw-lens key would have rebuilt here
                mp, idx, padded = raw_map(e)
                do_pack(e, mp)
                if graw is None:           # bounded gate: A_log / dt_bias are per layer (the remap path's A = dt = 0 never change)
                    e["A"].copy_(A.reshape(e["A"].shape))
                    e["dt"].copy_(dt.reshape(e["dt"].shape))
                    c.refresh()
                e["own_st"].copy_(st)
                if GRAPH and e["graph"] is None and not e["failed"]:
                    try:
                        gr = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gr, stream=S):
                            c()
                        e["graph"] = gr
                    except Exception as ex:  # noqa: BLE001
                        e["failed"] = True
                        STATS["errors"].append(f"graph v3 {H} {len(lens)}: {type(ex).__name__}: {str(ex)[:200]}")
                if e["graph"] is not None:
                    e["graph"].replay()
                    STATS["graphed"] = STATS.get("graphed", 0) + 1
                    STATS["path"] = "graph"
                else:
                    c()
                    STATS["path"] = "eager-reuse"
                STATS["reused"] = STATS.get("reused", 0) + 1
            o = c.out
            if padded:
                if odst is None:
                    if e["obuf"] is None:            # bucket: Tp rows, every raw lens of the bucket uses its first T rows
                        e["obuf"] = torch.empty(1, c.out.shape[1] if bucket else T, H, 128, dtype=torch.bfloat16, device=q.device)
                    o = e["obuf"][:, :T] if bucket else e["obuf"]
                else:
                    o = odst
                torch.index_select(c.out, 1, idx, out=o)
                STATS["padded"] = STATS.get("padded", 0) + 1
            elif odst is not None:
                odst.copy_(c.out)
                o = odst
            return o, (c.st if c.st is not None else c.fin_box[0])
    finally:
        cur.wait_stream(S)


def _ours_inplace(q, k, v, g, beta, A, dt, st, lens, graw):
    """MODE 'ours:inplace' (pack lever (i), e2e/inplace.py, ksc/plan/e2e/PACK_LEVER.md): q / k / v read where vLLM's pooled conv wrote
    them (fixed pointers -> CUDA graph on vLLM's own tensors), pre-pass = gate + beta only; a call that needs padding / a non-route world /
    non-dense inputs runs v3 (the copy path, with call reuse) unchanged"""
    import inplace as IP
    if _S[0] is None:
        _S[0] = torch.cuda.Stream()
    r = IP.call(q, k, v, g, graw, beta, A, dt, st, lens, S=_S[0], stats=STATS)
    return r if r is not None else _ours_v3(q, k, v, g, beta, A, dt, st, lens, graw, PAD)


def reset():
    """drop every cached call / graph / buffer (between scenarios: the per-shape caches of all modes add up, e2e14 long32k OOM)"""
    import inplace as IP
    IP.reset()
    if _CPPH or _CPPR or _CPPN:                    # CPP: its programs name the graphs freed below
        _cpp_drop()
    torch.cuda.synchronize()
    for e in _V3.values():
        _free_v3(e)
    _V3.clear()
    _SPLITC.clear()
    _BKEY.clear()
    _PDB.clear()
    for c in _CALLS.values():
        _free_call(c)
    _CALLS.clear()
    for c in _EAGER.values():
        _release(c)
    _EAGER.clear()
    for e in _SG.values():
        _free_sg(e)
    _SG.clear()
    _lean_gc(force=True)
    _LPOOL.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _zfill(src, graw, out=None):
    """src with its gate filled: the raw gate remapped (into out if given) when the caller passed g = None"""
    if src[3] is not None:
        return src
    from gate_remap import remap
    rg, A, dt = graw
    z = out if out is not None else torch.empty(rg.shape, dtype=torch.bfloat16, device=rg.device)
    remap(rg, A, dt, out=z)
    return src[:3] + (z, src[4], torch.zeros_like(src[5]), torch.zeros_like(src[6]))


_EAGER = collections.OrderedDict()


def _ours_eager(kda_b200, AR, resolve_spec, H, key, src, st, lens, graw):
    """ours without copies: one route call object per shape, vLLM's tensors bound into it per call (RouteCall reads .inp / .st0 when
    called), eager launch.  Pays the host work of every launch (no graph) but none of the q / k / v / z copies."""
    src = _zfill(src, graw)
    c = _lru_hit(_EAGER, key)
    if c is not None:
        cu = c.inp[7]
        c.inp, c.st0 = tuple(x.reshape(y.shape) for x, y in zip(src, c.inp[:7])) + (cu,), st
        c()
        STATS["path"] = "eager-rebind"
        STATS["rebound"] = STATS.get("rebound", 0) + 1
        return c.out, (c.st if c.st is not None else c.fin_box[0])
    spec = None
    if AR.route_batch(list(lens), H, True) is None:
        spec = resolve_spec(list(lens), H)
    c = kda_b200.make_call(*src, initial_state=st, spec=spec, cu_seqlens=list(lens))
    c()
    STATS["path"] = "fresh"
    if c.h0 and AR.arm(c.spec)["world"] == "route" and hasattr(c, "inp"):
        _lru_put(_EAGER, key, c, CACHE_CAP, _release, _S[0])     # runs on _S[0] (_ours_call): synchronised before an eviction
    return c.out, (c.st if c.st is not None else c.fin_box[0])


def _ours_on_stream(kda_b200, AR, resolve_spec, H, key, src, st, lens, S, graw=None):
    """all of ours on one side stream S: the FlashInfer workspace binds to the stream it is warmed on, and graphs cannot be captured on
    vLLM's (default) stream"""
    if True:
        c = _CALLS.get(key) if REUSE else None
        if c is not None:
            if src[3] is None:                      # the remap writes the call's own z: no z temporary, no z copy
                _zfill(src, graw, out=c.own[3])
                src = src[:3] + (None, src[4])
            for d_, s_ in zip(c.own, src):
                if s_ is not None:
                    d_.copy_(s_.reshape(d_.shape))
            c.own_st.copy_(st)
            if GRAPH and c.graph is None and not c.graph_failed:
                try:
                    g_ = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_, stream=S):
                        c()
                    c.graph = g_
                except Exception as ex:  # noqa: BLE001  eager reuse is still right (own buffers)
                    c.graph_failed = True
                    STATS["errors"].append(f"graph {key[1]} {len(key[0])}: {type(ex).__name__}: {str(ex)[:200]}")
            STATS["path"] = "graph" if c.graph is not None else "eager-reuse"
            if c.graph is not None:
                c.graph.replay()
                STATS["graphed"] = STATS.get("graphed", 0) + 1
            else:
                c()
            STATS["reused"] = STATS.get("reused", 0) + 1
            _CALLS.move_to_end(key)
            return c.out, (c.st if c.st is not None else c.fin_box[0])
        src = _zfill(src, graw)
        own = tuple(s_.contiguous().clone() if REUSE else s_.contiguous() for s_ in src)
        own_st = st.clone() if REUSE else st
        spec = None
        if AR.route_batch(list(lens), H, True) is None:
            spec = resolve_spec(list(lens), H)      # a shape with no routed row: the e2e harness's borrowed arm
        c = kda_b200.make_call(*own, initial_state=own_st, spec=spec, cu_seqlens=list(lens))
        STATS["path"] = "fresh"
        c()
        if REUSE and c.h0 and AR.arm(c.spec)["world"] == "route":     # RouteCall reads c.inp / c.st0 per call; the CP / pad worlds lay
            c.own, c.own_st, c.graph, c.graph_failed = own, own_st, None, False   # their inputs out at construction: no reuse there
            _lru_put(_CALLS, key, c, CACHE_CAP, _free_call, S)
        return c.out, (c.st if c.st is not None else c.fin_box[0])


def _sota_call(arm, q, k, v, g, beta, A, dt, st, lens):
    """a scoreboard SOTA arm (e2e/ops.py _Sota -> sota.Arm, FlashInfer backends) the way a serving stack would call it: eager, built on
    vLLM's tensors per call (no copies; its host work is paid every call), the FP32 state updated in place"""
    from ops import _Sota
    st = st.contiguous()
    a = _Sota(arm, q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(), A, dt, st, list(lens), "lb")
    a()
    STATS["path"] = "sota-eager"
    return a.out, a.a.st                             # sota.Arm keeps the final state in its own .st (e2e14: state check 1.0)


_SG = collections.OrderedDict()


def _free_sg(e):
    """one _SG entry (a SOTA arm + its graph): the graph, then the buffers (the caller synchronised the side stream)"""
    gr = e.get("graph")
    if gr is not None:
        gr.reset()
    e.clear()


def _ninja_on_path():
    """FlashInfer's Cake JIT needs ninja.  Put the venv's bin on PATH only here, at the first FlashInfer-backend call after the model has
    loaded: with ninja on PATH from the start, vLLM's own FlashInfer MoE switched to downloading cubins (e2e17: 13 min of download
    retries, and a different vLLM baseline)."""
    import shutil
    import sys
    if shutil.which("ninja") is None:
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")


def _fi_backend(mode):
    """'fi:<backend>[@lb][+g]' -> the e2e/ops.py _FI backend string ('cudnn', 'cake/pool16', ...)"""
    b = mode[3:]
    if b.endswith("+g"):
        b = b[:-2]
    return b[:-3] if b.endswith("@lb") else b


def _fi_exact(mode):
    """a 'fi:' mode runs a softplus model's own unbounded gate, except 'fi:<backend>@lb[+g]': the same softplus -> lb * sigmoid(z) remap
    ours runs (e2e/gate_remap.py, lb -5), i.e. the gate of the e2e6 / e2e8 'cuDNN (lb -5)' SOTA rows (e2e/sublayer.py 'fi:cudnn@lb').
    0c's S arm (ksc/plan/e2e_share/PLAN_1206_FAIR_E2E.md): fi:cudnn@lb (+g in the graph regime) -- the best graph-captured FlashInfer
    row in every Kimi-48B chunk cell at H 32 / 16 / 8 / 4 (results/e2e8/final_table.md), on the gate and fp32 state ours runs"""
    return mode.startswith("fi:") and not mode.removesuffix("+g").endswith("@lb")


def _sota_graph_call(mode, q, k, v, g, beta, A, dt, st, lens, gate):
    """mode '<sota:arm | fi:backend>+g': the SOTA arm with ours' serving machinery (copy into its own buffers, CUDA graph of the call from
    the second call of a shape, side stream) -- the like-for-like pairing of 'ours' (copy + graph); the eager modes pair with
    'ours:eager'.  Falls back to eager when the arm cannot be captured."""
    from ops import _FI, _Sota
    base = mode[:-2]
    if base.startswith("fi:"):
        _ninja_on_path()
    key = (base, tuple(lens), q.shape[2])
    src = (q, k, v, g, beta)
    cur = torch.cuda.current_stream()
    if _S[0] is None:
        _S[0] = torch.cuda.Stream()
    S = _S[0]
    S.wait_stream(cur)
    try:
        with torch.inference_mode(False), torch.cuda.stream(S):
            e = _lru_hit(_SG, key)
            if e is None:
                own = tuple(x.contiguous().clone() for x in src)
                own_st = st.contiguous().clone()
                if base.startswith("fi:"):
                    obj = _FI(_fi_backend(base), *own, A.clone(), dt.clone(), own_st, list(lens), gate)
                    fin = lambda: obj.st      # noqa: E731
                else:
                    obj = _Sota(base[5:], *own, A.clone(), dt.clone(), own_st, list(lens), "lb")
                    obj()
                    fin = lambda: obj.a.st    # noqa: E731  sota.Arm: h0 from own_st (its st0), final state in .st
                st_dst = obj.st0 if base.startswith("fi:") else own_st    # _FI keeps its own (bf16 for pool16) copy of h0
                e = dict(obj=obj, own=own, own_st=st_dst, fin=fin, graph=None, failed=False)
                _lru_put(_SG, key, e, CACHE_CAP, _free_sg, S)
                STATS["path"] = "sota-fresh"
                return obj.out, fin().float()
            for d_, s_ in zip(e["own"], src):
                d_.copy_(s_.reshape(d_.shape))
            e["own_st"].copy_(st)
            if e["graph"] is None and not e["failed"]:
                try:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, stream=S):
                        e["obj"]()
                    e["graph"] = gr
                except Exception as ex:  # noqa: BLE001
                    e["failed"] = True
                    STATS["errors"].append(f"graph {base}: {type(ex).__name__}: {str(ex)[:200]}")
            if e["graph"] is not None:
                e["graph"].replay()
                STATS["path"] = "sota-graph"
                STATS["graphed"] = STATS.get("graphed", 0) + 1
            else:
                e["obj"]()
                STATS["path"] = "sota-eager-reuse"
            return e["obj"].out, e["fin"]().float()
    finally:
        cur.wait_stream(S)


def _fi_call(backend, q, k, v, g, beta, A, dt, st, lens, gate):
    """flashinfer.recurrent_kda(backend=...) eager on vLLM's tensors (e2e/ops.py _FI: 'cake/pool16' = Cake on the model's exact unbounded
    softplus gate, bf16 state pool -- FlashInfer 0.7.2.post1 takes the unbounded gate only that way; 'cudnn', 'auto', ... on the clamped
    gate).  Final state returned in fp32 for vLLM's pool."""
    _ninja_on_path()
    from ops import _FI
    a = _FI(backend, q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(), A, dt, st.contiguous(), list(lens),
            gate)                                    # the constructor runs the call once
    STATS["path"] = "fi-eager"
    return a.out, a.st.float()


def _ref_call(q, k, v, g, beta, st, lens):
    from fla.ops.kda import chunk_kda
    cu = None
    if len(lens) > 1:
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.long, device=q.device)
    H = q.shape[2]
    return chunk_kda(q, k, v, g, beta, A_log=torch.zeros(H, device=q.device), dt_bias=torch.zeros(H * 128, device=q.device),
                     initial_state=st, output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                     use_beta_sigmoid_in_kernel=True, state_v_first=True, safe_gate=True, lower_bound=LB, cu_seqlens=cu)


def _dispatch(q, k, v, g, beta, A, dt, st, lens, graw, exact, odst=None, pd=None):
    """one call of the current MODE on (q, k, v, g | graw, beta, A, dt, st, lens) -> (o, final state); odst: v3 writes its output there.
    pd (P + D): q / k / v are pre-conv rows; only the PD modes get here with it (v3: _pack_conv; 'ref:pd': our conv, then fla)"""
    if MODE == "ref":
        return _ref_call(q, k, v, g, beta, st, lens)
    if MODE == "ref:pd":
        if pd is None:
            return _ref_call(q.contiguous(), k.contiguous(), v.contiguous(), g, beta, st, lens)
        qc, kc, vc = pd.dense(q, k, v, lens, wstate=False)
        r = _ref_call(qc, kc, vc, g, beta, st, lens)
        pd.dense(q, k, v, lens, rows=False)          # the conv states after the call ran (as v3's fresh build)
        return r
    assert pd is None or MODE in V3_MODES, f"MODE {MODE!r} has no P + D path (the caller runs vLLM's conv first)"
    if MODE.endswith("+g"):
        return _sota_graph_call(MODE, q, k, v, g, beta, A, dt, st, lens, "softplus" if exact else "lb")
    if MODE.startswith("fi:"):
        return _fi_call(_fi_backend(MODE), q, k, v, g, beta, A, dt, st, lens, "softplus" if exact else "lb")
    if MODE.startswith("sota:"):
        return _sota_call(MODE[5:], q, k, v, g, beta, A, dt, st, lens)
    if MODE == "ours:inplace":
        return _ours_inplace(q, k, v, g, beta, A, dt, st, lens, graw)
    if MODE in V3_MODES:
        return _ours_v3(q, k, v, g, beta, A, dt, st, lens, graw, 0 if MODE == "ours:nopad" else PAD,
                        "route" if MODE == "ours:rebuild" else None, odst=odst, bucket=False if MODE == "ours:nobucket" else None,
                        pd=pd)
    return _ours_call(q, k, v, g, beta, A, dt, st, lens, graw)


# ----------------------------------------------------------------------------------------- mixed decode + prefill split (MIX_SPLIT.md)
def _inc(name, k=1):
    STATS[name] = STATS.get(name, 0) + k


_CG = [None]          # (BreakableCUDAGraphCapture, is_forward_context_available, get_forward_context) once imported; False: no vLLM


def _cg_count():
    """count this call's vLLM CUDA-graph context (ksc/plan/e2e/GRAPH_TTFT.md): cg_cap = inside a breakable capture (vLLM runs the eager
    break once at capture time), cg_pw = a step dispatched to a (breakable) piecewise graph (this call runs in its eager break at replay),
    cg_none = an eager step or no forward context.  Host only: nothing is launched or synchronised."""
    m = _CG[0]
    if m is None:
        try:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
            from vllm.forward_context import get_forward_context, is_forward_context_available
            m = _CG[0] = (BreakableCUDAGraphCapture, is_forward_context_available, get_forward_context)
        except Exception:  # noqa: BLE001
            m = _CG[0] = False
    if not m:
        return
    if m[0].current() is not None:
        _inc("cg_cap")
    elif m[1]() and getattr(m[2]().cudagraph_runtime_mode, "name", "") == "PIECEWISE":
        _inc("cg_pw")
    else:
        _inc("cg_none")


def _split_plan(lens, T):
    """how one call splits (cached per lens: every KDA layer of a step has the same lens).  None: nothing to split (no short sequence, or
    the lens do not cover the T tokens); 'all': every non-empty sequence is short (the caller runs the original); else a dict:
      short / long        row ids: sequences of 1..SPLIT_L tokens / longer (empty rows are in neither: their final state is h0, as is)
      lens_s / lens_l     their lengths
      tok_s / tok_l       (t0, t1) when their tokens form one run (zero-copy slices), else None (index gather / scatter)
      rows_l              (r0, r1) when the long rows are consecutive (a state view), else None
      reloc               a long row p: vLLM's recurrent op reads state index <= 0 as 'no state', so a short row 0 runs in row p (free
                          once the long call has taken its h0; the long call's final state overwrites it afterwards)"""
    key = (tuple(lens), SPLIT_L, SPLIT_MIN, MODE)      # per MODE: the rule's call counts must not leak between A / B modes
    sp = _SPLITC.get(key, False)
    if sp is not False:
        _SPLITC.move_to_end(key)
        return sp
    sp = None
    if sum(lens) == T:
        short = [i for i, n in enumerate(lens) if 0 < n <= SPLIT_L]
        long_ = [i for i, n in enumerate(lens) if n > SPLIT_L]
        if short and not long_:
            sp = "all"
        elif len(short) >= max(1, SPLIT_MIN):
            offs = [0]
            for n in lens:
                offs.append(offs[-1] + n)

            def run(rows):                   # one token run iff every row strictly between them that is not theirs is empty
                rs = set(rows)
                ok = all(lens[j] == 0 or j in rs for j in range(rows[0], rows[-1] + 1))
                return (offs[rows[0]], offs[rows[-1] + 1]) if ok else None
            sp = dict(short=short, long=long_, lens_s=[lens[i] for i in short], lens_l=[lens[i] for i in long_], offs=offs,
                      tok_s=run(short), tok_l=run(long_),
                      rows_l=(long_[0], long_[-1] + 1) if long_ == list(range(long_[0], long_[-1] + 1)) else None,
                      rows_s=(short[0], short[-1] + 1) if short == list(range(short[0], short[-1] + 1)) else None,
                      reloc=long_[0] if short[0] == 0 else None, dev={}, calls=0, N=sum(lens[i] for i in long_))
    _SPLITC[key] = sp
    while len(_SPLITC) > 16:
        _SPLITC.popitem(last=False)
    return sp


def _split_take(sp, H):
    """does this call split (a plan dict: it has short and long sequences)?  'min': always (SPLIT_MIN applied at plan creation).
    'fit': n >= n_min(H, N); below it only while the lens are new -- the first SPLIT_STABLE calls with these lens (a vLLM step's 20 KDA
    layers): under churn the unsplit call object (its key holds n) would be a rebuild, the split's prefill-only key a bucket hit; once
    the lens repeat across steps (steady state, where the b200r6 bench measured split < nosplit only from n_min on) the unsplit call
    is built once and reused"""
    sp["calls"] += 1
    if SPLIT_RULE != "fit":
        return True
    if len(sp["short"]) >= split_nmin(H, sp["N"]):
        return True
    if sp["calls"] <= SPLIT_STABLE:
        _inc("split_churn")
        return True
    _inc("split_below_nmin")
    return False


def _dev(sp, name, dev):
    """a split plan's device index tensor (built once per lens; pinned host copy, non-blocking: no GPU -> CPU sync)"""
    t = sp["dev"].get(name)
    if t is not None:
        return t
    offs = sp["offs"]
    dtype = torch.int32
    if name == "cu_s":
        vals = [0]
        for n in sp["lens_s"]:
            vals.append(vals[-1] + n)
    elif name == "idx_s":                    # state rows of the short sequences (row 0 -> reloc); 2-D when some have > 1 token
        rows = [sp["reloc"] if (r == 0 and sp["reloc"] is not None) else r for r in sp["short"]]
        L = max(sp["lens_s"])
        if L == 1:
            vals = rows
        else:                                # read at column 0, final write at column len - 1, no intermediate writes (index 0)
            vals = []
            for r, n in zip(rows, sp["lens_s"]):
                row = [0] * L
                row[0] = row[n - 1] = r
                vals.append(row)
    elif name in ("tok_s", "tok_l"):
        dtype = torch.int64
        vals = [t for i in sp["short" if name == "tok_s" else "long"] for t in range(offs[i], offs[i + 1])]
    else:                                    # rows_l / rows_s
        dtype = torch.int64
        vals = sp["long" if name == "rows_l" else "short"]
    t = torch.tensor(vals, dtype=dtype)
    if dev.type == "cuda":
        t = t.pin_memory().to(dev, non_blocking=True)
    sp["dev"][name] = t
    return t


def _run_short(sp, q, k, v, dec, st, o, qkv_s=None):
    """the short sequences through vLLM's own op (SPLIT_OP), the model's raw gate and lower bound (vLLM's decode semantics), in place on
    their rows of st; outputs into o.  qkv_s (P + D): their conv'd q / k / v, dense in short-token order (q / k / v are pre-conv)"""
    rg, rb, A0, dt0, lb = dec
    H, D, dev = q.shape[2], q.shape[3], q.device
    lens_s = sp["lens_s"]
    ts = sp["tok_s"]
    if ts is not None:
        sl = slice(*ts)
        qs, ks, vs, gs, bs, os_ = q[:, sl], k[:, sl], v[:, sl], rg[:, sl], rb[:, sl], o[:, sl]
    else:
        ti = _dev(sp, "tok_s", dev)
        if qkv_s is None:
            qs, ks, vs = (x.index_select(1, ti) for x in (q, k, v))
        gs, bs = (x.index_select(1, ti) for x in (rg, rb))
        os_ = torch.empty(1, ti.numel(), H, D, dtype=o.dtype, device=dev)
    if qkv_s is not None:
        qs, ks, vs = qkv_s
    op = "recurrent" if (SPLIT_OP == "packed" and max(lens_s) > 1) else SPLIT_OP
    if op != "chunk":
        if not (qs.stride(1) == ks.stride(1) == vs.stride(1)) or any(x.stride()[2:] != (D, 1) for x in (qs, ks, vs)):
            qs, ks, vs = (x.contiguous() for x in (qs, ks, vs))
        p = sp["reloc"]
        try:
            from vllm.models.kimi_k3.nvidia.ops.third_party import kda as KO
            idx = _dev(sp, "idx_s", dev)
            if op == "packed":
                n = len(lens_s)
                mixed = torch.cat([x.reshape(n, H * D) for x in (qs, ks, vs)], dim=1)
                f, a = KO.fused_recurrent_kda_packed_decode, dict(mixed_qkv=mixed, state_indices=idx)
            else:
                f, a = KO.fused_recurrent_kda, dict(q=qs, k=ks, v=vs, cu_seqlens=_dev(sp, "cu_s", dev), ssm_state_indices=idx)
            if p is not None:
                st[p].copy_(st[0])
            f(raw_g=gs, raw_beta=bs, A_log=A0, dt_bias=dt0, lower_bound=lb, initial_state=st, out=os_, **a)
            if p is not None:
                st[0].copy_(st[p])
                _inc("split_reloc")
            _inc("split_op_" + op)
        except Exception as ex:  # noqa: BLE001  nothing launched (Python-side checks / JIT): row 0 still holds its h0; row p is rewritten
            STATS["errors"].append(f"split op {op}: {type(ex).__name__}: {str(ex)[:200]}")       # by the long call's final state
            op = "chunk"
    if op == "chunk":                        # the original on the subset (compact states; its final state is a new tensor)
        rs = sp["rows_s"]
        sts = st[rs[0]:rs[1]] if rs is not None else st.index_select(0, _dev(sp, "rows_s", dev))
        _, fs = _ORIG[0](qs, ks, vs, gs, bs, A0, dt0, initial_state=sts, output_final_state=True, lower_bound=lb,
                         use_qk_l2norm_in_kernel=True, cu_seqlens=_dev(sp, "cu_s", dev), out=os_)
        if rs is not None:
            sts.copy_(fs)
        else:
            st.index_copy_(0, _dev(sp, "rows_s", dev), fs)
        _inc("split_op_chunk")
    if ts is None:
        o.index_copy_(1, ti, os_)


def _split_call(sp, q, k, v, g, beta, A, dt, st, graw, exact, dec, pd=None):
    """a mixed call: the long sequences through _dispatch (ours / ref), then the short ones through vLLM's op (_run_short), in place on
    st (the call's state tensor, returned as the final state: short rows updated by the op, long rows overwritten by the long call's final
    state); the output merged in the call's token order.  pd (P + D): q / k / v pre-conv; the long call packs its sequences' conv
    (block sequence j -> vLLM's sequence long[j]), then one _pack_conv launch convolves the short sequences into dense rows (+ their
    conv states) for vLLM's op"""
    T, H, D, dev = q.shape[1], q.shape[2], q.shape[3], q.device
    with torch.inference_mode(False):        # written by the v3 path outside inference mode (an inference tensor would refuse it)
        o = torch.empty(1, T, H, D, dtype=torch.bfloat16, device=dev)
    tl = sp["tok_l"]
    if tl is not None:
        sl = slice(*tl)
        take, odst = (lambda x: x[:, sl]), o[:, sl]
    else:
        ti = _dev(sp, "tok_l", dev)
        take, odst = (lambda x: x.index_select(1, ti)), None
        _inc("split_gather_long")
    rl = sp["rows_l"]
    stl = st[rl[0]:rl[1]] if rl is not None else st.index_select(0, _dev(sp, "rows_l", dev))
    grl = (take(graw[0]),) + tuple(graw[1:]) if graw is not None else None
    ol, fl = _dispatch(take(q), take(k), take(v), take(g) if g is not None else None, take(beta), A, dt, stl, sp["lens_l"], grl, exact,
                       odst=odst, pd=pd.sub(sp, q.device) if pd is not None else None)
    # ^ may raise: nothing of st written yet (the caller can still run the original); P + D: nor any conv state (fresh builds defer it)
    try:
        if odst is None:
            o.index_copy_(1, ti, ol)
        elif ol.data_ptr() != odst.data_ptr():
            odst.copy_(ol)
        if sp["tok_s"] is None:
            _inc("split_gather_short")
        qkv_s = pd.short(sp, q, k, v) if pd is not None else None
        _run_short(sp, q, k, v, dec, st, o, qkv_s=qkv_s)
        if rl is not None:
            st[rl[0]:rl[1]].copy_(fl)
        else:
            st.index_copy_(0, _dev(sp, "rows_l", dev), fl)
    except Exception as ex:
        ex.kda_state_written = True          # st's rows may be half-updated: the original on it would be wrong
        raise
    _inc("split_calls")
    _inc("split_short_seqs", len(sp["short"]))
    if pd is not None:
        pd.done = True
    return o, st


# ------------------------------------------------------------------------------- LEAN: the plugin call's host time (results/lean/LEAN.md)
# KDA_PLUGIN_LEAN=1 (default 0; arm suffix '~ln1' / '~ln0' below): MODE in V3_MODES (P + D only in a P + D mode) without CHECK / KDA_DUMP
# runs _patched_lean.
# Why: eager GLM-5.3-Flash prefill steps <= 8K are host-bound for every arm, so the plugin's host per KDA call decides those rows
# (results/fair0c_eg/GLM_HOST.md: 282 us per split call [1] * 32 + [8192] at H16 on the 5090 node, FlashKDA ~0-0.04 ms).  Levers:
#   h6  a split call's short sequences run in a CUDA graph: the v3 entry owns a sub-entry per short layout (key: B, short rows, their
#       lengths, the long rows, gate kind, lower bound) with dense short q / k / v / raw gate / beta rows, fp32 state rows for all B
#       sequences (row r of vLLM's state tensor -> pool row r + 1: vLLM's op reads state index 0 as 'no state', so no row-0
#       relocation; views of one pool per H, _LPOOL) and the decode op's A_log / dt_bias (the bounded gate: the entry's own per-layer
#       A / dt; the remap gate: the sub-entry's own copies).  Its graph = vLLM's fused_recurrent_kda on those rows (the model's raw gate,
#       lower bound, A_log / dt_bias: vLLM's decode semantics), then the routed call's long final states -> their pool rows; it replays
#       right after the entry's own graph (the routed call stays in that one graph: FlashInfer's prefill workspace refuses a second
#       capture).  Per call: ONE pack launch (pack_inputs._pack2: the long rows as _pack, the short rows -- absolute source rows, gate
#       never remapped --, the A / dt copy, the state tensor -> the call's h0 input + the pool rows), refresh, 2 replays, ONE post launch
#       (pack_inputs._post: the long output gathered + the short output copied into `out` when given, the pool rows -> the state tensor:
#       st updated in place, as the split always did).  Captured at the layout's first call on an entry that has its graph (after a
#       warm-up launch of vLLM's op on state index 0 = no state: compiles / loads it outside the capture), with CUDAGraph.capture_begin /
#       capture_end on the side stream (no device sync, no empty_cache: a new layout mid-serving does not drain the GPU); the entry and
#       its graph come from the default path as before (fresh build, then the capture at its second call).  Sub-entries per entry: an
#       LRU of LEAN_SUB; an evicted one is freed once an event recorded behind its last use has passed.
#       P + D (ours:pdall / the PD modes; Kimi's O arm): the long rows by the entry's _pack_conv launch (the default path's), the short
#       rows by ONE dense _pack_conv launch into the sub-entry's rows (conv'd q / k / v + their conv states, + the raw gate / beta role),
#       the state rows + the decode op's A / dt by pack_inputs._stcp; conv states advanced exactly as the default reuse path; unsplit
#       P + D calls stay on the default path (h2 only).
#   h2  pack_inputs._launch_fast: the pack / pack_conv / stcp / post launches without Triton's binder / launch metadata / hook calls
#       and with raw device pointers (see there).
#   h3  less glue: _patched_lean (no per-call imports / getenv / kw dict, no-op reshape / .to / .contiguous skipped), the lean paths run
#       on the caller's stream (replays need no side stream; every default-path call orders its side stream against the caller's both
#       ways) without inference-mode switches, the bounded gate's A / dt copies and the h0 copy folded into the pack launch, the v3 reuse
#       path (_lean_v3) gathers a padded output straight into `out` (one _post launch, _lean_gather: results/cpp/CPP.md item 1b); beta
#       keeps its token stride (_bf_rows: vLLM's row-strided in_proj column goes to the packs as is, no clone + copy kernel; item 1a).
# 0 = today's code path exactly (no LEAN branch is taken).  LEAN_H6 / pack_inputs.FAST: bench switches (attribution) inside LEAN.
LEAN = os.environ.get("KDA_PLUGIN_LEAN", "0") == "1" or os.environ.get("KDA_PLUGIN_CPP", "0") == "1"   # CPP (below) implies LEAN
_LEAN_ENV = LEAN
LEAN_H6 = True
LEAN_SUB = int(os.environ.get("KDA_PLUGIN_LEAN_SUB", "4"))
# KDA_PLUGIN_LEAN_ST: "copy" (default) = the split updates the call's state tensor in place (the post launch copies the pool rows back),
# "own" = the final state returned is the pool rows (a view, valid until the next lean split call; vLLM scatters it at once): no copy
# back -- the short rows' states cross HBM twice instead of four times (the in-place contract of the split is dropped)
LEAN_ST = os.environ.get("KDA_PLUGIN_LEAN_ST", "copy")
_LEAN_DUMP = os.environ.get("KDA_DUMP")         # read once (LEAN): a dump run takes the default path
_LPOOL = {}         # (H, device) -> fp32 state pool [cap, H, 128, 128]; every lean sub-entry's state rows are a prefix view of one
_LGRAVE = []        # (event, sub-entry): evicted lean sub-entries, freed once the event (recorded behind their last use) has passed
_LM = {}            # hoisted modules: pack_inputs, vLLM's kda op module


def _lm(name):
    m = _LM.get(name)
    if m is None:
        if name == "PK":
            import pack_inputs as m
        else:
            from vllm.models.kimi_k3.nvidia.ops.third_party import kda as m
        _LM[name] = m
    return m


def _set_lean(on):
    """LEAN on / off for this module and pack_inputs (the arm suffix and harnesses)"""
    sys.modules[__name__].__dict__["LEAN"] = bool(on)
    _lm("PK").LEAN = bool(on)


def _lean_key(lens, H):
    """(v3 key, bucket?) of a call on lens under the current MODE -- the key _ours_v3 uses"""
    pad = 0 if MODE == "ours:nopad" else PAD
    rule = "route" if MODE == "ours:rebuild" else REUSE_V3
    if BUCKET and MODE != "ours:nobucket":
        plens_t, spec0 = _bucket_of(lens, H, pad)
        return (plens_t, spec0, H, pad, rule, "b"), True
    return (tuple(lens), H, pad, rule), False


def _bf(x, shape):
    """x.reshape(shape).to(bf16).contiguous() without the calls that would return x's own data unchanged"""
    if x.shape != shape:
        x = x.reshape(shape)
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    return x if x.is_contiguous() else x.contiguous()


def _bf_rows(x, shape):
    """beta under LEAN: x.reshape(shape) in bf16 with a unit head stride as it is -- every consumer (run2 / _pack / _pack_conv) takes
    any token stride (vLLM's beta is a row-strided in_proj column: no clone + copy kernel per call) -- else _bf (a copy)"""
    if x.shape != shape:
        x = x.reshape(shape)
    if x.dtype == torch.bfloat16 and x.stride(2) == 1:
        return x
    return _bf(x, shape)


def _f32(x, n):
    """x.reshape(n).float().contiguous() without the no-op calls"""
    if x.dim() != 1 or x.shape[0] != n:
        x = x.reshape(n)
    if x.dtype != torch.float32:
        x = x.float()
    return x if x.is_contiguous() else x.contiguous()


def _patched_lean(q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state, output_final_state, lower_bound, use_qk_l2norm_in_kernel,
                  cu_seqlens, out, _pd=None):
    """_patched under LEAN for MODE in V3_MODES (no CHECK, KDA_DUMP, extra kwargs; P + D only for a P + D mode): the same decisions,
    counters, fallbacks (P + D: vLLM's conv first, _pd.materialize) and kernel inputs; split calls through _lean_split (h6), unsplit ones
    through _lean_v3 (reuse with a graph; not P + D), each falling back to the default functions (fresh builds, anything they do not
    cover)"""
    orig = _ORIG[0]

    def kw():
        return dict(scale=scale, initial_state=initial_state, output_final_state=output_final_state, lower_bound=lower_bound,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens, out=out)

    def mat():                                     # P + D: vLLM's conv (3 launches, conv states advanced) for a path without PD
        nonlocal q, k, v
        if _pd is not None and not _pd.done:
            q, k, v = _pd.materialize()
    STATS["calls"] += 1
    _cg_count()
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    if not (D == 128 and use_qk_l2norm_in_kernel and (scale is None or abs(scale - D ** -0.5) < 1e-6)
            and (H % 8 == 0 or (SMALL_H and H in (1, 2, 4))) and (lower_bound is None or float(lower_bound) == LB)):
        STATS["fallback"] += 1
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw())
    lens = _lens(cu_seqlens, T)
    sp = None
    if len(lens) > 1 and SPLIT and MODE != "ours:nosplit":
        sp = _split_plan(lens, T)
        if sp and sp != "all" and not _split_take(sp, H):
            sp = None
    if sp == "all":
        _inc("split_all_short")
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw())
    if H % 8 and len(sp["lens_l"] if sp else lens) > 1:
        STATS["fallback"] += 1
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw())
    pd = _pd if (_pd is not None and not _pd.done) else None
    key = f"H{H} B{len(lens)} T{T}" + (" lens " + ",".join(map(str, lens)) if len(lens) <= 16 else "")
    if sp:
        key += f" split {len(sp['short'])}+{len(sp['long'])}"
    sh = STATS["shapes"]
    sh[key] = sh.get(key, 0) + 1
    beta = _bf_rows(raw_beta, (1, T, H))
    g = _bf(raw_g, (1, T, H, D))
    A = _f32(A_log, H)
    dt = _f32(g_bias, H * D) if g_bias is not None else torch.zeros(H * D, device=q.device)
    rb = raw_beta if raw_beta.shape == (1, T, H) else raw_beta.reshape(1, T, H)
    dec = (g, rb, A, dt, lower_bound)
    graw = None
    if lower_bound is None:                          # unbounded softplus: remapped inside the fused pass (V3_MODES, no CHECK)
        graw, g = (g, A, dt), None
    B = len(lens)
    if initial_state is not None:
        st = initial_state if (initial_state.dtype == torch.float32 and initial_state.is_contiguous()) else \
            initial_state.float().contiguous()
    else:
        st = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
    try:
        r = None
        if sp:
            if LEAN_H6:
                r = _lean_split(sp, q, k, v, g, beta, A, dt, st, graw, dec, out, pd=pd)
            o, fin = r if r is not None else _split_call(sp, q, k, v, g, beta, A, dt, st, graw, False, dec, pd=pd)
        else:
            if pd is None:
                r = _lean_v3(q, k, v, g, beta, A, dt, st, lens, graw, out)
            if r is None:
                o, fin = _dispatch(q, k, v, g, beta, A, dt, st, lens, graw, False, pd=pd)
                if pd is not None:
                    pd.done = True
            else:
                o, fin = r
    except Exception as ex:                          # noqa: BLE001  record, run the original
        STATS["errors"].append(f"{key}: {type(ex).__name__}: {str(ex)[:300]}")
        STATS["fallback"] += 1
        if getattr(ex, "kda_state_written", False) and st is initial_state:
            raise
        if pd is not None and pd.written:            # P + D: conv states already advanced by our conv: vLLM's conv cannot run again
            raise
        if pd is not None:
            pd.taps, pd.os = None, None
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw())
    STATS["ours"] += 1
    if out is not None:
        if o.data_ptr() != out.data_ptr():
            out.copy_(o.reshape(out.shape))
        o = out
    return o, (fin if output_final_state else None)


def _out_view(out, T, H, D):
    """`out` as the [1, T, H, D] tensor the call's output is written into, or None (the caller copies)"""
    if out is None or out.dtype != torch.bfloat16 or out.numel() != T * H * D or not out.is_contiguous():
        return None
    return out.view(1, T, H, D)


def _lean_v3(q, k, v, g, beta, A, dt, st, lens, graw, out):
    """LEAN: _ours_v3's reuse branch for an entry that already has its graph (the default path does everything else), on the caller's
    stream (graph replays need no side stream; every default-path call orders its side stream against the caller's both ways): one pack
    launch (_pack2: + the bounded gate's per-layer A / dt, + h0 -> the call's state input), refresh, replay; a padded output gathered
    into `out` when given.  None: not such a call"""
    if not GRAPH or st.dtype != torch.float32 or not st.is_contiguous():
        return None
    H, T, D = q.shape[2], q.shape[1], q.shape[3]
    key, bucket = _lean_key(lens, H)
    e = _V3.get(key)
    if e is None or e.get("c") is None or e.get("graph") is None:
        return None
    _V3.move_to_end(key)
    c = e["c"]
    if bucket:
        mk = tuple(lens)
        m = e["maps"].get(mk)
        if m is None:
            STATS["bucket_saved"] = STATS.get("bucket_saved", 0) + 1
            m = e["maps"][mk] = _layout_dev(lens, e["plens"], q.device)
            STATS["bucket_maps"] = STATS.get("bucket_maps", 0) + 1
            while len(e["maps"]) > max(1, BUCKET_MAPS):
                e["maps"].popitem(last=False)
        else:
            e["maps"].move_to_end(mk)
        mp, idx, padded = m
    else:
        mp, idx, padded = e["mp"], e["idx"], e["padded"]
    remap = graw is not None
    PK = _lm("PK")
    pk = e.get("lean_p")
    if pk is None:
        pk = e["lean_p"] = {}
    P = pk.get(remap)
    if P is None:
        try:
            P = PK.plan2(e["own"], H, D, int(mp.shape[0]), ad=None if remap else (e["A"], e["dt"]), ols=e["own_st"],
                         rows=(0, st.shape[0]), B=st.shape[0], remap=remap)
        except Exception as ex:  # noqa: BLE001  the default reuse path from now on
            STATS["errors"].append(f"lean plan {H} {len(lens)}: {type(ex).__name__}: {str(ex)[:200]}")
            P = False
        pk[remap] = P
    if P is False:
        return None
    dev = q.get_device()
    if remap:
        PK.run2(P, mp, q, k, v, graw[0], beta, graw[1], graw[2], st, dev=dev)
    else:
        PK.run2(P, mp, q, k, v, g, beta, A, dt, st, dev=dev)
        c.refresh()
    e["graph"].replay()
    ov = _out_view(out, T, H, D)
    o = c.out
    if ov is not None:
        if padded:
            _lean_gather(e, c, idx, ov, T, H, D, dev)
        else:
            ov.copy_(c.out)
        o = ov
    elif padded:
        if e["obuf"] is None:
            with torch.inference_mode(False):
                e["obuf"] = torch.empty(1, c.out.shape[1] if bucket else T, H, 128, dtype=torch.bfloat16, device=q.device)
        o = e["obuf"][:, :T] if bucket else e["obuf"]
        _lean_gather(e, c, idx, o, T, H, D, dev)
    STATS["graphed"] = STATS.get("graphed", 0) + 1
    STATS["reused"] = STATS.get("reused", 0) + 1
    STATS["path"] = "graph"
    _inc("lean_v3")
    if padded:
        STATS["padded"] = STATS.get("padded", 0) + 1
    return o, (c.st if c.st is not None else c.fin_box[0])


def _lean_gplan(e, c, T, H, D):
    """the padded v3 output gather of T real tokens as a _post plan (NS = 0, B = 0: rows only; cached per T on the entry, a bucket's raw
    lens may differ in T); False: the plan was refused (index_select then)"""
    d = e.get("lean_g")
    if d is None:
        d = e["lean_g"] = collections.OrderedDict()
    P = d.get(T)
    if P is None:
        try:
            P = _lm("PK").plan_post(c.out, c.out, c.out, H, D, T, 0, 0, 0, 0, True)
        except Exception as ex:  # noqa: BLE001  e.g. a non-contiguous routed output: index_select
            STATS["errors"].append(f"lean gather plan {H} {T}: {type(ex).__name__}: {str(ex)[:200]}")
            P = False
        d[T] = P
        while len(d) > max(1, BUCKET_MAPS):
            d.popitem(last=False)
    else:
        d.move_to_end(T)
    return P


def _lean_gather(e, c, idx, o, T, H, D, dev):
    """item 1b (results/cpp/CPP.md): o [1, T, H, D] (contiguous) = c.out rows idx -- one _post launch (raw, _launch_fast) instead of
    torch.index_select (expand + gather: ~13 us host); the same bytes"""
    P = _lean_gplan(e, c, T, H, D)
    if P is False:
        torch.index_select(c.out, 1, idx, out=o)
    else:
        _lm("PK").run_post(P, idx, o, None, dev=dev)


def _lean_pool(H, n, dev):
    k = (H, str(dev))
    p = _LPOOL.get(k)
    if p is None or p.shape[0] < n:
        p = _LPOOL[k] = torch.empty(-(-n // 32) * 32, H, 128, 128, dtype=torch.float32, device=dev)   # rows in steps of 32
    return p


def _lean_gc(force=False):
    """free evicted lean sub-entries whose last use the GPU has passed (all of them after a synchronize: force)"""
    while _LGRAVE and (force or _LGRAVE[0][0].query()):
        _, L = _LGRAVE.pop(0)
        if _CPPH:                                  # CPP: its programs that name this sub-entry go with it
            _cpp_forget(L=L)
        gr = L.get("graph")
        if gr is not None:
            gr.reset()
        L.clear()


def _lean_sub_key(sp, B, remap, lb):
    k0 = sp.get("lean_sk")
    if k0 is None:
        k0 = sp["lean_sk"] = (tuple(sp["short"]), tuple(sp["lens_s"]), sp["rows_l"])
    return (B, remap, lb) + k0


def _lean_map(sp, plens, dev):
    """the _pack2 source map of a split call on the entry's padded lens: rows 0 .. Tp - 1 = the long sequences' tokens (absolute token
    index in the call; -1 = pad), rows Tp .. = the short sequences' tokens in order; + the gather index of the long output (c.out row of
    every real long token, as _layout_dev), padded?, Tp.  Cached in the split plan (per lens) under the padded lens."""
    mk = ("lean_map", tuple(plens))
    r = sp["dev"].get(mk)
    if r is not None:
        return r
    import numpy as np
    lens_l = sp["lens_l"]
    tl0 = sp["tok_l"][0]
    ts0, ts1 = sp["tok_s"]
    Tp = int(sum(plens))
    mp = np.full(Tp + (ts1 - ts0), -1, dtype=np.int32)
    idx = np.empty(int(sum(lens_l)), dtype=np.int64)
    so = po = 0
    for n, pn in zip(lens_l, plens):
        n, pn = int(n), int(pn)
        mp[po:po + n] = np.arange(tl0 + so, tl0 + so + n, dtype=np.int32)
        idx[so:so + n] = np.arange(po, po + n, dtype=np.int64)
        so, po = so + n, po + pn
    mp[Tp:] = np.arange(ts0, ts1, dtype=np.int32)
    PK = _lm("PK")
    r = sp["dev"][mk] = (PK.to_dev(mp, dev), PK.to_dev(idx, dev), [int(x) for x in plens] != [int(x) for x in lens_l], Tp)
    return r


def _lean_build(L, e, sp, H, D, B, remap, A0, dt0, Tp, dev):
    """a lean sub-entry's buffers and its _pack2 plan (outside inference mode)"""
    import numpy as np
    PK = _lm("PK")
    bf = torch.bfloat16
    ns = int(sum(sp["lens_s"]))
    L["sh"] = tuple(torch.empty(1, ns, H, D, dtype=bf, device=dev) for _ in range(4)) + (torch.empty(1, ns, H, dtype=bf, device=dev),)
    L["o"] = torch.empty(1, ns, H, D, dtype=bf, device=dev)
    L["st"] = _lean_pool(H, B + 1, dev)[:B + 1]
    L["ad"] = (e["A"], e["dt"]) if not remap else (torch.empty_like(A0), torch.empty_like(dt0))
    L["cu"] = PK.to_dev(np.concatenate([[0], np.cumsum(sp["lens_s"])]).astype(np.int32), dev)
    rows = [r + 1 for r in sp["short"]]          # state row r of the call -> pool row r + 1 (index 0 = 'no state' for vLLM's op)
    Lm = max(sp["lens_s"])
    if Lm == 1:
        idx = np.array(rows, dtype=np.int32)
    else:                                        # as _dev 'idx_s': read at column 0, final write at column len - 1
        idx = np.zeros((len(rows), Lm), dtype=np.int32)
        for i, (r, n) in enumerate(zip(rows, sp["lens_s"])):
            idx[i, 0] = idx[i, n - 1] = r
    L["idx"] = PK.to_dev(idx, dev)
    L["idx0"] = torch.zeros_like(L["idx"])
    L["p2"] = PK.plan2(e["own"], H, D, Tp, short=L["sh"], ad=L["ad"], ols=e["own_st"], ost=L["st"], rows=sp["rows_l"], B=B, remap=remap)
    L["posts"] = collections.OrderedDict()


def _lean_op(L, lb, idx):
    """vLLM's fused_recurrent_kda on the sub-entry's rows (_run_short's call, op 'recurrent')"""
    q_, k_, v_, g_, b_ = L["sh"]
    _lm("KO").fused_recurrent_kda(q=q_, k=k_, v=v_, raw_g=g_, raw_beta=b_, A_log=L["ad"][0], dt_bias=L["ad"][1], lower_bound=lb,
                                  initial_state=L["st"], cu_seqlens=L["cu"], ssm_state_indices=idx, out=L["o"])


def _lean_capture(L, e, rl, lb):
    """the sub-entry's graph (on the current stream, S): vLLM's op on the short rows, then the routed call's long final states -> their
    pool rows.  The routed call itself stays in the entry's own graph only (FlashInfer's prefill workspace takes part in one capture)"""
    _lean_op(L, lb, L["idx0"])                   # warm-up outside the capture (state index 0: zero output rows, no state touched)
    c = e["c"]
    fin = c.st if c.st is not None else c.fin_box[0]
    gr = torch.cuda.CUDAGraph()
    gr.capture_begin()
    try:
        _lean_op(L, lb, L["idx"])
        L["st"][1 + rl[0]:1 + rl[1]].copy_(fin)
    finally:
        gr.capture_end()
    return gr


def _pd_lblk(e, lens, dev):
    """the long call's _pack_conv block table on entry e (the cache _ours_v3's pd_blk keeps: same key, shared)"""
    d = e.setdefault("pdblk", collections.OrderedDict())
    mk = (tuple(lens), PD_CFG[0])
    b = d.get(mk)
    if b is None:
        b = d[mk] = _lm("PK").to_dev(_lm("PK").conv_blocks(lens, e["plens"], PD_CFG[0]), dev)
        while len(d) > max(1, BUCKET_MAPS):
            d.popitem(last=False)
    else:
        d.move_to_end(mk)
    return b


def _lean_split(sp, q, k, v, g, beta, A, dt, st, graw, dec, out, pd=None):
    """LEAN h6 (above): a split call whose v3 entry has its graph -> (o, st); None: the default split runs (no entry / graph yet, a
    failed sub-entry, or a layout outside it: non-contiguous token runs / long rows, an op other than 'recurrent', a non-bf16 beta, a
    non-fp32 state, non-bf16 q / k / v).  On the caller's stream (a capture: on the side stream, ordered both ways).
    pd (P + D, a reused entry only: the state writes as the default reuse path): q / k / v are vLLM's pre-conv rows; the long rows go
    through the entry's _pack_conv launch (the default path's call: pd.pack with the long sequences' ids), the short rows through ONE
    dense _pack_conv launch into the sub-entry's rows (q / k / v conv'd + their conv states, the default's pd.short launch, plus the raw
    gate / beta role), the state rows + the decode op's A / dt through _stcp; then the graphs and the post launch as without P + D."""
    ts, tl_, rl = sp["tok_s"], sp["tok_l"], sp["rows_l"]
    rg, rb, A0, dt0, lb = dec
    bf = torch.bfloat16
    if (not GRAPH or SPLIT_OP != "recurrent" or ts is None or tl_ is None or rl is None or rb.dtype != bf or q.dtype != bf
            or k.dtype != bf or v.dtype != bf or st.dtype != torch.float32 or not st.is_contiguous()):
        return None                                  # (vLLM's op reads those rows as they come; the own short rows are bf16)
    H, T, D = q.shape[2], q.shape[1], q.shape[3]
    key, _ = _lean_key(sp["lens_l"], H)
    e = _V3.get(key)
    if e is None or e.get("c") is None or e.get("graph") is None:
        return None
    B = st.shape[0]
    remap = graw is not None
    sk = _lean_sub_key(sp, B, remap, lb)
    subs = e.get("lean")
    if subs is None:
        subs = e["lean"] = collections.OrderedDict()
    L = subs.get(sk)
    if L is not None and L.get("failed"):
        return None
    c = e["c"]
    mp, idx, padded, Tp = _lean_map(sp, e["plens"], q.device)
    if _LGRAVE:
        _lean_gc()
    if L is None:
        L = subs[sk] = dict(graph=None, failed=False)
        if len(subs) > max(1, LEAN_SUB):
            ev = torch.cuda.Event()
            ev.record()                              # behind every earlier use (all on this stream, or ordered before it)
            while len(subs) > max(1, LEAN_SUB):
                _LGRAVE.append((ev, subs.popitem(last=False)[1]))
                _inc("lean_sub_evicted")
        try:
            with torch.inference_mode(False):
                _lean_build(L, e, sp, H, D, B, remap, A0, dt0, Tp, q.device)
        except Exception as ex:  # noqa: BLE001  nothing written: the default split runs
            L["failed"] = True
            STATS["errors"].append(f"lean build {H} {B}: {type(ex).__name__}: {str(ex)[:200]}")
            return None
        _inc("lean_sub_built")
    else:
        subs.move_to_end(sk)
    _V3.move_to_end(key)
    pk = (tl_, ts, padded, LEAN_ST)
    Ppost = L["posts"].get(pk)
    if Ppost is None:
        try:
            Ppost = _lm("PK").plan_post(c.out, L["o"], L["st"], H, D, tl_[1] - tl_[0], ts[1] - ts[0], B if LEAN_ST != "own" else 0,
                                        tl_[0], ts[0], padded)
        except Exception as ex:  # noqa: BLE001  e.g. a routed call whose output is not contiguous: the default split
            L["failed"] = True
            STATS["errors"].append(f"lean post {H} {B}: {type(ex).__name__}: {str(ex)[:200]}")
            return None
        L["posts"][pk] = Ppost
        while len(L["posts"]) > max(1, BUCKET_MAPS):
            L["posts"].popitem(last=False)
    else:
        L["posts"].move_to_end(pk)
    PK = _lm("PK")
    dev = q.get_device()
    if pd is not None:
        if pd.os is not None or pd.taps is not None:
            return None                              # CHECK-time P + D context: the default split
        Ps = L.get("pst")
        if Ps is None:
            try:
                Ps = L["pst"] = PK.plan_stcp(H, D, B, e["own_st"], rl, ost=L["st"], ad=L["ad"])
            except Exception as ex:  # noqa: BLE001  nothing written: the default split
                L["failed"] = True
                STATS["errors"].append(f"lean stcp {H} {B}: {type(ex).__name__}: {str(ex)[:200]}")
                return None
    if L["graph"] is None:
        cur = torch.cuda.current_stream()
        S = _S[0]
        S.wait_stream(cur)
        try:
            with torch.inference_mode(False), torch.cuda.stream(S):
                L["graph"] = _lean_capture(L, e, rl, lb)
            _inc("lean_captured")
        except Exception as ex:  # noqa: BLE001  nothing written yet (P + D: no conv state either): the default split
            L["failed"] = True
            STATS["errors"].append(f"lean graph {H} {B}: {type(ex).__name__}: {str(ex)[:200]}")
            return None
        finally:
            cur.wait_stream(S)
    if pd is not None:
        dv = q.device
        sl = slice(*tl_)
        G = graw[0] if remap else g
        pd.pack(_pd_lblk(e, sp["lens_l"], dv), q[:, sl], k[:, sl], v[:, sl], G[:, sl], beta[:, sl], graw[1] if remap else None,
                graw[2] if remap else None, e["own"], remap=remap, wstate=True, sid=_pd_dev(sp, "pd_sid_l", dv))
        pd.pack(_pd_dev(sp, f"pd_blk_s{PD_CFG[0]}", dv), q, k, v, G, beta, None, None, L["sh"], remap=False, wstate=True,
                sid=_pd_dev(sp, "pd_sid_s", dv))
        PK.run_stcp(Ps, st, A0, dt0, dev=dev)
        if not remap:
            c.refresh()
    elif remap:
        PK.run2(L["p2"], mp, q, k, v, graw[0], beta, graw[1], graw[2], st, dev=dev)
    else:
        PK.run2(L["p2"], mp, q, k, v, g, beta, A, dt, st, dev=dev)
        c.refresh()
    e["graph"].replay()
    L["graph"].replay()
    try:                                             # vLLM's tensors: written on its stream, in its (inference) mode
        ov = _out_view(out, T, H, D)
        o = ov if ov is not None else torch.empty(1, T, H, D, dtype=torch.bfloat16, device=q.device)
        PK.run_post(Ppost, idx, o, st, dev=dev)
    except Exception as ex:
        ex.kda_state_written = True
        raise
    STATS["graphed"] = STATS.get("graphed", 0) + 1
    STATS["reused"] = STATS.get("reused", 0) + 1
    STATS["path"] = "graph"
    if padded:
        STATS["padded"] = STATS.get("padded", 0) + 1
    _inc("lean_split")
    _inc("split_op_recurrent")
    _inc("split_calls")
    _inc("split_short_seqs", len(sp["short"]))
    if pd is not None:
        pd.done = True
        _inc("lean_split_pd")
    return o, (st if LEAN_ST != "own" else L["st"][1:B + 1])


# --------------------------------------------------------------------------------- CPP: C++ dispatch of the LEAN reuse call (results/cpp/CPP.md)
# KDA_PLUGIN_CPP=1 (default 0; arm suffix '~cpp' / '~cpp0' below; implies LEAN): a call that the LEAN path would run through _lean_split
# (non-P + D) or _lean_v3 on an entry / sub-entry / plans / graphs that already exist runs as ONE torch.ops.kda_cpp.run call
# (e2e/cpp/kda_cpp.cpp): the same launches (Triton CUfunction + parameters, the per-call pointers / strides patched, their specialisation
# classes re-checked), graph launches (the CUDAGraphs' cudaGraphExec_t) and copies, in the same order on the current stream.
# Python per call: the step's lens record (identity of _lens's list), the split decision (sp['calls'], the fit rule), the handle, the op,
# the STATS of a LEAN reuse call.  Per step (a new lens list, a MODE assignment, any other plugin call since the last C++ one): the full
# check that every object the program names is still the one LEAN would use (entry, sub-entry, plans, maps, graphs; knob snapshot; no
# Triton launch hooks, no torch graph replay hooks) + LEAN's LRU touches; per call: the graphs still live (identity).  A miss: the LEAN
# path runs, then registers the program (pack_inputs.cpp_desc: Triton's binder + cache, checked against the fast path's kernel; the
# CUDA generator's offset unchanged across it: no RNG in the graphs).  Anything else (a capture, a vLLM breakable capture, P + D, other
# tensor layouts, a failed check in the op) -> LEAN, counted (STATS cpp_fallback / cpp_fb_<reason>, cpp_miss, cpp_reg_<why>).
CPP = os.environ.get("KDA_PLUGIN_CPP", "0") == "1"
_CPP_ENV = CPP
CPP_SO = os.path.join(_HERE, "cpp", "kda_cpp.so")
CPP_CAP = int(os.environ.get("KDA_PLUGIN_CPP_CAP", "32"))     # registered programs kept (LRU)
# KDA_PLUGIN_CPP_STRICT=1 (boxes; default 0 = fall back to LEAN): the op library failing to load / import / register its ops, or an ABI
# version mismatch, raises (when CPP turns on: env or a '~cpp' arm, else at the first call) instead of running LEAN under a '~cpp' arm.
# Never on fallback counts (cpp_fallback / cpp_miss / no C++ calls): those are per-call decisions, LEAN is the exact same computation.
CPP_STRICT = os.environ.get("KDA_PLUGIN_CPP_STRICT", "0") == "1"
_CPP_ERR = [None]                       # the load failure (CPP_STRICT re-raises it)
_CPPX = [None, None]                    # the raw kda_cpp::run / run_pd ops once loaded; False: the library did not load
_CPPR = collections.OrderedDict()       # id(lens list) -> _CppRec (one per vLLM step)
_CPPH = collections.OrderedDict()       # handle key -> _CppH (registered programs, across steps)
_CPPV = [None]                          # STATS['calls'] after the last C++ call (moved: some other plugin call ran -> full checks)
_CPPE = [0]                             # config epoch: every MODE assignment (arm switch) bumps it
_CPPN = {}                              # handle key -> why it is never registered (refused: LEAN runs these calls without a miss)
_CPPM = collections.Counter()           # handle key -> misses without a registration (> CPP_MISS: refused 'no lean branch')
CPP_MISS = 64
_CPP_NOREF = []                         # call classes' refresh() that are no-ops (route / cp: A / dt read in place)
_CPP_FB = {1: "handle", 2: "out", 3: "device", 4: "capturing", 5: "ptr_class", 6: "stride_class", 7: "stride_group", 19: "out_layout"}
_CPP_FB.update({20 + i: n_ for i, n_ in enumerate(("q", "k", "v", "g", "beta", "A", "dt", "st", "w_q", "w_k", "w_v", "cs_q", "cs_k",
                                                   "cs_v", "cidx", "hinit"))})
_CPP_CHECKS = [1, 1, 1, 2, 3, 4, 5, 6]  # kda_cpp.cpp Check: q / k / v C_QKV, g C_G, beta C_BETA, A C_VECH, dt C_VECHD, st C_ST
_CPP_CHECKS_PD = [8, 8, 8, 9, 9, 9, 10, 11]   # run_pd: conv weights C_W, conv-state views C_CS, cache indices C_I32B, C_BOOLB
_FCM = [None]                           # vllm.forward_context (the fast _lens check) or False
_LENS_FN = _lens


def _set_cpp(on):
    sys.modules[__name__].__dict__["CPP"] = bool(on)
    if on and CPP_STRICT:
        _cpp_load()                                  # raises now if the op cannot load


def _cpp_load():
    """torch.ops.kda_cpp from CPP_SO (KDA_PLUGIN_CPP_SO overrides), once per process -> the raw run op, or False (CPP_STRICT: raises)"""
    if _CPPX[0] is not None:
        if _CPPX[0] is False and CPP_STRICT:
            raise RuntimeError(f"KDA_PLUGIN_CPP_STRICT=1: the kda_cpp op did not load ({_CPP_ERR[0]})")
        return _CPPX[0]
    try:
        so = os.environ.get("KDA_PLUGIN_CPP_SO", CPP_SO)
        try:
            torch.ops.kda_cpp.abi_version          # already registered in this process: keep it
            STATS["cpp_so"] = "preloaded"
        except (AttributeError, RuntimeError):
            torch.ops.load_library(so)
            STATS["cpp_so"] = os.path.realpath(so)
        ops = torch.ops.kda_cpp
        assert ops.abi_version() == 2, "kda_cpp ABI version"
        if not _CPP_NOREF:
            from kda_b200.route import RouteCall
            from kda_b200.cp import CPCall
            _CPP_NOREF.extend([RouteCall.refresh, CPCall.refresh])
        _CPPX[1] = ops.run_pd.default._op
        _CPPX[0] = ops.run.default._op
        if os.environ.get("KDA_PLUGIN_CPP_REPORT") == "1":     # gates: the C++ counters at exit
            import atexit
            atexit.register(lambda: print("CPP_REPORT", {k_: v_ for k_, v_ in STATS.items() if k_.startswith("cpp")},
                                          "op fallbacks", {i: n for i, n in enumerate(torch.ops.kda_cpp.fallbacks()) if n},
                                          flush=True))
    except Exception as ex:  # noqa: BLE001  CPP off for this process: the LEAN path runs (CPP_STRICT: raise)
        _CPP_ERR[0] = f"{type(ex).__name__}: {str(ex)[:300]}"
        STATS["errors"].append(f"cpp load: {_CPP_ERR[0]}")
        _CPPX[0] = False
        if CPP_STRICT:
            raise RuntimeError(f"KDA_PLUGIN_CPP_STRICT=1: the kda_cpp op did not load ({_CPP_ERR[0]})") from ex
    return _CPPX[0]


def _cpp_drop():
    """forget every C++ program and lens record (reset(); the programs name graphs that reset() frees)"""
    if _CPPX[0]:
        for h in _CPPH.values():
            torch.ops.kda_cpp.prog_free(h.ph)
    _CPPH.clear()
    _CPPR.clear()
    _CPPN.clear()
    _CPPM.clear()
    _CPPV[0] = None


def _cpp_free(hk):
    """drop one program (and the lens records' references to it: nothing keeps its call object / buffers alive)"""
    h = _CPPH.pop(hk, None)
    if h is None:
        return
    if _CPPX[0]:
        torch.ops.kda_cpp.prog_free(h.ph)
    for R in _CPPR.values():
        if R.hs.get(hk) is h:
            R.hs[hk] = False


def _cpp_forget(e=None, L=None):
    """LEAN frees entry e (_free_v3: LRU eviction, reset) / sub-entry L (_lean_gc): the programs that name it go first"""
    for hk in [hk for hk, h in _CPPH.items() if (e is not None and h.e is e) or (L is not None and h.L is L)]:
        _cpp_free(hk)


def _cg_kind():
    """_cg_count's counter for a call now, without counting ('' = none)"""
    m = _CG[0]
    if m is None:
        try:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
            from vllm.forward_context import get_forward_context, is_forward_context_available
            m = _CG[0] = (BreakableCUDAGraphCapture, is_forward_context_available, get_forward_context)
        except Exception:  # noqa: BLE001
            m = _CG[0] = False
    if not m:
        return ""
    if m[0].current() is not None:
        return "cg_cap"
    if m[1]() and getattr(m[2]().cudagraph_runtime_mode, "name", "") == "PIECEWISE":
        return "cg_pw"
    return "cg_none"


def _cpp_lens(cu, T):
    """_lens(cu, T) (the same list object) without its per-call imports when the step's lens are cached"""
    f = _lens
    if f is not _LENS_FN or cu is None:
        return f(cu, T)
    m = _FCM[0]
    if m is None:
        try:
            import vllm.forward_context as m
        except Exception:  # noqa: BLE001
            m = False
        _FCM[0] = m
    fc = m._forward_context if m else None
    c = _LENS[0]
    if fc is not None and c is not None and c[0]() is fc and c[1] == (cu.data_ptr(), cu.numel(), int(T)):
        return _LENS[1]
    return f(cu, T)


class _CppRec:
    """one lens list (one vLLM step): its split plan, the fit rule per H, the call's cg counter, the handles by call kind"""
    __slots__ = ("lens", "T", "tl", "sp", "spk", "cfge", "cg", "hs", "alw")


class _CppH:
    """one registered program + the objects it names (checked before use)"""
    __slots__ = ("ph", "kind", "pd", "key", "e", "c", "gr", "sk", "L", "grL", "plans", "maps", "pdt", "fin", "deltas", "shk", "knobs")


def _cpp_knobs():
    PK = _lm("PK")
    return (MODE, GRAPH, SPLIT, SPLIT_L, SPLIT_MIN, SPLIT_OP, SPLIT_RULE, SPLIT_STABLE, tuple(sorted(SPLIT_NMIN.items())), LEAN, LEAN_H6,
            LEAN_ST, LEAN_SUB, BUCKET, BUCKET_MAPS, PAD, REUSE_V3, CHECK, _LEAN_DUMP, PK.FASTB, PK.LEAN, PK.ON_FASTB is None, V3_CAP,
            SMALL_H, PD, PD_CFG, PD_TMAX)


def _cpp_unwrapped():
    """no harness wraps a function the LEAN path calls (tests record pack outputs through PK.run2 etc.: the C++ op would bypass them)"""
    PK = _lm("PK")
    return ((PK.run2, PK.run_post, PK.pack, PK.pack_conv, PK.run_stcp, PK._launch_fast) == PK._ORIG_FNS
            and (_lean_split, _lean_v3, _patched_lean, _split_plan, _split_take, _lean_key, _lean_map, _pd_lblk, _pd_dev,
                 _PD.pack) == _CPP_ORIG_VK)


def _cpp_hooks_off():
    """no Triton launch hook and no torch graph replay hook is active (the C++ op would skip them)"""
    from triton import knobs
    from torch.cuda import graphs as TG
    rt = knobs.runtime
    eh, xh = rt.launch_enter_hook, rt.launch_exit_hook
    return (rt.add_stages_inspection_hook is None and not (eh is not None and getattr(eh, "calls", True))
            and not (xh is not None and getattr(xh, "calls", True)) and not TG._global_replay_start_hooks
            and not TG._global_replay_end_hooks)


def _cpp_rec(lens, T):
    """the lens record of this step (None: no C++ for this lens list now: every sequence short -> the original)"""
    R = _CppRec()
    R.lens, R.T, R.tl, R.cfge, R.hs, R.alw = lens, T, tuple(lens), _CPPE[0], {}, {}
    R.cg = _cg_kind()
    R.sp = R.spk = None
    if len(lens) > 1 and SPLIT and MODE != "ours:nosplit":
        sp = _split_plan(lens, T)
        if sp == "all":
            return None
        R.sp, R.spk = sp, (R.tl, SPLIT_L, SPLIT_MIN, MODE)
    _CPPR[id(lens)] = R
    while len(_CPPR) > 8:
        _CPPR.popitem(last=False)
    return R


def _cpp_valid(R, h):
    """the full check (per step / after any non-C++ plugin call): every object h names is the one the LEAN path would use now; then
    LEAN's LRU touches of such a call"""
    if R.sp is not None and _SPLITC.get(R.spk, False) is not R.sp:
        return False
    if h.knobs != _cpp_knobs() or not _cpp_hooks_off() or not _cpp_unwrapped():
        return False
    e = _V3.get(h.key)
    if e is None or e is not h.e or e.get("c") is not h.c or e.get("graph") is not h.gr:
        return False
    if h.kind == "split":
        subs = e.get("lean")
        if not subs or subs.get(h.sk) is not h.L or h.L.get("graph") is not h.grL or h.L.get("p2") is not h.plans[0]:
            return False
        pk, Pp = h.plans[1]
        if h.L["posts"].get(pk) is not Pp or R.sp is None or R.sp["dev"].get(h.maps[0]) is not h.maps[1]:
            return False
        if h.pd:                                     # P + D: the stcp plan, the block tables and sequence ids
            Ps, lmk, lblk, dvt = h.pdt
            if (h.L.get("pst") is not Ps or (e.get("pdblk") or {}).get(lmk) is not lblk
                    or any(R.sp["dev"].get(n_) is not t_ for n_, t_ in dvt)):
                return False
            e["pdblk"].move_to_end(lmk)
        _V3.move_to_end(h.key)
        subs.move_to_end(h.sk)
        h.L["posts"].move_to_end(pk)
    else:
        P, remap, Pg, T = h.plans
        if (e.get("lean_p") or {}).get(remap) is not P:
            return False
        if Pg is not None and (e.get("lean_g") or {}).get(T) is not Pg:
            return False
        mk, m = h.maps
        if mk is not None and e["maps"].get(mk) is not m:
            return False
        _V3.move_to_end(h.key)
        if mk is not None:
            e["maps"].move_to_end(mk)
        if Pg is not None:
            e["lean_g"].move_to_end(T)
    if R.sp is not None:
        _SPLITC.move_to_end(R.spk)
    return True


def _cpp_patched(q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state, output_final_state, lower_bound, l2, cu_seqlens, out,
                 _pd=None):
    """_patched under CPP: the C++ op when it can take the call, else _patched_lean (+ the program registered after it).  P + D
    (_pd, a _PD context of vLLM's pre-conv rows): split calls only (P + D unsplit calls run LEAN's default path), the op's run_pd"""
    op = _CPPX[0]
    if op is None:
        op = _cpp_load()
    st = initial_state
    miss = None
    pd = _pd
    if pd is not None and (pd.done or pd.written or pd.os is not None or pd.taps is not None or out is not None):
        op = None                                    # (a CHECK-time P + D context, or one that already ran a conv: LEAN)
    if (op and st is not None and g_bias is not None and l2 and (scale is None or abs(scale - 0.08838834764831845) < 1e-6)
            and (lower_bound is None or lower_bound == LB)):
        T = q.shape[1]
        lens = _cpp_lens(cu_seqlens, T)
        R = _CPPR.get(id(lens))
        if R is None or R.lens is not lens or R.cfge != _CPPE[0] or R.T != T:
            R = _cpp_rec(lens, T)
        if R is not None and R.cg != "cg_cap":
            H = q.shape[2]
            sp = R.sp
            take = alw = False
            if sp is not None:
                n = sp["calls"] + 1
                alw = R.alw.get(H)
                if alw is None:
                    alw = R.alw[H] = SPLIT_RULE != "fit" or len(sp["short"]) >= split_nmin(H, sp["N"])
                take = alw or n <= SPLIT_STABLE
            hk = (MODE, R.tl, T, H, lower_bound is None, out is None, take, pd is not None)
            h = R.hs.get(hk)
            if h is None:                            # first call of this kind in this step: the registered program, fully checked
                h = _CPPH.get(hk)
                if h is not None:
                    if _cpp_valid(R, h):
                        _CPPH.move_to_end(hk)
                        _CPPV[0] = STATS["calls"]
                    else:
                        _cpp_free(hk)
                        h = None
                R.hs[hk] = h if h is not None else False
            elif h and STATS["calls"] != _CPPV[0]:   # another plugin call ran since the last C++ one: check again
                if _cpp_valid(R, h):
                    _CPPV[0] = STATS["calls"]
                else:
                    _cpp_free(hk)
                    R.hs[hk] = h = False
            if h and h.gr is h.e.get("graph") and (h.grL is None or h.grL is h.L.get("graph")):
                if _LGRAVE:
                    _lean_gc()
                if pd is None:
                    o = op(h.ph, q, k, v, raw_g, raw_beta, A_log, g_bias, st, out)
                else:
                    w, cs = pd.w, pd.cs
                    o = _CPPX[1](h.ph, q, k, v, raw_g, raw_beta, A_log, g_bias, st, w[0], w[1], w[2], cs[0], cs[1], cs[2], pd.cidx,
                                 pd.hinit)
                if o is not None:
                    S = STATS
                    for k_, d_ in h.deltas:
                        S[k_] = S.get(k_, 0) + d_
                    sh = S["shapes"]
                    sh[h.shk] = sh.get(h.shk, 0) + 1
                    if R.cg:
                        S[R.cg] = S.get(R.cg, 0) + 1
                    S["path"] = "graph"
                    if sp is not None:
                        sp["calls"] = n
                        if not alw:
                            k_ = "split_churn" if take else "split_below_nmin"
                            S[k_] = S.get(k_, 0) + 1
                    if pd is not None:
                        pd.written = pd.done = True
                    _CPPV[0] = S["calls"]
                    return o, ((h.fin if h.fin is not None else st) if output_final_state else None)
                why = torch.ops.kda_cpp.last_status()
                _inc("cpp_fallback")
                _inc("cpp_fb_" + _CPP_FB.get(why, str(why)))
            elif h:                                  # a graph it names was freed (reset / eviction): drop it, LEAN runs
                _inc("cpp_fb_stale")
                _cpp_free(hk)
                _CPPR.pop(id(lens), None)
            elif hk in _CPPN or (pd is not None and not take):
                _inc("cpp_refused")                  # (P + D unsplit: no lean branch to register)
            else:
                miss = (R, hk, take)
                _inc("cpp_miss")
    if miss is None:
        return _patched_lean(q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state, output_final_state, lower_bound, l2,
                             cu_seqlens, out, _pd)
    n0 = (STATS.get("lean_split", 0), STATS.get("lean_v3", 0))
    gen = torch.cuda.default_generators[q.get_device()]
    off0 = gen.get_offset()
    r = _patched_lean(q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state, output_final_state, lower_bound, l2, cu_seqlens, out,
                      _pd)
    took = (STATS.get("lean_split", 0) - n0[0], STATS.get("lean_v3", 0) - n0[1])
    hk = miss[1]
    why = "no lean branch"
    if took in ((1, 0), (0, 1)) and not torch.cuda.is_current_stream_capturing():
        why = "rng" if gen.get_offset() != off0 else None
        if why is None:
            import time
            t0 = time.perf_counter()
            try:
                why = _cpp_register(miss, took[0] == 1, q, k, v, raw_g, raw_beta, A_log, g_bias, st, lower_bound, out, _pd)
            except Exception as ex:  # noqa: BLE001  no program for this kind: LEAN from now on
                STATS["errors"].append(f"cpp register: {type(ex).__name__}: {str(ex)[:300]}")
                why = "error"
            STATS["cpp_reg_us"] = round(STATS.get("cpp_reg_us", 0) + (time.perf_counter() - t0) * 1e6, 1)   # host spent registering
    if why is not None:
        if len(_CPPM) > 4096 or len(_CPPN) > 4096:  # (keys hold lens tuples: bounded under lens churn)
            _CPPM.clear()
            _CPPN.clear()
        _CPPM[hk] += 1
        if why not in ("no lean branch", "split decision") or _CPPM[hk] > CPP_MISS:
            _CPPN[hk] = why
            _inc("cpp_reg_" + why.replace(" ", "_"))
    return r


def _cpp_register(miss, split, q, k, v, raw_g, raw_beta, A_log, g_bias, st, lb, out, pd=None):
    """the program of the LEAN call that just ran (its entry / sub-entry / plans / graphs, the same launch arguments) -> _CPPH + the
    step's record; nothing registered (the reason returned) when a piece is not what the op can replay exactly"""
    R, hk, take = miss
    if split != take:
        return "split decision"
    if not _cpp_unwrapped():
        return "no lean branch"                      # a harness wraps the LEAN functions now: not registered (retried later)
    PK = _lm("PK")
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    B = st.shape[0]
    remap = lb is None
    dv = q.get_device()
    G = _bf(raw_g, (1, T, H, D))
    beta = _bf_rows(raw_beta, (1, T, H))
    A, dt = _f32(A_log, H), _f32(g_bias, H * D)
    ov = _out_view(out, T, H, D) if out is not None else None
    if (G is not raw_g or beta is not raw_beta or A.data_ptr() != A_log.data_ptr() or dt.data_ptr() != g_bias.data_ptr()
            or st.dtype != torch.float32 or not st.is_contiguous() or H % 8 or D != 128 or (out is not None and ov is None)):
        return "layout"                              # the op takes these tensors only where LEAN's conversions are no-ops
    if pd is not None and not split:
        return "no lean branch"
    h = _CppH()
    h.knobs, h.pd, h.pdt = _cpp_knobs(), pd is not None, None
    shk = f"H{H} B{len(R.lens)} T{T}" + (" lens " + ",".join(map(str, R.lens)) if len(R.lens) <= 16 else "")
    oslot = 8 if pd is None else 16
    fixed = None
    if split:
        sp = R.sp
        ts, tl_ = sp["tok_s"], sp["tok_l"]
        key, _ = _lean_key(sp["lens_l"], H)
        e = _V3[key]
        c = e["c"]
        sk = _lean_sub_key(sp, B, remap, lb)
        L = e["lean"][sk]
        mp, idx, padded, Tp = _lean_map(sp, e["plens"], q.device)
        mk = ("lean_map", tuple(e["plens"]))
        pk = (tl_, ts, padded, LEAN_ST)
        P2, Pp = L["p2"], L["posts"][pk]
        o_ = ov if ov is not None else torch.empty(1, T, H, D, dtype=torch.bfloat16, device=q.device)
        graphs = [e["graph"], L["graph"]]
        if pd is None:
            acts = [("L", PK.cpp_run2(P2, mp, q, k, v, G, beta, A, dt, st, dev=dv))]
        else:                                        # _lean_split's P + D packs: long rows (entry's buffers), short rows, stcp
            sl = slice(*tl_)
            lmk = (tuple(sp["lens_l"]), PD_CFG[0])
            lblk = e["pdblk"][lmk]
            dvt = tuple((n_, sp["dev"][n_]) for n_ in ("pd_sid_l", "pd_sid_s", f"pd_blk_s{PD_CFG[0]}"))
            Ps = L["pst"]
            acts = [("L", PK.cpp_pack_conv(lblk, q[:, sl], k[:, sl], v[:, sl], G[:, sl], beta[:, sl], A if remap else None,
                                           dt if remap else None, e["own"], pd.args(dvt[0][1]), remap, cfg=PD_CFG, row0=tl_[0], dev=dv)),
                    ("L", PK.cpp_pack_conv(dvt[2][1], q, k, v, G, beta, None, None, L["sh"], pd.args(dvt[1][1]), False, cfg=PD_CFG,
                                           dev=dv)),
                    ("L", PK.cpp_stcp(Ps, st, A, dt, dev=dv))]
            h.pdt = (Ps, lmk, lblk, dvt)
        acts += [("G", graphs[0]), ("G", graphs[1]), ("L", PK.cpp_post(Pp, idx, o_, st, o_slot=oslot, dev=dv))]
        h.kind, h.key, h.e, h.c, h.gr, h.sk, h.L, h.grL = "split", key, e, c, graphs[0], sk, L, graphs[1]
        h.plans, h.maps = (P2, (pk, Pp)), (mk, sp["dev"][mk])
        h.fin = None if LEAN_ST != "own" else L["st"][1:B + 1]
        out_mode = 0 if ov is not None else 2
        shk += f" split {len(sp['short'])}+{len(sp['long'])}"
        deltas = [("graphed", 1), ("reused", 1), ("lean_split", 1), ("split_op_recurrent", 1), ("split_calls", 1),
                  ("split_short_seqs", len(sp["short"]))] + ([("padded", 1)] if padded else [])
        if pd is not None:
            deltas += [("pd_pack", 2), ("lean_split_pd", 1)]
    else:
        key, bucket = _lean_key(R.lens, H)
        e = _V3[key]
        c = e["c"]
        mk, m = (R.tl, e["maps"][R.tl]) if bucket else (None, None)
        mp, idx, padded = m if bucket else (e["mp"], e["idx"], e["padded"])
        P = e["lean_p"][remap]
        graphs = [e["graph"]]
        acts = [("L", PK.cpp_run2(P, mp, q, k, v, G, beta, A, dt, st, dev=dv)), ("G", graphs[0])]
        Pg = e["lean_g"][T] if padded else None
        if ov is not None:
            out_mode = 0
            acts.append(("L", PK.cpp_post(Pg, idx, ov, None, o_slot=8, dev=dv)) if padded else ("M", (8, c.out.data_ptr(), T * H * D * 2)))
        else:
            out_mode = 1
            fixed = (e["obuf"][:, :T] if bucket else e["obuf"]) if padded else c.out
            if padded:
                acts.append(("L", PK.cpp_post(Pg, idx, fixed, None, o_slot=None, dev=dv)))
        h.kind, h.key, h.e, h.c, h.gr, h.sk, h.L, h.grL = "v3", key, e, c, graphs[0], None, None, None
        h.plans, h.maps = (P, remap, Pg, T), (mk, m)
        h.fin = c.st if c.st is not None else c.fin_box[0]
        deltas = [("graphed", 1), ("reused", 1), ("lean_v3", 1)] + ([("padded", 1)] if padded else [])
    if not remap and type(c).refresh not in _CPP_NOREF:
        return "refresh"                             # ph / cph refresh() lays out A / dt per kernel head: not in a program
    for kd, d in acts:
        if kd == "L" and isinstance(d, str):
            STATS["errors"].append(f"cpp desc: {d}")
            return "desc"
    for gr in graphs:
        if (gr._tracker is not None or not gr._has_graph_exec or gr._replay_start_hooks or gr._replay_end_hooks
                or gr._retained.sync_before_fire):
            return "graph"
    ops = torch.ops.kda_cpp
    if pd is None:
        ph = ops.prog_new(dv, T, H, D, B, out_mode, fixed, _CPP_CHECKS, [-1] * 8)
    else:
        ph = ops.prog_new(dv, T, H, D, B, 2, None, _CPP_CHECKS + _CPP_CHECKS_PD, [-1] * 9 + [8, 8, -1, 11, 11, -1, -1])
    try:
        for kd, d in acts:
            if kd == "L":
                ops.prog_launch(ph, d["fn"], d["grid"], d["block"], d["smem"], d["nctas"], d["pdl"], d["coop"], d["slots"], d["patches"])
            elif kd == "G":
                ops.prog_graph(ph, d.raw_cuda_graph_exec())
            else:
                ops.prog_memcpy(ph, *d)
    except Exception:
        ops.prog_free(ph)
        raise
    h.ph = ph
    deltas = [("calls", 1)] + deltas + [("ours", 1), ("cpp", 1)]
    if remap and PK.ON_FASTB is not None:            # run2's / the long pack_conv's _fastb tells ON_FASTB per remapping launch
        deltas.append(("pack_fb1" if PK._fb_quiet(None, True, LB) else "pack_fb0", 1))
    h.deltas, h.shk = tuple(deltas), shk
    _cpp_free(hk)
    _CPPH[hk] = h
    while len(_CPPH) > max(1, CPP_CAP):
        _cpp_free(next(iter(_CPPH)))
    R.hs[hk] = h
    _CPPM.pop(hk, None)
    _inc("cpp_registered")
    return None




FI_SPLIT = "~sp"     # 0c (12-06): 'fi:<backend>[@lb]~sp' = that FlashInfer arm WITH the plugin's mixed-call split (1-token decodes -> vLLM's
                     # recurrent op, the long sequences -> FlashInfer), i.e. the same integration ours gets (the fair-baseline rule: equal
                     # system optimisations).  Without it the FlashInfer arm takes the whole call, decodes included.  Eager only (no '+g').


def patched(*a, **kw):
    """the FI_SPLIT suffix: strip it for the duration of the call (every MODE reader below sees the plain fi mode) and let the call split"""
    global MODE
    if not MODE.endswith(FI_SPLIT):
        return _patched(*a, **kw)
    full = MODE
    assert full.startswith("fi:") and "+g" not in full, f"{full!r}: '{FI_SPLIT}' is for eager 'fi:' modes"
    MODE = full[:-len(FI_SPLIT)]
    try:
        return _patched(*a, _fi_split=True, **kw)
    finally:
        MODE = full


def _patched(q, k, v, raw_g, raw_beta, A_log, g_bias, scale=None, initial_state=None, output_final_state=False, lower_bound=None,
             use_qk_l2norm_in_kernel=False, cu_seqlens=None, out=None, _pd=None, _fi_split=False, **kwargs):
    """vLLM's chunk_kda_with_fused_gate, replaced (install()).  _pd (P + D, from the patched prefill branch _pd_prefill): q / k / v are
    vLLM's PRE-conv rows and _pd carries its conv arguments; a path that needs conv'd rows runs vLLM's own conv first (_pd.materialize)"""
    if (LEAN and not _fi_split and not kwargs and not CHECK and not _LEAN_DUMP and MODE in V3_MODES
            and (_pd is None or _pd_on())):
        if CPP:
            return _cpp_patched(q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state, output_final_state, lower_bound,
                                use_qk_l2norm_in_kernel, cu_seqlens, out, _pd)
        return _patched_lean(q, k, v, raw_g, raw_beta, A_log, g_bias, scale, initial_state, output_final_state, lower_bound,
                             use_qk_l2norm_in_kernel, cu_seqlens, out, _pd)
    orig = _ORIG[0]
    kw = dict(scale=scale, initial_state=initial_state, output_final_state=output_final_state, lower_bound=lower_bound,
              use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens, out=out, **kwargs)
    STATS["calls"] += 1
    _cg_count()

    def mat():                                     # P + D: vLLM's conv (3 launches, conv states advanced) for a path without PD
        nonlocal q, k, v
        if _pd is not None and not _pd.done:
            q, k, v = _pd.materialize()
    if MODE == "vllm":
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw)
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    ok = (D == 128 and use_qk_l2norm_in_kernel and (scale is None or abs(scale - D ** -0.5) < 1e-6)
          and (H % 8 == 0 or (SMALL_H and MODE in V3_MODES and H in (1, 2, 4)))
          and (lower_bound is None or float(lower_bound) == LB) and not kwargs)
    if not ok:
        STATS["fallback"] += 1
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw)
    lens = _lens(cu_seqlens, T)
    sp = None        # fast path: B = 1 (n = 0 decodes) never touches the split bookkeeping -- the exact 'ours:nosplit' code path
    if len(lens) > 1 and SPLIT and (MODE in ("ref", "ref:pd") or MODE.startswith("ours") or _fi_split) and MODE != "ours:nosplit":
        sp = _split_plan(lens, T)
        if sp and sp != "all" and not _split_take(sp, H):
            sp = None                                # below n_min with repeating lens: the unsplit call (see _split_take)
    if sp == "all":                                  # only short sequences: vLLM's own op on the whole call
        _inc("split_all_short")
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw)
    if H % 8 and len(sp["lens_l"] if sp else lens) > 1:   # SMALL_H: ours has B = 1 arms only at H 1 / 2 / 4 (ph / cph)
        STATS["fallback"] += 1
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw)
    if _pd is not None and not _pd_on():             # a mode without a P + D path (the forward patch only hands _pd to PD modes)
        mat()
    pd = _pd if (_pd is not None and not _pd.done) else None
    key = f"H{H} B{len(lens)} T{T}" + (" lens " + ",".join(map(str, lens)) if len(lens) <= 16 else "")
    if sp:
        key += f" split {len(sp['short'])}+{len(sp['long'])}"
    STATS["shapes"][key] = STATS["shapes"].get(key, 0) + 1
    from gate_remap import remap
    bf = torch.bfloat16
    if MODE == "ref":
        q, k, v = (x.contiguous() for x in (q, k, v))  # ours copies q / k / v into its own buffers (strided source is fine)
    beta = raw_beta.reshape(1, T, H).to(bf)
    if MODE != "ours:inplace":                       # in place: beta stays a strided view of in_proj (gate_beta / pack take strides)
        beta = beta.contiguous()
    g = raw_g.reshape(1, T, H, D).to(bf).contiguous()
    A = A_log.reshape(H).float().contiguous()
    dt = (g_bias.reshape(H * D).float().contiguous() if g_bias is not None else torch.zeros(H * D, device=q.device))
    dec = (g, raw_beta.reshape(1, T, H), A, dt, lower_bound)   # the split's short sequences: the model's own gate (vLLM's semantics)
    graw = None
    pref = None
    if CHECK and pd is not None:                     # vLLM's conv on copies of the call's conv states, before ours advances them
        pref = pd.reference()
        pd.taps = []
    if CHECK and CHECK_SCALE != 1.0:                 # the check runs at real-activation scale (dummy weights: ~1e-6, see e2e13)
        if pd is not None:
            pd.os = CHECK_SCALE                      # P + D: our conv scales its (bf16) outputs, exactly as q * s below
        else:
            q, k, v = (x * CHECK_SCALE for x in (q, k, v))
    exact = _fi_exact(MODE) and lower_bound is None  # FlashInfer Cake: the model's own unbounded gate, no clamp ('@lb': ours' clamp)
    if lower_bound is None and not exact:            # unbounded softplus -> lb * sigmoid(z) = max(g_t, lb)
        if (MODE in V3_MODES or MODE == "ours:inplace") and not CHECK:   # v3 / in place: remapped inside the fused pass
            graw, g = (g, A, dt), None
        elif MODE.startswith("ours") and not CHECK:  # v2: remapped inside, into the call's own buffer
            graw, g = (g, A, dt), None
        else:
            z = torch.empty_like(g)
            remap(g, A, dt, out=z)
            g, A, dt = z, torch.zeros_like(A), torch.zeros_like(dt)
    B = len(lens)
    st = (initial_state.float().contiguous() if initial_state is not None
          else torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32))
    if CHECK and CHECK_SCALE != 1.0:
        st = st * CHECK_SCALE
    dump = os.environ.get("KDA_DUMP")
    if dump and len(lens) not in STATS.setdefault("dumped", set()):
        STATS["dumped"].add(len(lens))
        torch.save(dict(q=q.contiguous().cpu(), k=k.contiguous().cpu(), v=v.contiguous().cpu(), g=g.cpu() if g is not None else None,
                        beta_raw=raw_beta.cpu(), beta=beta.cpu(), A=A.cpu(), dt=dt.cpu(), st=st.cpu(), lens=list(lens), H=H,
                        preconv=pd is not None), f"{dump}_B{len(lens)}.pt")
    st_run = st.clone() if CHECK else st
    try:
        if sp:      # mixed call: our call on the long sequences + vLLM's op on the short ones, in place on st_run (split before any write)
            o, fin = _split_call(sp, q, k, v, g, beta, A, dt, st_run, graw, exact, dec, pd=pd)
        else:
            o, fin = _dispatch(q, k, v, g, beta, A, dt, st_run, lens, graw, exact, pd=pd)
            if pd is not None:
                pd.done = True
    except Exception as ex:                          # noqa: BLE001  record, run the original
        STATS["errors"].append(f"{key}: {type(ex).__name__}: {str(ex)[:300]}")
        STATS["fallback"] += 1
        if getattr(ex, "kda_state_written", False) and st_run is initial_state:   # vLLM's state rows half-written: no silent fallback
            raise
        if pd is not None and pd.written:            # P + D: conv states already advanced by our conv: vLLM's conv cannot run again
            raise
        if pd is not None:
            pd.taps, pd.os = None, None
        mat()
        return orig(q, k, v, raw_g, raw_beta, A_log, g_bias, **kw)
    if CHECK:
        rec = dict(shape=key, path=STATS.get("path"))
        qc, kc, vc = q, k, v
        if pd is not None:                           # P + D: what our call consumed vs vLLM's conv, bitwise; then vLLM's conv'd rows
            rec.update(pd.compare(pref))             # feed the reference op below
            s = CHECK_SCALE
            qc, kc, vc = ((x * s if s != 1.0 else x) for x in pref[:3])
            pd.taps, pd.os = None, None
        h0 = None if initial_state is None else initial_state * CHECK_SCALE
        ref_out = (lambda: torch.empty(1, T, H, D, dtype=bf, device=q.device)) if sp else (lambda: None)   # noqa: E731  (None: into v)
        o0, f0 = orig(qc, kc, vc, g, raw_beta, A, dt, **dict(kw, out=ref_out(), lower_bound=None if exact else LB, output_final_state=True,
                                                            initial_state=h0))
        rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))   # noqa: E731
        if sp:      # the short sequences ran on the model's own gate: their reference is the original on that gate (whole call)
            ti, ri = _dev(sp, "tok_s", q.device), _dev(sp, "rows_s", q.device)
            tl_, rl_ = _dev(sp, "tok_l", q.device), _dev(sp, "rows_l", q.device)
            if lower_bound is None and not exact:
                o1, f1 = orig(qc, kc, vc, dec[0], raw_beta, dec[2], dec[3], **dict(kw, out=ref_out(), lower_bound=None,
                                                                                  output_final_state=True, initial_state=h0))
                o0, f0 = o0.clone(), f0.clone()
                o0[:, ti], f0[ri] = o1[:, ti], f1[ri]
            rec.update(split=len(sp["short"]), o_rel_short=rel(o[:, ti], o0[:, ti]), o_rel_long=rel(o[:, tl_], o0[:, tl_]),
                       state_rel_short=rel(fin[ri], f0[ri]), state_rel_long=rel(fin[rl_], f0[rl_]))
        rec.update(o_rel=rel(o, o0), state_rel=rel(fin, f0) if f0 is not None else None)
        STATS["check"].append(rec)
    if CHECK and CHECK_SCALE != 1.0:
        o, fin = o / CHECK_SCALE, (fin / CHECK_SCALE if fin is not None else None)
    STATS["ours"] += 1
    if out is not None:
        out.copy_(o.reshape(out.shape))
        o = out
    return o, (fin if output_final_state else None)


# ------------------------------------------------------------------------------------------------------ P + D (ksc/plan/e2e/PD_LEVER.md)
# P: vLLM's three prefill conv launches (causal_conv1d_fn on the q / k / v column slices of in_proj, width 4, SiLU) are skipped; the
#    pack that already reads every q / k / v row does the conv + SiLU (e2e/pack_inputs._pack_conv: bitwise vLLM's conv) and vLLM's
#    conv-state update.  The patched prefill branch (_pd_prefill) hands the plugin the PRE-conv rows + the conv arguments (_PD).
# D: our output is never copied into core_attn_out: the gated o-norm (vLLM's own Triton kernel, the same launch and constants) reads
#    our output buffer and writes core_attn_out (in place on core_attn_out before) -- the 67 MB DtoD copy per layer (TP1 8K) is gone,
#    core_attn_out stays vLLM's tensor (the breakable-graph contract of _forward: output in place), our buffers never leave the call.
# Switches: KDA_PLUGIN_PD=1 -> MODE 'ours' runs P + D (default off until the B200 phase confirms; results/pd/PREREG_PD.md); MODE
# 'ours:pd' = 'ours' + P + D in the same process (A / B); 'ref:pd' = 'ref' (fla) on our conv (any GPU: the plumbing gate).
# KDA_PLUGIN_PD_D=0: P without D (D's copy back).  KDA_PLUGIN_PD_CFG: _pack_conv2's tile BM,BN,warps,U (default 16,512,4,2; three
# values select the first _pack_conv).  KDA_PLUGIN_PD_TMAX (default 4096): the length gate.
# 12-06 box pd4 (PREREG_PD.md round 2, rule (a)): chunk2k ours:pd / ours 0.934 (<= 0.97), chunk8k with the gate off launch-identical
# (pd_calls 0, tmax_skip 60; 0.991 = 3-rep noise, not slower), bitwise (ndiff 0) -> P + D is ON by default for calls <= PD_TMAX tokens
PD = os.environ.get("KDA_PLUGIN_PD", "1") == "1"
PD_D = os.environ.get("KDA_PLUGIN_PD_D", "1") == "1"
# _pack_conv2 (role split) tile BM,BN,warps,U; three values = the first _pack_conv (BM,BN,warps: pd1 box 292 us at H32 8K, A / B only).
# Default 32,512,4,2 = pd4's U pick at H32 8K (212.1 us vs 216.8 for 16,512,4,2; bitwise on sm_100a)
PD_CFG = tuple(int(x) for x in os.environ.get("KDA_PLUGIN_PD_CFG", "32,512,4,2").split(","))
# length gate (PREREG_PD.md, next round (a)): P + D only for calls of <= PD_TMAX padded tokens (sum of each sequence rounded up to 64,
# from vLLM's host-side conv metadata: no sync, no launch); longer calls run vLLM's _forward unchanged.  <= 0: no limit.  MODE
# 'ours:pdall' = 'ours:pd' without the gate (A / B of the kernel at every length)
# 12-06 boxes pd4 / pd5 / pd6 (PREREG_PD round 2 (b), the original rule under ours:pdall): chunk8k 0.968, chunk16k 0.984 (<= 0.985),
# mixu8k 0.960 (<= 1.00), chunk2k 0.935; ndiff 0 everywhere -> no length limit by default (0); KDA_PLUGIN_PD_TMAX=4096 restores the gate
PD_TMAX = int(os.environ.get("KDA_PLUGIN_PD_TMAX", "0"))
# KDA_PLUGIN_FASTB=1 (default 0; read by e2e/pack_inputs.py): the gate remap of _pack / _gate_beta / _pack_conv2 in fewer instructions,
# z bitwise the old z (NaN gate inputs aside); ksc/plan/e2e/SPG.md section 3.1, gate tests/fastb_gate.py
PD_MODES = ("ours:pd", "ref:pd", "ours:pdall")
_TPC = [None, None]                     # (the step's nums tensor, its padded tokens): one host computation per step
_PDB = collections.OrderedDict()        # (lens, BM, device) -> the dense layout's block table ('ref:pd')
_PD_ORIG = [None]                       # (class, its original _forward) once _install_pd patched it


def _pd_on():
    """is P + D active for the current MODE"""
    return MODE in PD_MODES or (PD and MODE == "ours")


def _pd_dense_blk(lens, dev):
    import pack_inputs as PK
    key = (tuple(int(n) for n in lens), PD_CFG[0], str(dev))
    b = _PDB.get(key)
    if b is None:
        b = _PDB[key] = PK.to_dev(PK.conv_blocks(lens, lens, PD_CFG[0]), dev)
        while len(_PDB) > 16:
            _PDB.popitem(last=False)
    else:
        _PDB.move_to_end(key)
    return b


def _pd_dev(sp, name, dev):
    """a split plan's P + D device tables (built once per lens, like _dev): block sequence -> vLLM sequence ids of the long / short
    rows, and the short rows' block table (their source rows in the call, dense destination)"""
    t = sp["dev"].get(name)
    if t is not None:
        return t
    import numpy as np
    import pack_inputs as PK
    if name in ("pd_sid_l", "pd_sid_s"):
        a = np.array(sp["long" if name == "pd_sid_l" else "short"], dtype=np.int32)
    else:                                   # pd_blk_s<BM>
        a = PK.conv_blocks(sp["lens_s"], sp["lens_s"], PD_CFG[0], src_starts=[sp["offs"][r] for r in sp["short"]])
    t = sp["dev"][name] = PK.to_dev(a, dev)
    return t


class _PD:
    """one layer call's P + D context: vLLM's pre-conv rows x [n, >= 3P] (in_proj columns), its conv weights / conv-state views and
    metadata.  done: every sequence's conv ran (ours or vLLM's); written: our conv advanced some conv state (vLLM's conv cannot run
    again).  taps / os: the CHECK pass (what the call consumed; the conv-output scale)."""

    def __init__(self, KM, x, P, H, w, cs, hinit, cidx, qsl, meta):
        self.KM, self.x, self.P, self.H, self.n = KM, x, P, H, int(x.shape[0])
        self.w = tuple(w[i * P:(i + 1) * P] for i in range(3))
        self.cs_full = cs
        self.cs = tuple(cs[:, i * P:(i + 1) * P] for i in range(3))
        self.hinit, self.cidx, self.qsl, self.meta = hinit, cidx, qsl, meta
        self.done = self.written = False
        self.os, self.taps, self._dummy = None, None, None

    def args(self, sid=None):
        return dict(w=self.w, cs=self.cs, cidx=self.cidx, hinit=self.hinit, sid=sid, os=self.os)

    def pack(self, blk, q, k, v, g, beta, A, dt, out, remap, wstate=True, rows=True, sid=None):
        import pack_inputs as PK
        PK.pack_conv(blk, q, k, v, g, beta, A, dt, out, self.args(sid), remap=remap, cfg=PD_CFG, wstate=wstate, rows=rows)
        if wstate:
            self.written = True
        _inc("pd_pack" if rows else "pd_state")

    def dense(self, q, k, v, lens, wstate=True, rows=True, sid=None, pos=None, blk=None):
        """our conv of the sequences `lens` (back to back in q / k / v, or by blk's source rows) -> dense conv'd [1, sum(lens), H, D] x 3
        (rows False: only the conv-state write)"""
        H, D, dev = q.shape[2], q.shape[3], q.device
        blk = blk if blk is not None else _pd_dense_blk(lens, dev)
        if rows:
            with torch.inference_mode(False):
                out = tuple(torch.empty(1, int(sum(lens)), H, D, dtype=torch.bfloat16, device=dev) for _ in range(3))
        else:
            if self._dummy is None:
                self._dummy = torch.empty(1, 1, H, D, dtype=torch.bfloat16, device=dev)
            out = (self._dummy,) * 3
        self.pack(blk, q, k, v, None, None, None, None, out, remap=False, wstate=wstate, rows=rows, sid=sid)
        if rows and self.taps is not None:
            self.tap(out, None, pos)
        return out if rows else None

    def short(self, sp, q, k, v):
        """the split's short sequences: our conv into dense rows (their order) + their conv states, from the call's pre-conv rows"""
        dev = q.device
        pos = tuple(sp["tok_s"]) if sp["tok_s"] is not None else _dev(sp, "tok_s", dev)
        return self.dense(q, k, v, sp["lens_s"], sid=_pd_dev(sp, "pd_sid_s", dev), pos=pos, blk=_pd_dev(sp, f"pd_blk_s{PD_CFG[0]}", dev))

    def sub(self, sp, dev):
        pos = tuple(sp["tok_l"]) if sp["tok_l"] is not None else _dev(sp, "tok_l", dev)
        return _PDSub(self, _pd_dev(sp, "pd_sid_l", dev), pos)

    def tap(self, t3, rows, pos=None):
        """CHECK: the conv'd rows a call consumed (a copy taken before the kernel runs), at token positions pos of this call"""
        self.taps.append((tuple((x.index_select(1, rows) if rows is not None else x).clone() for x in t3), pos))

    def _vllm_conv(self, cs3, cidx):
        KM, P, D = self.KM, self.P, 128
        outs = []
        for i in range(3):
            y = KM.causal_conv1d_fn(self.x[:, i * P:(i + 1) * P].transpose(0, 1), self.w[i], None, activation="silu", conv_states=cs3[i],
                                    has_initial_state=self.hinit, cache_indices=cidx, query_start_loc=self.qsl,
                                    metadata=self.meta).transpose(0, 1)
            outs.append(y.unflatten(-1, (self.H, D)).unsqueeze(0))
        return outs

    def materialize(self):
        """vLLM's own conv, exactly its prefill branch's three calls (conv states advanced) -> conv'd q / k / v [1, n, H, D]"""
        assert not self.done and not self.written, "P + D: our conv already advanced the conv states"
        outs = self._vllm_conv(self.cs, self.cidx)
        self.done = True
        _inc("pd_materialized")
        return outs

    def reference(self):
        """CHECK: vLLM's conv on compact copies of the call's conv-state rows (row 0 stays a null block, so vLLM skips the sequences whose
        cache index is <= 0 here too) -> (q, k, v [1, n, H, D], the compact states after it)"""
        B = self.cidx.numel()
        comp = torch.cat([torch.zeros_like(self.cs_full[:1]), self.cs_full.index_select(0, self.cidx.long().clamp_min(0))], 0)
        ci = torch.where(self.cidx > 0, torch.arange(1, B + 1, dtype=torch.int32, device=self.cidx.device),
                         torch.zeros_like(self.cidx))
        P = self.P
        outs = self._vllm_conv(tuple(comp[:, i * P:(i + 1) * P] for i in range(3)), ci)
        return outs[0], outs[1], outs[2], comp

    def compare(self, pref):
        """CHECK: our conv'd rows (taps) vs vLLM's conv (x the CHECK scale: exact), bitwise; our new conv states vs vLLM's"""
        qr, kr, vr, comp = pref
        s = self.os or 1.0
        ref = [x * s if s != 1.0 else x for x in (qr, kr, vr)]
        mine = [torch.zeros_like(r) for r in ref]
        dev = qr.device
        cover = torch.zeros(self.n, dtype=torch.int32, device=dev)
        for sel, pos in self.taps:
            nt = sel[0].shape[1]
            if pos is None:
                idx = torch.arange(nt, device=dev)
            elif isinstance(pos, tuple):
                idx = torch.arange(pos[0], pos[1], device=dev)
            else:
                idx = pos.to(torch.int64)
            for i in range(3):
                mine[i].index_copy_(1, idx, sel[i])
            cover.index_add_(0, idx, torch.ones(nt, dtype=torch.int32, device=dev))
        lens = _lens(self.qsl, self.n)
        ok_seq = [int(c) > 0 for c in self.cidx.tolist()]
        tok = torch.tensor([o for n, okb in zip(lens, ok_seq) for o in [okb] * n], dtype=torch.bool, device=dev)
        nd = sum(int(((a.view(torch.int16) != b.view(torch.int16)).any(-1).any(-1)[0] & tok).sum()) for a, b in zip(mine, ref))
        ours = self.cs_full.index_select(0, self.cidx.long().clamp_min(0))[..., :3]
        theirs = comp[1:][..., :3]
        sok = torch.tensor(ok_seq, dtype=torch.bool, device=dev)
        nds = int(((ours.view(torch.int16) != theirs.view(torch.int16)).flatten(1).any(1) & sok).sum())
        return dict(pd_qkv_ndiff=nd, pd_state_ndiff=nds, pd_cover=bool((cover[tok] == 1).all()), pd_taps=len(self.taps))


class _PDSub:
    """the long sequences of a split call (_split_call): block sequence j -> vLLM's sequence SID[j]; their tokens at pos of the call"""

    def __init__(self, parent, sid, pos):
        self.p, self.sid, self.pos = parent, sid, pos

    @property
    def taps(self):
        return self.p.taps

    @property
    def written(self):
        return self.p.written

    def pack(self, blk, *a, **kw):
        return self.p.pack(blk, *a, sid=self.sid, **kw)

    def dense(self, q, k, v, lens, **kw):
        return self.p.dense(q, k, v, lens, sid=self.sid, pos=self.pos, **kw)

    def tap(self, t3, rows):
        self.p.tap(t3, rows, self.pos)


def _onorm_ok(layer, o, g2, cao, n):
    """D: can vLLM's gated o-norm launch read our output o and write core_attn_out (cao) instead of norming cao in place"""
    if not PD_D:
        return False
    try:
        from vllm.third_party.flash_linear_attention.ops import kda as FK
    except Exception:  # noqa: BLE001
        return False
    nm = getattr(layer, "o_norm", None)
    fm = getattr(nm, "_forward_method", None)
    return (isinstance(nm, FK.FusedRMSNormGated) and getattr(fm, "__func__", None) is FK.FusedRMSNormGated.forward_cuda
            and hasattr(FK, "layer_norm_gated_fwd_kernel") and o.dtype == cao.dtype and o.is_contiguous() and cao.is_contiguous()
            and tuple(o.shape) == tuple(cao.shape) and cao.shape[1] == n and o.shape[-1] <= 512 and g2.shape[0] == n
            and g2.stride(-1) == 1 and o.data_ptr() != cao.data_ptr())


def _onorm_into(nm, o, g2, cao):
    """vLLM's rms_norm_gated (FusedRMSNormGated.forward_cuda, the D <= 512 kernel) with x = our o and y = core_attn_out: the same kernel,
    constants and launch as vLLM's in-place call on core_attn_out after the copy -> bitwise the same core_attn_out"""
    import triton
    from vllm.third_party.flash_linear_attention.ops import kda as FK
    D = o.shape[-1]
    x, y = o.reshape(-1, D), cao.reshape(-1, D)
    Hg = 1 if g2.ndim == 2 else g2.shape[-2]
    g = g2.view(-1, Hg, D)
    T = x.shape[0]
    assert T % Hg == 0 and y.data_ptr() == cao.data_ptr()
    rstd = torch.empty((T,), dtype=torch.float, device=x.device)
    BD = min(65536 // x.element_size(), triton.next_power_of_2(D))
    FK.layer_norm_gated_fwd_kernel[(triton.cdiv(T, 16),)](
        x=x, g=g, y=y, w=nm.weight, b=nm.bias, residual=None, residual_out=None, mean=None, rstd=rstd, eps=nm.eps, T=T, H=Hg,
        g_stride_n=g.stride(0), D=D, BD=BD, BT=16, ACTIVATION=nm.activation, IS_RMS_NORM=True, num_warps=8)


def _pd_padded_tokens(m):
    """the call's padded tokens (each sequence rounded up to 64, as the v3 layout) from vLLM's CPU conv metadata (nums_dict[8]['nums'] =
    ceil(len / 8) per non-spec sequence: ceil(len / 64) = ceil(nums / 8)); None when the metadata has none"""
    nd = getattr(m, "nums_dict", None)
    nums = nd.get(8, {}).get("nums") if isinstance(nd, dict) else None
    if nums is None:
        return None
    if _TPC[0] is not nums:
        _TPC[0], _TPC[1] = nums, 64 * sum(-(-int(x) // 8) for x in nums.tolist())
    return _TPC[1]


def _pd_take(layer, KM, mixed_qkv, g1, beta):
    """the P + D preconditions of one layer call, read-only: (ctx, q, k, v, g1, beta, recurrent_state, m, n) or NotImplemented"""
    if torch.cuda.is_current_stream_capturing():
        return NotImplemented
    amr = KM.get_forward_context().attn_metadata
    if not isinstance(amr, dict):
        return NotImplemented
    m = amr.get(layer.prefix)
    if m is None or getattr(m, "spec_sequence_masks", None) is not None or not m.num_prefills or m.has_initial_state is None:
        return NotImplemented
    if PD_TMAX > 0 and MODE != "ours:pdall":
        tp = _pd_padded_tokens(m)
        if tp is None or tp > PD_TMAX:
            _inc("pd_tmax_skip")
            return NotImplemented
    conv_state, recurrent_state = layer.kv_cache
    W = layer.conv1d.weight
    P, H, D = layer.local_projection_size, layer.local_num_heads, layer.head_dim
    if not (layer.conv_size == 4 and D == 128 and W.dtype == torch.float32 and W.dim() == 3 and conv_state.dtype == torch.bfloat16
            and mixed_qkv.dtype == torch.bfloat16 and m.non_spec_state_indices_tensor is not None
            and m.non_spec_state_indices_tensor.dtype == torch.int32 and m.has_initial_state.dtype == torch.bool):
        return NotImplemented
    n = m.num_actual_tokens
    mixed_qkv = mixed_qkv[:n]
    g1 = g1[:, :n]
    beta = beta[:, :n]
    if not KM.is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    if conv_state.shape[-2] != 3 * P or conv_state.shape[-1] < 3 or mixed_qkv.stride(-1) != 1:
        return NotImplemented
    idx, qsl = m.non_spec_state_indices_tensor, m.non_spec_query_start_loc
    ctx = _PD(KM, mixed_qkv, P, H, W.view(W.size(0), W.size(2)), conv_state, m.has_initial_state, idx, qsl, m)
    q, k, v = (x.unflatten(-1, (H, D)).unsqueeze(0) for x in mixed_qkv.split(P, dim=-1))   # pre-conv [1, n, H, D] views
    return ctx, q, k, v, g1, beta, recurrent_state, m, n


def _pd_prefill(layer, KM, mixed_qkv, g1, g2, beta, core_attn_out):
    """the prefill branch of KimiGatedDeltaNetAttention._forward (vLLM 0.33 kimi_gdn_linear_attn.py ~425-646) with P + D: a non-spec
    step with prefills only (the branch that runs causal_conv1d_fn).  NotImplemented: not such a step / layer, or its preconditions
    raised before anything was written (vLLM's own code runs)."""
    try:
        r = _pd_take(layer, KM, mixed_qkv, g1, beta)
    except Exception as ex:  # noqa: BLE001  e.g. a vLLM whose layer / metadata fields moved: vLLM's own _forward
        STATS["errors"].append(f"pd take: {type(ex).__name__}: {str(ex)[:200]}")
        return NotImplemented
    if r is NotImplemented:
        return r
    ctx, q, k, v, g1, beta, recurrent_state, m, n = r
    idx, qsl = m.non_spec_state_indices_tensor, m.non_spec_query_start_loc
    initial_state = KM.gather_initial_states(recurrent_state, idx, m.has_initial_state)
    _inc("pd_calls")
    o, last = patched(q, k, v, g1, beta, layer.A_log, layer.dt_bias, initial_state=initial_state, output_final_state=True,
                      lower_bound=layer.gate_lower_bound, use_qk_l2norm_in_kernel=True, cu_seqlens=qsl, _pd=ctx)
    if not ctx.done:
        raise RuntimeError("P + D: the call returned without any conv of its rows (conv states not advanced)")
    recurrent_state[idx] = last
    if _onorm_ok(layer, o, g2, core_attn_out, n):
        _onorm_into(layer.o_norm, o, g2, core_attn_out)
        _inc("pd_d")
    else:
        core_attn_out[0, :n] = o[0, :n]
        core_attn_out.copy_(layer.o_norm(core_attn_out, g2))
        _inc("pd_d_copy")
    return None


def _install_pd():
    """replace KimiGatedDeltaNetAttention._forward by a pass-through that runs _pd_prefill while P + D is on (vLLM's own function
    otherwise: identical launches); the same breakable-cudagraph decorator as vLLM's"""
    try:
        import vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn as KM
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    except Exception as ex:  # noqa: BLE001  a vLLM without the layer: P + D unavailable, nothing else changes
        STATS["errors"].append(f"pd install: {type(ex).__name__}: {str(ex)[:200]}")
        return False
    cls = KM.KimiGatedDeltaNetAttention
    cur = cls.__dict__.get("_forward")
    if cur is None:
        return False
    if getattr(cur, "_kda_pd", False):
        return True
    raw = getattr(cur, "__wrapped__", cur)

    def _forward(self, mixed_qkv, g1, g2, beta, core_attn_out):
        if _pd_on():
            r = _pd_prefill(self, KM, mixed_qkv, g1, g2, beta, core_attn_out)
            if r is not NotImplemented:
                return r
        return raw(self, mixed_qkv=mixed_qkv, g1=g1, g2=g2, beta=beta, core_attn_out=core_attn_out)
    f = eager_break_during_capture(_forward)
    f._kda_pd = True
    cls._forward = f
    _PD_ORIG[0] = (cls, cur)
    return True


def install():
    import vllm.models.kimi_k3.nvidia.ops.third_party.kda as KDA
    if _ORIG[0] is None:
        _ORIG[0] = KDA.chunk_kda_with_fused_gate
        KDA.chunk_kda_with_fused_gate = patched
        import inplace as IP                         # conv outputs from a private pool, only while MODE == 'ours:inplace'
        IP.install_conv_pool(lambda: MODE == "ours:inplace")
        _install_pd()                                # P + D: the layer's prefill branch (a pass-through unless P + D is on)
        _pk_hook()                                   # STATS pack_fb0 / pack_fb1 (the arm suffix below)
    return KDA


_CPP_ORIG_VK = (_lean_split, _lean_v3, _patched_lean, _split_plan, _split_take, _lean_key, _lean_map, _pd_lblk, _pd_dev,
                _PD.pack)                             # CPP: the LEAN functions as defined (a harness may wrap them)


# ------------------------------------------------------------------------------------------------- arm suffix: in-process A / B of FASTB
# VK.MODE = '<mode>~fb1' / '<mode>~fb0' runs MODE '<mode>' with e2e/pack_inputs.FASTB on / off from the next call on; '<mode>' alone
# restores KDA_PLUGIN_FASTB.  One process, the harness's arms alternate inside every rep as for any mode (the FASTB stage of the 0c box,
# results/fair0/PREREG_FAIR0.md); harnesses that assign VK.MODE (vllm_model.py, opshare.py, mtp_ablation.py) need no change, and their
# records key on the suffixed arm name.  Inside this module (and for every reader of VK.MODE) MODE is the arm without its FASTB suffix
# (P + D's _pd_on() etc. see 'ours:pdall'); other suffixes ('~sp') stay in MODE for their own handler; VK.ARM is the full arm name.  Our pack runs eagerly outside every graph of ours (the v3 cache graphs only the routed call), so the switch is exact per
# call; Triton compiles one variant per FASTB value at the harness's warm-up.  Validity per arm: STATS pack_fb1 (remapping pack launches
# with FASTB on) == 0 on '~fb0' / plain arms (KDA_PLUGIN_FASTB=0) and pack_fb0 == 0 on '~fb1' arms.
_FASTB_ENV = os.environ.get("KDA_PLUGIN_FASTB", "0") == "1"
ARM_SFX = ("fb0", "fb1")
LEAN_SFX = ("ln0", "ln1")      # '<mode>~ln1' / '~ln0': LEAN on / off from the next call on (both modules); '<mode>' alone: KDA_PLUGIN_LEAN
CPP_SFX = ("cpp", "cpp0")      # '<mode>~cpp': CPP on (+ LEAN on); '~cpp0': CPP off (LEAN as its suffix / env says); '<mode>' alone:
#                                KDA_PLUGIN_CPP (off under '~ln0': CPP needs the LEAN planning)
ARM = MODE


def _pk_hook():
    """pack_inputs with the per-launch FASTB counter installed"""
    import pack_inputs as PK
    if PK.ON_FASTB is None:
        PK.ON_FASTB = lambda fb: _inc("pack_fb1" if fb else "pack_fb0")
    return PK


class _ArmModule(type(sys)):
    @property
    def MODE(self):
        return self.__dict__["MODE"]

    @MODE.setter
    def MODE(self, m):
        tok = str(m).split("~")
        fb = [t for t in tok[1:] if t in ARM_SFX]
        ln = [t for t in tok[1:] if t in LEAN_SFX]
        cp = [t for t in tok[1:] if t in CPP_SFX]
        assert len(fb) <= 1, f"arm {m!r}: at most one of {ARM_SFX}"
        assert len(ln) <= 1, f"arm {m!r}: at most one of {LEAN_SFX}"
        assert len(cp) <= 1, f"arm {m!r}: at most one of {CPP_SFX}"
        assert not (cp == ["cpp"] and ln == ["ln0"]), f"arm {m!r}: '~cpp' needs LEAN ('~ln0' contradicts it)"
        # other suffixes stay in MODE for their own handler (int ff48557: '~sp' = FI_SPLIT, stripped by patched() for the call)
        self.__dict__["MODE"] = "~".join([tok[0]] + [t for t in tok[1:] if t not in ARM_SFX and t not in LEAN_SFX and t not in CPP_SFX])
        self.__dict__["ARM"] = m
        _CPPE[0] += 1                                # CPP: lens records / handles re-checked under the new arm
        if fb or "pack_inputs" in sys.modules:
            _pk_hook().FASTB = _FASTB_ENV if not fb else fb[0] == "fb1"
        cpp = (cp[0] == "cpp") if cp else (_CPP_ENV and ln != ["ln0"])
        _set_cpp(cpp)
        if ln or cp or "pack_inputs" in sys.modules:
            _set_lean(True if cpp else (_LEAN_ENV if not ln else ln[0] == "ln1"))


sys.modules[__name__].__class__ = _ArmModule
