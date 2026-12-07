"""In-place inputs for the vLLM plugin (ksc/plan/e2e/PACK_LEVER.md): q / k / v read where vLLM wrote them, the pack shrinks to the gate.

Why the plugin copies today (e2e/vllm_kda.py _ours_v3, the fused _pack): not the layout.  In vLLM 0.33 Kimi-Linear (and Kimi-K3) the
three prefill short-conv calls already write dense [1, T, H, 128] bf16 q / k / v (causal_conv1d_fn: empty_like of a channel-last view);
only beta is a row-strided column slice of the in_proj output.  The copy exists because the call runs as a CUDA graph (eager launches
cost +20 % TTFT, e2e14 `ours:eager`), and a graph bakes the input pointers in, while vLLM allocates fresh q / k / v for every layer.

This module makes those pointers repeat instead of copying the data:
  install_conv_pool(active)   wraps causal_conv1d_fn in vLLM's KDA layer modules: while active(), the conv outputs are allocated from
                              one private torch.cuda.MemPool.  Only the three equal-size conv outputs of a layer live there, freed
                              before the next layer's conv, so the caching allocator hands out the same three blocks every layer and
                              every step (checked by `python e2e/inplace.py pool`).
  call(...)                   one ZC object per (lens, H): own z / beta / state / out buffers and the routed arm's plan; per call one
                              gate_beta pass (e2e/pack_inputs.py: z = the _pack remap, bit-identical; beta copied from its strided view),
                              one state copy, then the persistent kernel on vLLM's q / k / v -- a CUDA graph replay when the pointers
                              equal the captured ones (captured the second time the same pointers are seen), an eager launch otherwise.
                              Returns None when the call needs the copy path (padding, a non-route world, non-dense inputs): the plugin
                              then runs _ours_v3 as today.
The launch is forward.fwd itself under the arm's knobs (what flashinfer's _launch_persistent_kda does for RouteCall, minus its argument
checks, its per-call cu_seqlens.tolist() sync and its pinning of the capture tensors, which would keep the pool blocks alive and move
the next layer's pointers).  No kernel or forward.py change: same arms, same compiled kernels, same plan.

Dry check on any CUDA GPU (spoofed B200, CuTe kernels no-ops):  CUTE_DSL_ARCH=sm_100a python e2e/inplace.py dry
Allocator check with vLLM's own conv (no spoof):                python e2e/inplace.py pool"""
import collections
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

LB = -5.0
GRAPH = True
CAPTURE_LIMIT = 4            # graphs captured per shape before the shape stays eager (pointer churn: the pool did not hold)
# per-shape objects kept (LRU; the plugin's KDA_PLUGIN_CACHE, else its v3 cap): an evicted object's graph is reset after the stream it
# ran on is synchronised, then kda_b200.release(obj) when the package has it (the peer's HY lifetime fix); <= 0: unbounded
CAP = int(os.environ.get("KDA_PLUGIN_CACHE", os.environ.get("KDA_PLUGIN_V3_CACHE", "8")))
UNALIGNED = "pad"            # a length not a multiple of 64: 'pad' -> None (the plugin's padded copy path); 'k8bet' -> B > 1 in place on
#                              route:k8bet (no padding, no output gather; slower kernel than the padded chunk-64 arms -- measure first)
CONV_MODULES = ("vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn",     # KimiLinearForCausalLM (KimiGatedDeltaNetAttention)
                "vllm.models.kimi_k3.nvidia.kda")                                # Kimi-K3 (KimiK3DeltaAttention)
POOL = [None]
STATS = dict(zc_graph=0, zc_capture=0, zc_eager=0, zc_miss=0, zc_none=0, errors=[])
_ZC = collections.OrderedDict()
_S = [None]


def _free(e):
    """one evicted _ZC value (a ZC object or the False 'copy path' marker); the caller synchronised the stream it ran on"""
    if not e:
        return
    if e.graph is not None:
        e.graph.reset()
        e.graph, e.ptrs = None, None
    try:
        import kda_b200
        rel = getattr(kda_b200, "release", None)
        if rel is not None:
            rel(e)
    except Exception as ex:  # noqa: BLE001  never fatal: the object is dropped either way
        STATS.setdefault("errors", []).append(f"zc release: {type(ex).__name__}: {str(ex)[:200]}")


def _put(key, val, S, stats):
    """_ZC[key] = val as the most recent entry; beyond CAP the oldest are freed after S (their launches / replays ran there) is
    synchronised"""
    _ZC[key] = val
    _ZC.move_to_end(key)
    if CAP <= 0 or len(_ZC) <= CAP:
        return
    if S is not None:
        S.synchronize()
    while len(_ZC) > CAP:
        _, e = _ZC.popitem(last=False)
        _free(e)
        stats["zc_evicted"] = stats.get("zc_evicted", 0) + 1


def pooled(fn, active):
    """fn with its allocations from POOL while active() (and not inside someone's graph capture)"""
    if getattr(fn, "_kda_pooled", False):
        return fn

    def wrapped(*a, **kw):
        if not active() or torch.cuda.is_current_stream_capturing():
            return fn(*a, **kw)
        if POOL[0] is None:
            POOL[0] = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(POOL[0]):
            return fn(*a, **kw)
    wrapped._kda_pooled = True
    wrapped._kda_orig = fn
    return wrapped


def install_conv_pool(active, modules=CONV_MODULES):
    """patch causal_conv1d_fn in the KDA layer modules (their prefill path looks the name up at call time); returns the modules patched"""
    import importlib
    done = []
    for name in modules:
        try:
            m = importlib.import_module(name)
        except Exception:  # noqa: BLE001  a model family this vLLM does not have
            continue
        f = getattr(m, "causal_conv1d_fn", None)
        if f is not None:
            m.causal_conv1d_fn = pooled(f, active)
            done.append(name)
    return done


def dense(x, shape):
    return (x.dtype == torch.bfloat16 and tuple(x.shape) == tuple(shape) and x.is_contiguous() and x.data_ptr() % 16 == 0
            and x.is_cuda)


def spec_of(lens, H):
    """the arm an in-place call runs, or None (the call needs the padded copy path or another world)"""
    import pack_inputs as PK
    from kda_b200 import arms as AR
    lens = [int(n) for n in lens]
    if any(n % 64 for n in lens):
        if UNALIGNED != "k8bet" or len(lens) == 1:
            return None
        s = AR.route_batch(lens, H, True)
    else:
        plens, s0 = PK.padded_route(lens, H, 64)          # the plugin's B = 1 rule (nearest measured cell, its granule)
        if plens != lens:
            return None
        s = s0 or AR.route_batch(lens, H, True)
        if s is None:
            from ops import resolve_spec
            s = resolve_spec(lens, H)
    if s is None or AR.arm(s)["world"] != "route":
        return None
    return s


class ZC:
    """one (lens, H) shape: the routed route-world arm on caller q / k / v (in place) + own z / beta / state / out"""

    def __init__(self, lens, H, spec, dev, A, dt, remap):
        from kda_b200 import api, arms as AR, jit
        jit.install()
        self.AR, self.spec, self.a = AR, spec, AR.arm(spec)
        self.F = api._module(self.a)
        offs = [0]
        for n in lens:
            offs.append(offs[-1] + int(n))
        T, B = offs[-1], len(lens)
        self.plan = self.F.make_plan(offs, H, dev)
        bf = torch.bfloat16
        self.z = torch.empty(1, T, H, 128, dtype=bf, device=dev)
        self.beta = torch.empty(1, T, H, dtype=bf, device=dev)
        self.st = torch.empty(B, H, 128, 128, dtype=torch.float32, device=dev)
        self.out = torch.empty(1, T, H, 128, dtype=bf, device=dev)
        self.A = torch.zeros(H, dtype=torch.float32, device=dev) if remap else A.reshape(H).float().clone()
        self.dt = torch.zeros(H * 128, dtype=torch.float32, device=dev) if remap else dt.reshape(H * 128).float().clone()
        self.graph, self.ptrs, self.last, self.captures, self.failed = None, None, None, 0, False

    def launch(self, q, k, v):
        """forward.fwd as flashinfer's _launch_persistent_kda calls it for RouteCall (h0 in place: initial = final = self.st)"""
        with self.AR.knobs(self.F, self.a), torch.cuda.device(q.device):
            self.F.fwd(q, k, v, self.z, self.beta, 128 ** -0.5, self.out, self.A, self.dt, LB, initial_state=self.st,
                       final_state=self.st, cu_seqlens=self.plan[0], plan=self.plan)


def call(q, k, v, g, graw, beta, A, dt, st, lens, S=None, stats=None):
    """(o, final state) of one KDA prefill call with q / k / v read in place, or None (use the copy path).
    g: the bounded-gate input [1, T, H, 128] (graw None), or graw = (raw gate, A_log, dt_bias) remapped into z here (kernel A = dt = 0).
    beta [1, T, H] with a unit head stride (any token stride); st [B, H, 128, 128] fp32.  o / final state are this object's buffers,
    valid until the next call of the same shape (vLLM consumes both before its next KDA layer)."""
    stats = STATS if stats is None else stats
    T, H = int(q.shape[1]), int(q.shape[2])
    B = len(lens)
    shape = (1, T, H, 128)
    gsrc = graw[0] if graw is not None else g
    if not (dense(q, shape) and dense(k, shape) and dense(v, shape) and H % 8 == 0 and gsrc.stride(3) == 1 and beta.stride(2) == 1
            and tuple(st.shape) == (B, H, 128, 128)):
        stats["zc_none"] = stats.get("zc_none", 0) + 1
        return None
    key = (tuple(int(n) for n in lens), H, graw is not None)
    if S is None:
        if _S[0] is None:
            _S[0] = torch.cuda.Stream()
        S = _S[0]
    e = _ZC.get(key)
    if e is not None:
        _ZC.move_to_end(key)
    if e is False:
        stats["zc_none"] = stats.get("zc_none", 0) + 1
        return None
    if e is None:
        s = spec_of(lens, H)
        if s is None:
            _put(key, False, S, stats)
            stats["zc_none"] = stats.get("zc_none", 0) + 1
            return None
    import pack_inputs as PK
    cur = torch.cuda.current_stream()
    S.wait_stream(cur)
    try:
        with torch.inference_mode(False), torch.cuda.stream(S):
            if e is None:
                e = ZC(lens, H, s, q.device, A, dt, graw is not None)
                _put(key, e, S, stats)
            if graw is not None:
                PK.gate_beta(graw[0], beta, graw[1], graw[2], e.z, e.beta, remap=True)
            else:
                PK.gate_beta(g, beta, None, None, e.z, e.beta, remap=False)
                e.A.copy_(A.reshape(e.A.shape))         # bounded gate: A_log / dt_bias are per layer (the remap path's are 0)
                e.dt.copy_(dt.reshape(e.dt.shape))
            e.st.copy_(st)
            ptrs = (q.data_ptr(), k.data_ptr(), v.data_ptr())
            if e.graph is not None and e.ptrs == ptrs:
                e.graph.replay()
                stats["zc_graph"] = stats.get("zc_graph", 0) + 1
                stats["path"] = "zc-graph"
            elif GRAPH and not e.failed and e.last == ptrs and e.captures < CAPTURE_LIMIT:
                try:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, stream=S):
                        e.launch(q, k, v)
                    e.graph, e.ptrs = gr, ptrs
                    e.captures += 1
                    gr.replay()
                    stats["zc_capture"] = stats.get("zc_capture", 0) + 1
                    stats["path"] = "zc-capture"
                except Exception as ex:  # noqa: BLE001  eager stays right
                    e.failed = True
                    stats.setdefault("errors", []).append(f"zc graph {key[1]} {len(key[0])}: {type(ex).__name__}: {str(ex)[:200]}")
                    e.launch(q, k, v)
                    stats["zc_eager"] = stats.get("zc_eager", 0) + 1
                    stats["path"] = "zc-eager"
            else:
                if e.graph is not None:
                    stats["zc_miss"] = stats.get("zc_miss", 0) + 1    # pointers moved since the capture (the pool did not hold)
                e.launch(q, k, v)
                stats["zc_eager"] = stats.get("zc_eager", 0) + 1
                stats["path"] = "zc-eager"
            e.last = ptrs
            return e.out, e.st
    finally:
        cur.wait_stream(S)


def reset():
    """drop every shape object / graph and the conv pool (between scenarios, as vllm_kda.reset)"""
    torch.cuda.synchronize()
    for e in _ZC.values():
        _free(e)
    _ZC.clear()
    POOL[0] = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------------------------
# checks (GPU, no B200 needed)

def _vllm_like_layer(T, H, lens, conv, junk):
    """one KDA layer's tensors as vLLM 0.33 Kimi-Linear makes them: in_proj [T, 3P + H + 128] (main pool), three conv calls on its
    q / k / v column slices (-> dense [1, T, H, 128]), g1 [1, T, H, 128] (GEMM output), beta = column slice, gathered h0 -- plus
    unrelated allocations around it (MoE / MLA layers) from the main pool"""
    P = H * 128
    proj = torch.randn(T, 3 * P + H + 128, device="cuda").bfloat16()
    junk.append(torch.empty(int(torch.randint(1, 64, (1,))) << 20, dtype=torch.uint8, device="cuda"))
    mixed, beta, _ = proj.split([3 * P, H, 128], dim=-1)
    qkv = [conv(x.transpose(0, 1)).transpose(0, 1).reshape(1, T, H, 128) for x in mixed.split(P, dim=-1)]
    g1 = torch.randn(1, T, H, 128, device="cuda").bfloat16()
    st = torch.zeros(len(lens), H, 128, 128, device="cuda")
    return qkv, g1, beta.unsqueeze(0), st


def _check_pool(real_conv):
    """same three pointers every layer / step with the pool, across shapes coming and going; prints the no-pool baseline too"""
    torch.manual_seed(0)
    if real_conv:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

        def conv0(x):
            dim, T = x.shape
            w = torch.randn(dim, 4, device="cuda")
            cs = torch.zeros(1, dim, 3, device="cuda").bfloat16()
            qsl = torch.tensor([0, T], dtype=torch.int32, device="cuda")
            return causal_conv1d_fn(x, w, None, conv_states=cs, query_start_loc=qsl,
                                    cache_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
                                    has_initial_state=torch.zeros(1, dtype=torch.bool, device="cuda"), activation="silu")
    else:
        def conv0(x):
            out = torch.empty_like(x)          # causal_conv1d_fn's only large allocation
            out.copy_(x)
            return out
    res = {}
    for use_pool in (False, True):
        POOL[0] = None
        conv = pooled(conv0, lambda: use_pool)
        seen, junk = {}, []
        for step, T in enumerate((8192, 8192, 2048, 8192, 16384, 8192, 8192)):
            for layer in range(20):
                qkv, g1, beta, st = _vllm_like_layer(T, 32, [T], conv, junk)
                seen.setdefault(T, set()).add(tuple(x.data_ptr() for x in qkv))
                del qkv, g1, beta, st
                if len(junk) > 5:
                    junk.pop(int(torch.randint(0, len(junk), (1,))))
        res[use_pool] = {T: len(s) for T, s in seen.items()}
        print(f"POOL {'on ' if use_pool else 'off'} ({'vLLM causal_conv1d_fn' if real_conv else 'empty_like'}): distinct (q, k, v) "
              f"pointer tuples per T over the layers / steps: {res[use_pool]}")
    POOL[0] = None
    return all(n == 1 for n in res[True].values())


def _check_dry():
    """the plugin flow on a spoofed B200 (CuTe kernels are no-ops): which shapes go in place, that the kernel gets vLLM's q / k / v
    pointers (no copy), graph capture on the second sighting, replays after, a moved pointer -> miss + eager + recapture, and the
    padded / other-world shapes -> None (copy path)"""
    from kda_b200 import api, arms as AR, jit
    import pack_inputs as PK
    real = (torch.cuda.get_device_properties, torch.cuda.get_device_capability)
    jit.spoof_b200()
    jit.install_hook("check")
    spoofed = (torch.cuda.get_device_properties, torch.cuda.get_device_capability)

    def real_gpu(fn):                           # Triton passes (gate_beta, pack) build for and run on this GPU, not the spoofed B200
        def w(*a, **kw):
            torch.cuda.get_device_properties, torch.cuda.get_device_capability = real
            try:
                return fn(*a, **kw)
            finally:
                torch.cuda.get_device_properties, torch.cuda.get_device_capability = spoofed
        return w
    PK.gate_beta, PK.pack = real_gpu(PK.gate_beta), real_gpu(PK.pack)
    torch.manual_seed(0)
    seen_q = []
    ok = True

    def spy(F):
        if getattr(F, "_ip_spy", False):
            return
        f0 = F.fwd

        def fwd(q, *a, **kw):
            seen_q.append(q.data_ptr())
            return f0(q, *a, **kw)
        F.fwd, F._ip_spy = fwd, True
    conv = pooled(lambda x: torch.empty_like(x).copy_(x), lambda: True)
    for lens, H, want in (([8192], 32, "route"), ([2048], 32, "route"), ([16384], 32, "route"), ([2048], 16, "route"),
                          ([8192], 16, None), ([8192], 8, None), ([8100], 32, None), ([3000, 2048, 1200, 900, 600, 300, 100, 44], 32, None),
                          ([1024] * 8, 32, "route")):
        s = spec_of(lens, H)
        if (s is not None) != (want is not None):
            ok = False
        T = sum(lens)
        before = dict(STATS)
        paths, junk, hit_q = [], [], []
        if s is not None:
            spy(api._module(AR.arm(s)))
        for step in range(3):
            for layer in range(6):
                qkv, g1, beta, st = _vllm_like_layer(T, H, lens, conv, junk)
                A = torch.log(torch.empty(H, device="cuda").uniform_(1, 16))
                dt = torch.empty(H * 128, device="cuda").uniform_(-4, 1)
                n0 = len(seen_q)
                r = call(*qkv, None, (g1, A, dt), beta, A, dt, st, lens)
                torch.cuda.synchronize()
                paths.append(STATS.get("path") if r is not None else None)
                if len(seen_q) > n0:
                    hit_q.append(seen_q[-1] == qkv[0].data_ptr())
                del qkv, g1, beta, st
        d = {k_: STATS[k_] - before[k_] for k_ in ("zc_graph", "zc_capture", "zc_eager", "zc_miss", "zc_none")}
        print(f"DRY H{H} lens {lens if len(lens) <= 2 else str(lens[:3])[:-1] + ', ...]'} -> {s}: {d}; first paths {paths[:4]}; "
              f"kernel saw vLLM's q pointer {sum(hit_q)}/{len(hit_q)}")
        if s is not None:
            ok &= d["zc_miss"] == 0 and d["zc_capture"] == 1 and d["zc_graph"] == 3 * 6 - 2 and all(hit_q) and len(hit_q) >= 2
    # a moved pointer: the next call misses (eager), the one after recaptures
    lens, H = [2048], 32
    q, k, v = (torch.randn(1, 2048, H, 128, device="cuda").bfloat16() for _ in range(3))
    g1 = torch.randn(1, 2048, H, 128, device="cuda").bfloat16()
    beta = torch.randn(1, 2048, H, device="cuda").bfloat16()
    st = torch.zeros(1, H, 128, 128, device="cuda")
    A, dt = torch.zeros(H, device="cuda"), torch.zeros(H * 128, device="cuda")
    p = []
    for _ in range(3):
        call(q, k, v, None, (g1, A, dt), beta, A, dt, st, lens)
        p.append(STATS["path"])
    print(f"DRY moved pointers (outside the pool), 3 calls: {p}")
    ok &= p == ["zc-eager", "zc-capture", "zc-graph"]
    # the copy path's inputs still work in place when they are dense (bounded gate: g copied, no remap)
    r = call(q, k, v, g1, None, beta, A, dt, st, lens)
    ok &= r is not None
    # the gate_beta z in the call object equals _pack's (the copy path) bit for bit
    import pack_inputs as PK
    e = _ZC[(tuple(lens), H, True)]
    _, mp0, _, _ = PK.layout(lens, 0, q.device)
    full = [torch.empty_like(x) for x in (q, k, v, g1)] + [torch.empty_like(beta)]
    PK.pack(mp0, q, k, v, g1, beta, A, dt, full, True)
    call(q, k, v, None, (g1, A, dt), beta, A, dt, st, lens)
    torch.cuda.synchronize()
    same = torch.equal(e.z.view(torch.int16), full[3].view(torch.int16)) and torch.equal(e.beta, full[4])
    print(f"DRY z / beta of the in-place call == _pack's: {same}; errors {STATS['errors']}")
    ok &= same and not STATS["errors"]
    reset()
    return ok


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "dry"
    if what == "pool":
        ok = _check_pool(False)
        try:
            ok &= _check_pool(True)
        except Exception as ex:  # noqa: BLE001  the mimic above is the gate; the real conv is the confirmation
            print(f"POOL vLLM causal_conv1d_fn run failed: {type(ex).__name__}: {str(ex)[:300]}")
    else:
        ok = _check_dry()
    print(("INPLACE_OK " if ok else "INPLACE_FAIL ") + what)
    sys.exit(0 if ok else 1)
