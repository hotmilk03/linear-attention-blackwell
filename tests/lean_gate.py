"""LEAN gate (a): KDA_PLUGIN_LEAN=1 vs 0 bitwise, through vllm_kda.patched, on a spoofed B200 (CUTE_DSL_ARCH=sm_100a; CuTe kernels no-ops,
Triton ops real).  Two stacks:
  spoof  the real routed call objects (their kernels are no-ops): what is real is compared -- the pack buffers, vLLM's decode op outputs /
         state rows, the gather of the routed call's output (c.out filled with random data once per entry) and of its state, A / dt
         refresh, the long rows' h0 reaching the call's state input;
  fake   kda_b200.make_call replaced by a torch call object (deterministic elementwise functions of every input incl. A / dt and h0,
         graph-capturable): the long call's output and final state are real functions of what the plugin fed it.
--real (B200): the real routed kernels (o / final states bitwise incl. the routed call's): GLM style H16 on the GLM rows' shapes, or with
--pd Kimi H32 P + D on [1]*32+[8192], [1]*32+[700,1500,2300,3700], [8192]; off a B200 it prints 'LEANGATE SKIP' and exits 0.  --cover: the
same shape set on the spoofed stack with --cache installed (CUTE_DSL_ARCH=sm_100a): 'CACHE MISSES' = kernels the box would compile.
Per (stack, gate style GLM / Kimi, H 16 / 32, shape, order lean0-first / lean1-first): VK.reset(), then steps over several layers
(different q / k / v / gate / beta / A_log / dt_bias), each step one call per arm on the same inputs: o, the returned final state, the
state tensor passed in (in place), the entry's pack buffers / own_st / A / dt -- all bitwise.  Prints PASS / FAIL lines + 'LEANGATE ok/n'.
  CUTE_DSL_ARCH=sm_100a python lean_gate.py --tree <worktree> [--stack spoof,fake]"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--tree", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), help="the plugin tree (default: the "
                "tree this file sits in, as tests/lean_gate.py)")
ap.add_argument("--stack", default="spoof,fake")
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--sfx", default="", help="extra arm suffix on both arms, e.g. ~fb1 (FASTB on)")
ap.add_argument("--st", default="copy", help="VK.LEAN_ST of the lean arm: copy (st in place) / own (pool rows returned, st untouched)")
ap.add_argument("--real", action="store_true", help="B200: the real routed kernels (no spoof, no fake), H16 GLM-row shapes only")
ap.add_argument("--pd", action="store_true", help="P + D: MODE ours:pdall with a _PD context (pre-conv rows), Kimi gate; + conv cache")
ap.add_argument("--cache", default="", help="--real / --cover: kda_b200 kernel cache tgz(s) to install first (comma-separated)")
ap.add_argument("--cover", action="store_true", help="the --real shape set on the spoofed stack + --cache: report the cache's misses")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.tree, "tests"))
sys.path.insert(0, os.path.join(a.tree, "e2e"))
sys.path.insert(0, a.tree)
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402

if a.real and torch.cuda.get_device_capability()[0] != 10:
    print(f"LEANGATE SKIP: --real needs a B200 (this GPU: {torch.cuda.get_device_name()}, sm_{''.join(map(str, torch.cuda.get_device_capability()))})",
          flush=True)
    sys.exit(0)
import vllm_kda as VK  # noqa: E402
import pack_inputs as PK  # noqa: E402
import pd_conv as PC  # noqa: E402
import kda_b200  # noqa: E402

VK.install()
from vllm.models.kimi_k3.nvidia.ops.third_party import kda as _KO  # noqa: E402,F401
from kda_b200 import jit as _jit  # noqa: E402
if a.real or a.cover:
    _jit.install()
    for _c in a.cache.split(","):
        if _c:
            print("cache", {k: v for k, v in _jit.cache_install(_c).items() if k != "versions"}, flush=True)
    a.stack = "spoof"                  # = the package's own call objects (--real: with their real kernels)
if a.real:
    _jit.install_hook("run")           # hit / miss logged (a miss compiles: minutes on a box)
else:
    PC.spoof_setup()                   # hook 'check': hit / miss logged, kernels no-ops
dev, bf, D = "cuda", torch.bfloat16, 128
OK = [0, 0]


def check(name, ok, detail=""):
    OK[0] += bool(ok)
    OK[1] += 1
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail != "" and not ok else ""), flush=True)


def beq(x, y):
    if x is None or y is None:
        return x is None and y is None
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype in (torch.bfloat16, torch.float16):
        return torch.equal(x.view(torch.int16), y.view(torch.int16))
    if x.dtype == torch.float32:
        return torch.equal(x.view(torch.int32), y.view(torch.int32))
    return torch.equal(x, y)


class FakeCall:
    """a reusable 'route' call object computing deterministic elementwise functions of all its inputs (graph-capturable)"""

    def __init__(self, q, k, v, g, beta, A_log, dt_bias, initial_state=None, spec=None, cu_seqlens=None, h0=True):
        self.inp = (q, k, v, g, beta, A_log, dt_bias)
        self.st0, self.spec, self.lens, self.h0 = initial_state, spec, list(cu_seqlens), True
        self.out = torch.empty_like(v)
        self.st = initial_state.clone()
        self.fin_box = [None]

    def refresh(self):
        pass

    def __call__(self):
        q, k, v, g, beta, A, dt = self.inp
        H = v.shape[2]
        w = torch.sigmoid(beta.float())[..., None]
        z = g.float() * torch.exp(A).view(1, 1, H, 1) + dt.view(1, 1, H, D)
        self.out.copy_((q.float() * 0.5 + k.float() * 0.25 + v.float() * w + torch.tanh(z) * 0.125).to(bf))
        self.st.copy_(self.st0 * torch.sigmoid(A).view(1, H, 1, 1) + dt.view(1, H, 1, D) * 0.01)


def inputs(lens, H, seed, nl=3, strided=False):
    g_ = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g_)   # noqa: E731
    T, B = sum(lens), len(lens)
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(B)], dtype=torch.int32, device=dev)
    layers = []
    for _ in range(nl):
        if strided:                       # q / k / v views of one projection, beta a column slice (vLLM's layout)
            big = (rn(1, T, 3 * H * D + H) * 0.5).to(bf)
            q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
            beta = big[..., 3 * H * D:]
        else:
            q, k, v = ((rn(1, T, H, D) * 0.5).to(bf) for _ in range(3))
            beta = rn(1, T, H).to(bf)
        g = (rn(1, T, H, D) * 2).to(bf)
        A = torch.log(torch.empty(H, device=dev).uniform_(1, 16, generator=g_))
        dt = torch.empty(H * D, device=dev).uniform_(-4, 1, generator=g_)
        layers.append((q, k, v, g, beta, A, dt))
    h0 = 0.1 * rn(B, H, D, D)
    return layers, h0, cu


def inputs_pd(lens, H, seed, nl=3):
    """P + D: per layer a pd_conv.make layer (pre-conv in_proj rows, conv weights, conv-state cache, cache indices, raw gate, A / dt)"""
    layers = [PC.make(lens, H, seed + 31 * i, init="alt") for i in range(nl)]
    g_ = torch.Generator(device=dev).manual_seed(seed)
    return layers, 0.1 * torch.randn(len(lens), H, D, D, device=dev, generator=g_), layers[0].qsl


def call_pd(X, h0):
    """what _pd_prefill hands the plugin, on a copy of the layer's conv-state cache (returned: advanced by the call)"""
    import vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn as KM
    cache = X.cache.clone()
    ctx = VK._PD(KM, X.proj[:, :3 * X.P], X.P, X.H, X.W2, PC.csv_of(X, cache), X.hinit, X.cidx, X.qsl, None)
    q, k, v = PC.pre(X)
    st = h0.clone()
    o, fin = VK.patched(q, k, v, X.graw, X.beta, X.A, X.dt, initial_state=st, output_final_state=True, use_qk_l2norm_in_kernel=True,
                        cu_seqlens=X.qsl, _pd=ctx)
    torch.cuda.synchronize()
    assert ctx.done
    return o.clone(), fin.clone(), st, cache


def call(lay, h0, cu, glm):
    if a.pd:
        return call_pd(lay, h0)
    q, k, v, g, beta, A, dt = lay
    st = h0.clone()
    if glm:
        out = torch.full((1, q.shape[1], q.shape[2], D), 7.0, dtype=bf, device=dev)
        o, fin = VK.patched(q, k, v, g, beta, A, dt, initial_state=st, output_final_state=True, lower_bound=-5.0,
                            use_qk_l2norm_in_kernel=True, cu_seqlens=cu, out=out)
        assert o is out
    else:
        o, fin = VK.patched(q, k, v, g, beta, A, dt, initial_state=st, output_final_state=True, use_qk_l2norm_in_kernel=True,
                            cu_seqlens=cu)
    torch.cuda.synchronize()
    return o.clone(), fin.clone(), st, None


FILLED = set()


def fill_outs():
    """spoof stack: give every routed call object's output buffer random contents once (its kernel never writes it)"""
    with torch.inference_mode(False):
        for e in VK._V3.values():
            c = e.get("c")
            if c is not None and id(c) not in FILLED:
                FILLED.add(id(c))
                c.out.normal_()
    torch.cuda.synchronize()


def entry_snap():
    """the pack buffers, own_st, A, dt of every v3 entry (after a call)"""
    r = {}
    for key, e in VK._V3.items():
        if e.get("own") is not None:
            r[key] = [x.clone() for x in e["own"]] + [e["own_st"].clone(), e["A"].clone(), e["dt"].clone()]
    return r


SHAPES = [("[1]*32+[8192]", [1] * 32 + [8192], True), ("[1]*32+[700,1500,2300,3700]", [1] * 32 + [700, 1500, 2300, 3700], True),
          ("[1]*16+[2040]", [1] * 16 + [2040], True), ("[1]*128+[15360]", [1] * 128 + [15360], True), ("B1 [8192]", [8192], True),
          ("unsplit [1]*32+[2048]", [1] * 32 + [2048], False), ("unsplit [1]*16+[2040]", [1] * 16 + [2040], False),
          ("B1 [8100] (padded)", [8100], True)]
if a.quick:
    SHAPES = SHAPES[:1] + SHAPES[4:6]
RS = a.real or a.cover
if RS and a.pd:                        # the 0c Kimi TP1 rows' KDA calls (H32, P + D): chunk8k_d32, mixu8k_d32, an 8K prefill
    SHAPES = [SHAPES[0], SHAPES[1], SHAPES[4]]
elif RS:                               # the 0c GLM rows' KDA calls (H16, bounded gate): their kernels are in the box's cache
    SHAPES = [SHAPES[0], SHAPES[1], SHAPES[5]]
elif a.pd:                             # P + D (Kimi, the default O arm ours:pdall): split + unsplit shapes
    SHAPES = [SHAPES[0], SHAPES[1], SHAPES[2], SHAPES[4], SHAPES[5]]
BASEM = "ours:pdall" if a.pd else "ours"
mk0 = kda_b200.make_call
VK.MODE = "ours"
VK.LEAN_ST = a.st
lean_split_last = [False]
VK.SPLIT_RULE = "min"              # the split decision must not depend on how many calls the plan has seen (two arms share it)
for stack in a.stack.split(","):
    kda_b200.make_call = mk0 if stack == "spoof" else FakeCall
    for glm in ((False,) if a.pd else (True,) if RS else (True, False)):
        for H in (((32,) if a.pd else (16,)) if RS else (16, 32)):
            for name, lens, split in SHAPES:
                for first in (0, 1):
                    tag = f"{stack} {'GLM' if glm else 'Kimi'}{' P+D' if a.pd else ''} H{H} {name} lean{first}-first"
                    VK.reset()
                    FILLED.clear()
                    VK.SPLIT = split
                    if a.pd:
                        layers, h0, cu = inputs_pd(lens, H, seed=H + len(lens) + 7 * first)
                    else:
                        layers, h0, cu = inputs(lens, H, seed=H + len(lens) + 7 * first, strided=not glm)
                    fl0 = PK.FL_STATS["fast"] + VK.STATS.get("cpp", 0)    # (KDA_PLUGIN_CPP=1: the lean arm's reuse calls run the C++ op)
                    VK._lens = (lambda c_, T_, _l=list(lens): _l)
                    bad, why, lean_paths = 0, [], 0
                    s0 = dict(VK.STATS)
                    with torch.inference_mode():
                        for step in range(a.steps):
                            lay = layers[step % len(layers)]
                            res = {}
                            for arm in ((first, 1 - first)):
                                VK.MODE = BASEM + ("~ln1" if arm else "~ln0") + a.sfx
                                n0 = VK.STATS.get("lean_split", 0) + VK.STATS.get("lean_v3", 0)
                                ns0 = VK.STATS.get("lean_split", 0)
                                o, fin, st_in, cc = call(lay, h0, cu, glm)
                                if stack == "spoof" and not a.real and len(FILLED) < len(VK._V3):     # (no-op kernels only)
                                    fill_outs()                       # first call built the entry: fill, then rerun this arm
                                    o, fin, st_in, cc = call(lay, h0, cu, glm)
                                lean_paths += (VK.STATS.get("lean_split", 0) + VK.STATS.get("lean_v3", 0)) - n0
                                if arm == 1:
                                    lean_split_last[0] = VK.STATS.get("lean_split", 0) > ns0
                                res[arm] = (o, fin, st_in, entry_snap(), cc)
                            (o0, f0, s0_, e0, c0), (o1, f1, s1_, e1, c1) = res[0], res[1]
                            if not beq(c0, c1):                   # P + D: the conv-state cache after the call, bitwise
                                bad += 1
                                why.append(f"step {step}: conv cache differs")
                            # LEAN_ST own: the lean arm leaves the state tensor alone (it returns its pool rows); else in place as lean0
                            st_ok = beq(s0_, s1_) if a.st == "copy" else (beq(s1_, h0) or (not lean_split_last[0]))
                            if not (beq(o0, o1) and beq(f0, f1) and st_ok):
                                bad += 1
                                why.append(f"step {step}: o {beq(o0, o1)} fin {beq(f0, f1)} st_in {st_ok}")
                            for kk in e0:
                                if kk in e1 and not all(beq(x, y) for x, y in zip(e0[kk], e1[kk])):
                                    bad += 1
                                    why.append(f"step {step}: entry buffers differ {[beq(x, y) for x, y in zip(e0[kk], e1[kk])]}")
                    # the long rows' h0 reached the call's state input; A / dt = the last layer's (GLM: refreshed by the pack)
                    lay = layers[(a.steps - 1) % len(layers)]
                    sts = []
                    for e in VK._V3.values():
                        if e.get("own_st") is None:
                            continue
                        nl = e["own_st"].shape[0]
                        sts.append(beq(e["own_st"], h0[len(lens) - nl:]))
                        if glm and not a.pd:
                            sts.append(beq(e["A"], lay[5]) and beq(e["dt"], lay[6]))
                    errs = list(VK.STATS["errors"])
                    check(f"{tag}: o / final state / state in place / entry buffers bitwise over {a.steps} steps", bad == 0, why[:3])
                    need = a.steps - 2 if (not a.pd or (split and len(lens) > 1)) else 0     # P + D unsplit: the default path (h2)
                    fl1 = PK.FL_STATS["fast"] + VK.STATS.get("cpp", 0)
                    check(f"{tag}: lean path taken ({lean_paths} calls; fast launches / C++ calls {fl1 - fl0}), entry own_st = h0 of "
                          f"the long rows, A / dt = the layer's", lean_paths >= need and all(sts) and fl1 > fl0,
                          (lean_paths, sts))
                    check(f"{tag}: no plugin error / fallback", not errs and VK.STATS["fallback"] == s0.get("fallback", 0),
                          (errs[-2:], VK.STATS["fallback"]))
                    VK.STATS["errors"].clear()
kda_b200.make_call = mk0
print("FL_STATS", PK.FL_STATS, "lean counters", {k: v for k, v in VK.STATS.items() if k.startswith(("lean", "cpp"))})
if a.real or a.cover:
    miss = sorted({f"{e['module']}/{e['kernel']} {e.get('arm')}" for e in _jit.CACHE_EV if not e["hit"]})
    print(f"CACHE MISSES {len(miss)} of {len({e['kernel'] for e in _jit.CACHE_EV})} kernels seen: {miss[:8]}", flush=True)
print(f"LEANGATE {OK[0]}/{OK[1]}", flush=True)
sys.exit(0 if OK[0] == OK[1] else 1)
