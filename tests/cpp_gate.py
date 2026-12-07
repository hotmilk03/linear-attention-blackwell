"""CPP gate: KDA_PLUGIN_CPP (the C++ dispatch op, e2e/cpp/kda_cpp.cpp) vs LEAN 1 bitwise, through vllm_kda.patched, on a spoofed B200
(CUTE_DSL_ARCH=sm_100a; CuTe kernels no-ops, Triton ops real).  Same two stacks as tests/lean_gate.py:
  spoof  the real routed call objects (no-op kernels; c.out filled with random data once per entry): the pack buffers, vLLM's decode op
         outputs / state rows, the output gather / copy, the state rows' way back, A / dt refresh are real;
  fake   kda_b200.make_call replaced by a torch call object (deterministic elementwise functions of all inputs incl. A / dt and h0).
Per (stack, style, H, shape, arm order): VK.reset(), then --steps steps over 3 layers (different q / k / v / gate / beta / A_log /
dt_bias), each step one call per arm ('ours~ln1' and 'ours~cpp', + --sfx) on the same inputs: o, the returned final state, the state
tensor passed in (in place), every entry's pack buffers / own_st / A / dt -- bitwise; the STATS a call adds (all keys but cpp*) equal
between the arms once both run their reuse path; the C++ op actually ran (STATS cpp) from the 4th call of the shape on.  Styles:
  GLM       bounded gate (lower bound -5), `out` given, vLLM-faithful layouts: q / k / v strided views of one conv output, beta a
            row-strided in_proj column (--dense: dense q / k / v / beta)
  Kimi      unbounded (remap) gate, no `out`, q / k / v / beta strided views of one projection
  --pd      P + D (MODE ours:pdall, Kimi gate, a _PD context of pre-conv rows, as tests/lean_gate.py --pd): + the conv-state cache;
            split calls run the op's run_pd, unsplit / B = 1 ones LEAN's default path
B200 modes (as tests/lean_gate.py): --real runs the real routed kernels on a B200 (off a B200: 'CPPGATE SKIP', exit 0), the package's
call objects only (spoof stack without the spoof), GLM H16 faithful on [1]*32+[8192], [1]*32+[700,1500,2300,3700], unsplit [1]*32+[2048]
(--pd: Kimi H32 P + D on [1]*32+[8192], [1]*32+[700,1500,2300,3700], [8192]); --cover runs the same shape set on the spoofed stack with
--cache installed ('CACHE MISSES n' = kernels a B200 box would compile); --cache <tgz>[,<tgz>] installs kda_b200 kernel caches first.
Steps default 8, 5 under --real / --cover (the C++ arm's op runs from its 3rd call of a shape on: >= 2 C++ calls per case).
Prints PASS / FAIL lines, 'CACHE MISSES n of m kernels seen' (--real / --cover) and 'CPPGATE ok/n' (+ the C++ fallback counters).
  CUTE_DSL_ARCH=sm_100a python tests/cpp_gate.py [--stack spoof,fake] [--sfx ~fb1] [--st own] [--quick]
  python tests/cpp_gate.py --real --cache <tgz>            (B200)      python tests/cpp_gate.py --pd --real --cache <tgz>      (B200)"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--tree", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--stack", default="spoof,fake")
ap.add_argument("--steps", type=int, default=None, help="default 8; 5 under --real / --cover")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--dense", action="store_true", help="GLM style with dense q / k / v / beta (default: vLLM-faithful strided views)")
ap.add_argument("--sfx", default="", help="extra arm suffix on both arms, e.g. ~fb1 (FASTB on)")
ap.add_argument("--st", default="copy", help="VK.LEAN_ST: copy / own")
ap.add_argument("--styles", default="GLM,Kimi")
ap.add_argument("--H", default="16,32")
ap.add_argument("--rule", default="min", help="VK.SPLIT_RULE (min: the split decision does not depend on call counts)")
ap.add_argument("--pd", action="store_true", help="P + D: MODE ours:pdall with a _PD context (pre-conv rows), Kimi gate; + conv cache")
ap.add_argument("--seq", type=int, default=0, help="N: arm-alone sequences of N calls (use with --rule fit; see run_seq)")
ap.add_argument("--real", action="store_true", help="B200: the real routed kernels (GLM H16 faithful / --pd Kimi H32 rows); else SKIP")
ap.add_argument("--cover", action="store_true", help="the --real shape set on the spoofed stack + --cache: report the cache's misses")
ap.add_argument("--cache", default="", help="--real / --cover: kda_b200 kernel cache tgz(s) to install first (comma-separated)")
a = ap.parse_args()
RS = a.real or a.cover
if a.steps is None:
    a.steps = 5 if RS else 8
sys.path.insert(0, os.path.join(a.tree, "tests"))
sys.path.insert(0, os.path.join(a.tree, "e2e"))
sys.path.insert(0, a.tree)
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402

if a.real and torch.cuda.get_device_capability()[0] != 10:
    print(f"CPPGATE SKIP: --real needs a B200 (this GPU: {torch.cuda.get_device_name()}, "
          f"sm_{''.join(map(str, torch.cuda.get_device_capability()))})", flush=True)
    sys.exit(0)
import vllm_kda as VK  # noqa: E402
import pack_inputs as PK  # noqa: E402
import pd_conv as PC  # noqa: E402
import kda_b200  # noqa: E402

VK.install()
from vllm.models.kimi_k3.nvidia.ops.third_party import kda as _KO  # noqa: E402,F401
from kda_b200 import jit as _jit  # noqa: E402
if RS:
    _jit.install()
    for _c in a.cache.split(","):
        if _c:
            print("cache", {k: v for k, v in _jit.cache_install(_c).items() if k != "versions"}, flush=True)
    a.stack = "spoof"                  # = the package's own call objects (--real: with their real kernels)
    a.styles = "Kimi" if a.pd else "GLM"
    a.H = "32" if a.pd else "16"
    a.dense = False                    # GLM: vLLM-faithful layouts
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


def inputs(lens, H, seed, strided, nl=3):
    g_ = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g_)   # noqa: E731
    T, B = sum(lens), len(lens)
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(B)], dtype=torch.int32, device=dev)
    layers = []
    for _ in range(nl):
        if strided:                       # vLLM: q / k / v views of the conv output, beta a column of the in_proj rows
            big = (rn(1, T, 3 * H * D) * 0.5).to(bf)
            q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
            proj = rn(1, T, 3 * H * D + H + 2 * D).to(bf)
            beta = proj[..., 3 * H * D:3 * H * D + H]
        else:
            q, k, v = ((rn(1, T, H, D) * 0.5).to(bf) for _ in range(3))
            beta = rn(1, T, H).to(bf)
        g = (rn(1, T, H, D) * 2).to(bf)
        A = torch.log(torch.empty(H, device=dev).uniform_(1, 16, generator=g_))
        dt = torch.empty(H * D, device=dev).uniform_(-4, 1, generator=g_)
        layers.append((q, k, v, g, beta, A, dt))
    return layers, 0.1 * rn(B, H, D, D), cu


def inputs_pd(lens, H, seed, nl=3):
    """P + D (as tests/lean_gate.py): per layer a pd_conv.make layer (pre-conv in_proj rows, conv weights, conv-state cache, cache
    indices, raw gate, A / dt)"""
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
    assert ctx.done and ctx.written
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
    with torch.inference_mode(False):
        for e in VK._V3.values():
            c = e.get("c")
            if c is not None and id(c) not in FILLED:
                FILLED.add(id(c))
                c.out.normal_()
    torch.cuda.synchronize()


def entry_snap():
    r = {}
    for key, e in VK._V3.items():
        if e.get("own") is not None:
            r[key] = [x.clone() for x in e["own"]] + [e["own_st"].clone(), e["A"].clone(), e["dt"].clone()]
    return r


def sdelta(s0, s1):
    """the STATS a call added (numbers + shapes), without the C++ counters"""
    d = {k_: v_ - s0.get(k_, 0) for k_, v_ in s1.items() if isinstance(v_, (int, float)) and not isinstance(v_, bool)
         and not k_.startswith("cpp") and v_ != s0.get(k_, 0)}
    sh0, sh1 = s0.get("shapes", {}), s1.get("shapes", {})
    d["shapes"] = {k_: v_ - sh0.get(k_, 0) for k_, v_ in sh1.items() if v_ != sh0.get(k_, 0)}
    d["path"] = s1.get("path")
    return d


def snap_stats():
    s = dict(VK.STATS)
    s["shapes"] = dict(VK.STATS["shapes"])
    return s


SHAPES = [("[1]*32+[8192]", [1] * 32 + [8192], True), ("[1]*32+[700,1500,2300,3700]", [1] * 32 + [700, 1500, 2300, 3700], True),
          ("[1]*128+[15360]", [1] * 128 + [15360], True), ("B1 [8192]", [8192], True), ("unsplit [1]*32+[2048] (padded)", [1] * 32 + [2048], False),
          ("[1]*16+[2040]", [1] * 16 + [2040], True), ("B1 [8100] (padded)", [8100], True), ("unsplit [1]*16+[2040]", [1] * 16 + [2040], False)]
if RS and a.pd:                          # the 0c Kimi TP1 rows' KDA calls (H32, P + D): chunk8k_d32, mixu8k_d32, an 8K prefill
    SHAPES = [SHAPES[0], SHAPES[1], SHAPES[3]]
elif RS:                                 # the 0c GLM rows' KDA calls (H16, bounded gate): chunk8k_d32, mixu8k_d32, chunk2k_h0_d32
    SHAPES = [SHAPES[0], SHAPES[1], SHAPES[4]]
elif a.pd:                               # P + D (Kimi gate, MODE ours:pdall): split shapes (C++ run_pd) + unsplit / B1 (LEAN's default path)
    SHAPES = [SHAPES[0], SHAPES[1], SHAPES[5], SHAPES[3], SHAPES[4]]
    a.styles = "Kimi"
if a.quick and not RS:
    SHAPES = [SHAPES[0], SHAPES[3], SHAPES[4]]
mk0 = kda_b200.make_call
VK.MODE = "ours"
VK.LEAN_ST = a.st
VK.SPLIT_RULE = a.rule
BASEM = "ours:pdall" if a.pd else "ours"
ARMS = (BASEM + "~ln1" + a.sfx, BASEM + "~cpp" + a.sfx)


def run_seq():
    """--seq N: per (stack, style, H, shape) each arm runs the same N calls alone from VK.reset() (the 'fit' split rule's per-plan call
    counter decides split / unsplit: the decision sequence itself is compared, crossing SPLIT_STABLE); every call's o / final state /
    state in place (+ P + D: the conv-state cache) bitwise, and the run's STATS (all keys but cpp*) equal"""
    shapes = [("[1]*32+[2048]", [1] * 32 + [2048]), ("[1]*16+[2040]", [1] * 16 + [2040]),
              ("[1]*32+[700,1500,2300,3700]", [1] * 32 + [700, 1500, 2300, 3700])]
    for stack in a.stack.split(","):
        kda_b200.make_call = mk0 if stack == "spoof" else FakeCall
        if stack == "fake" and FakeCall.refresh not in VK._CPP_NOREF:
            VK._cpp_load()
            VK._CPP_NOREF.append(FakeCall.refresh)
        for style in a.styles.split(","):
            glm = style == "GLM"
            for H in (int(x) for x in a.H.split(",")):
                for name, lens in shapes:
                    rec = {}
                    for arm in (0, 1):
                        VK.reset()
                        FILLED.clear()
                        VK.SPLIT = True
                        torch.manual_seed(1234)
                        if a.pd:
                            layers, h0, cu = inputs_pd(lens, H, seed=H + len(lens))
                        else:
                            layers, h0, cu = inputs(lens, H, seed=H + len(lens), strided=not (glm and a.dense))
                        VK._lens = (lambda c_, T_, _l=list(lens): _l)
                        VK.MODE = ARMS[arm]
                        s0, outs = snap_stats(), []
                        with torch.inference_mode():
                            for i in range(a.seq):
                                lay = layers[i % len(layers)]
                                if stack == "spoof" and i == 0:
                                    call(lay, h0, cu, glm)          # build the entry, fill its output once, start again
                                    fill_outs()
                                    s0 = snap_stats()
                                r = call(lay, h0, cu, glm)
                                if stack == "spoof" and len(FILLED) < len(VK._V3):
                                    fill_outs()                     # a new entry (the unsplit layout after the churn calls)
                                    r = call(lay, h0, cu, glm)
                                outs.append(tuple(x.cpu() if x is not None else None for x in r))
                        rec[arm] = (outs, sdelta(s0, snap_stats()))
                    (o0, d0), (o1, d1) = rec[0], rec[1]
                    bad = [i for i, (x, y) in enumerate(zip(o0, o1)) if not all(beq(u, w) for u, w in zip(x, y))]
                    tag = f"seq {stack} {style}{' P+D' if a.pd else ''} H{H} {name} rule {VK.SPLIT_RULE}"
                    check(f"{tag}: {a.seq} calls bitwise (o / final state / state in place{' / conv cache' if a.pd else ''})",
                          not bad and len(o0) == len(o1) == a.seq, bad[:4])
                    keys = ("split_calls", "split_churn", "split_below_nmin", "lean_split", "lean_v3")
                    check(f"{tag}: run STATS equal ({ {k_: d0.get(k_) for k_ in keys} }; C++ calls {VK.STATS.get('cpp', 0)})",
                          d0 == d1 and VK.STATS.get("cpp", 0) >= (a.seq // 3 if a.pd else a.seq // 2),
                          {k_: (d0.get(k_), d1.get(k_)) for k_ in set(d0) | set(d1) if d0.get(k_) != d1.get(k_)})
    kda_b200.make_call = mk0


if a.seq:
    run_seq()
    print("cpp counters", {k: v for k, v in VK.STATS.items() if k.startswith("cpp")})
    print(f"CPPGATE {OK[0]}/{OK[1]}", flush=True)
    sys.exit(0 if OK[0] == OK[1] else 1)
for stack in a.stack.split(","):
    kda_b200.make_call = mk0 if stack == "spoof" else FakeCall
    if stack == "fake" and FakeCall.refresh not in VK._CPP_NOREF:
        VK._cpp_load()
        VK._CPP_NOREF.append(FakeCall.refresh)          # the fake call object's refresh() is a no-op, as route / cp's
    for style in a.styles.split(","):
        glm = style == "GLM"
        for H in (int(x) for x in a.H.split(",")):
            for name, lens, split in SHAPES:
                for first in (0, 1):
                    tag = f"{stack} {style}{' P+D' if a.pd else ''} H{H} {name} {ARMS[first]}-first"
                    VK.reset()
                    FILLED.clear()
                    VK.SPLIT = split
                    if a.pd:
                        layers, h0, cu = inputs_pd(lens, H, seed=H + len(lens) + 7 * first)
                    else:
                        layers, h0, cu = inputs(lens, H, seed=H + len(lens) + 7 * first, strided=not (glm and a.dense))
                    VK._lens = (lambda c_, T_, _l=list(lens): _l)
                    bad, why, ncpp, nfast, sbad = 0, [], 0, 0, []
                    s_start = snap_stats()
                    with torch.inference_mode():
                        for step in range(a.steps):
                            lay = layers[step % len(layers)]
                            res, dl = {}, {}
                            for arm in (first, 1 - first):
                                VK.MODE = ARMS[arm]
                                s0 = snap_stats()
                                o, fin, st_in, cc = call(lay, h0, cu, glm)
                                if stack == "spoof" and not a.real and len(FILLED) < len(VK._V3):
                                    fill_outs()                    # first call built the entry: fill, then rerun this arm
                                    s0 = snap_stats()
                                    o, fin, st_in, cc = call(lay, h0, cu, glm)
                                s1 = snap_stats()
                                dl[arm] = sdelta(s0, s1)
                                c_ = s1.get("cpp", 0) - s0.get("cpp", 0)
                                if arm == 1:
                                    ncpp += c_
                                res[arm] = (o, fin, st_in, entry_snap(), c_, cc)
                            (o0, f0, s0_, e0, _, cc0), (o1, f1, s1_, e1, c1, cc1) = res[0], res[1]
                            # LEAN_ST own: a lean / C++ split leaves the state tensor alone (it returns the pool rows), the default
                            # split (fresh / capture calls) updates it in place: compare it when both arms took the same kind of path
                            l0, l1 = dl[0].get("lean_split", 0), dl[1].get("lean_split", 0)
                            st_ok = beq(s0_, s1_) if (a.st == "copy" or l0 == l1) else beq(s1_ if l1 else s0_, h0)
                            if not (beq(o0, o1) and beq(f0, f1) and st_ok and beq(cc0, cc1)):
                                bad += 1
                                why.append(f"step {step}: o {beq(o0, o1)} fin {beq(f0, f1)} st_in {st_ok} conv cache {beq(cc0, cc1)}")
                            for kk in e0:
                                if kk in e1 and not all(beq(x, y) for x, y in zip(e0[kk], e1[kk])):
                                    bad += 1
                                    why.append(f"step {step}: entry buffers differ {[beq(x, y) for x, y in zip(e0[kk], e1[kk])]}")
                            reuse0 = dl[0].get("lean_split", 0) + dl[0].get("lean_v3", 0)
                            if c1 and reuse0:              # both arms on their reuse path: the same STATS
                                nfast += 1
                                if dl[0] != dl[1]:
                                    sbad.append((step, {k_: (dl[0].get(k_), dl[1].get(k_)) for k_ in set(dl[0]) | set(dl[1])
                                                        if dl[0].get(k_) != dl[1].get(k_)}))
                    errs = list(VK.STATS["errors"])
                    check(f"{tag}: o / final state / state in place / {'conv cache / ' if a.pd else ''}entry buffers bitwise over {a.steps} "
                          f"steps", bad == 0, why[:3])
                    need = a.steps - 3 if (not a.pd or (split and len(lens) > 1)) else 0   # P + D unsplit: LEAN's default path
                    check(f"{tag}: C++ op ran ({ncpp} of {a.steps} cpp-arm calls), STATS per call equal to LEAN's ({nfast} steps)",
                          ncpp >= need and nfast >= need - 1 and not sbad, (ncpp, nfast, sbad[:2],
                                                                            {k_: v_ for k_, v_ in VK.STATS.items() if k_.startswith("cpp")}))
                    check(f"{tag}: no plugin error / fallback", not errs and VK.STATS["fallback"] == s_start.get("fallback", 0)
                          and VK.STATS.get("cpp_fallback", 0) == s_start.get("cpp_fallback", 0), (errs[-2:], VK.STATS["fallback"]))
                    VK.STATS["errors"].clear()
kda_b200.make_call = mk0
print("FL_STATS", PK.FL_STATS, "cpp counters", {k: v for k, v in VK.STATS.items() if k.startswith("cpp")},
      "op fallbacks", {i: n for i, n in enumerate(torch.ops.kda_cpp.fallbacks()) if n} if VK._CPPX[0] else None)
if RS:
    miss = sorted({f"{e['module']}/{e['kernel']} {e.get('arm')}" for e in _jit.CACHE_EV if not e["hit"]})
    print(f"CACHE MISSES {len(miss)} of {len({e['kernel'] for e in _jit.CACHE_EV})} kernels seen: {miss[:8]}", flush=True)
print(f"CPPGATE {OK[0]}/{OK[1]}", flush=True)
sys.exit(0 if OK[0] == OK[1] else 1)
