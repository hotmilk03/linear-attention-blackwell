"""Mixed decode + prefill split of the vLLM plugin (e2e/vllm_kda.py; ksc/plan/e2e/MIX_SPLIT.md): gates and the B200 microbench.

  python tests/mix_split.py num  [--out res.json]          (i) numerics on any CUDA GPU with vLLM 0.33 + fla (MODE 'ref': fla for the long
                                                               sequences, vLLM's own op for the short ones; no B200 kernel needed)
  CUTE_DSL_ARCH=sm_100a python tests/mix_split.py loop     (ii) a synthetic serving loop on a spoofed B200 (CuTe kernels no-ops): the v3
                                                               cache stays <= its cap, GPU memory stays flat, the routed call sees only
                                                               prefill lens; + the unsplit / unbounded controls (the leak, priced)
  python tests/mix_split.py bench --cache <tgz> [--cells H:N:n,...]   B200: per-call time of the plugin (vllm / ours / ours:nosplit)
  CUTE_DSL_ARCH=sm_100a python tests/mix_split.py bench --dry --precompile <out.tgz>   any GPU: the bench's flow + its kernel cache

(i) per case (decodes as a prefix -- vLLM's order --, suffix, middle, interleaved, all-decode, no-decode, empty padding rows, SPLIT_L 16,
strided q / k / v, ops recurrent / packed / chunk, H 16 / 32):
  - 'weak' gates (every gate >= -5: the clamp is a no-op, so ours' clamped gate and vLLM's exact gate agree): the split call vs the
    unsplit call (SPLIT off, same MODE) and vs vLLM's original on the whole call: o and final state; long tokens / rows of split and
    unsplit bitwise equal (the long sequences run the same fla call either way);
  - the short sequences vs an FP64 recurrence on the model's exact gate (the semantics of vLLM's decode op): no less accurate than
    vLLM's original on the same rows (its chunk path is ~1.5-2.6e-3 off in state on a 1-token sequence; the recurrent op ~1e-7), which
    is also why the whole-call bounds are 5e-3;
  - 'strong' gates (many < -5): the plugin's --check record (merged reference: the clamped original for the long sequences, the exact
    original for the short ones, whole call), and the FP64 check of the short ones on the exact gate;
  - call bookkeeping: the op that ran, row-0 relocation, gathers, the state tensor updated in place (non-check) / untouched (check).
Prints one line per check, 'MIXSPLIT <ok>/<n>'; exit 1 on any failure."""
import argparse
import json
import os
import pathlib
import random
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "e2e"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402

D = 128


class Res:
    def __init__(self):
        self.rows, self.bad = [], 0

    def check(self, name, ok, detail=""):
        self.rows.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300]))
        self.bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail != "" else ""), flush=True)


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def inputs(lens, H, seed, strong=False, strided=False, dev="cuda"):
    """vLLM-like tensors of one mixed call: q / k / v dense conv outputs (or views of one projection), beta a column slice, the raw gate,
    A_log / dt_bias, a compact fp32 h0 (rows of 1..16-token sequences = running requests: a state; others: half zero, half resumed)"""
    T, B = sum(lens), len(lens)
    g_ = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g_)    # noqa: E731
    if strided:
        big = rn(1, T, 3 * H * D + H).bfloat16()
        q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
        beta = big[..., 3 * H * D:]
    else:
        q, k, v = (rn(1, T, H, D).bfloat16() for _ in range(3))
        beta = rn(1, T, H + D).bfloat16()[..., :H]                  # vLLM: a column slice of the in_proj output
    if strong:
        graw = (rn(1, T, H, D) * 3).bfloat16()
        A = torch.log(torch.empty(H, device=dev).uniform_(1, 16, generator=g_))
        dt = torch.empty(H * D, device=dev).uniform_(-4, 1, generator=g_)
    else:                                       # -exp(A) softplus(g + dt) >= -2 * softplus(2.0) = -4.25 > -5
        graw = (rn(1, T, H, D) * 0.5).clamp(-3, 1.5).bfloat16()
        A = torch.log(torch.empty(H, device=dev).uniform_(0.5, 2, generator=g_))
        dt = torch.empty(H * D, device=dev).uniform_(-4, 0.5, generator=g_)
    h0 = 0.1 * rn(B, H, D, D)
    for i, n in enumerate(lens):
        if n > 16 and i % 2 == 0:
            h0[i] = 0                             # a first chunk (vLLM's gather zeroes it)
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(B)], dtype=torch.int32, device=dev)
    return q, k, v, graw, beta, A, dt, h0, cu


def call(VK, x, h0, out=None, fresh_v=False):
    """VK.patched as vLLM calls it.  fresh_v: a copy of v (the original op writes its output INTO a contiguous v when out is None)"""
    q, k, v, graw, beta, A, dt, _, cu = x
    if fresh_v and v.is_contiguous():
        v = v.clone()
    return VK.patched(q, k, v, graw, beta, A, dt, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True,
                      cu_seqlens=cu, lower_bound=None, out=out)


def fp64_short(x, lens, rows):
    """the exact KDA recurrence (FP64) of the sequences `rows` from their h0, on the model's raw softplus gate (vLLM's decode semantics):
    S <- exp(g) * S (per key column); u = beta (v - S k); S <- S + u k^T; o = S q (q, k l2-normalised, eps 1e-6; q * D^-0.5)"""
    q, k, v, graw, beta, A, dt, h0, _ = x
    offs = [0]
    for n in lens:
        offs.append(offs[-1] + n)
    outs, fins = [], []
    for r in rows:
        S = h0[r].double().clone()                                  # [H, V, K]
        for t in range(offs[r], offs[r + 1]):
            qt, kt, vt = (y[0, t].double() for y in (q, k, v))       # [H, D]
            qt = qt / torch.sqrt((qt * qt).sum(-1, keepdim=True) + 1e-6) * D ** -0.5
            kt = kt / torch.sqrt((kt * kt).sum(-1, keepdim=True) + 1e-6)
            gt = graw[0, t].double() + dt.double().view(-1, D)
            gt = -torch.exp(A.double()).view(-1, 1) * torch.where(gt > 20, gt, torch.log1p(torch.exp(gt)))
            bt = torch.sigmoid(beta[0, t].double())
            S = S * torch.exp(gt)[:, None, :]
            u = bt[:, None] * (vt - torch.einsum("hvk,hk->hv", S, kt))
            S = S + u[:, :, None] * kt[:, None, :]
            outs.append(torch.einsum("hvk,hk->hv", S, qt))
        fins.append(S)
    return torch.stack(outs)[None], torch.stack(fins)


CASES = [   # name, lens, H, extra
    ("prefix H16", [1] * 8 + [300], 16, {}),
    ("prefix 2 prefills H32", [1] * 8 + [300, 200], 32, {}),
    ("prefix 64 dec H32", [1] * 64 + [2048], 32, {}),
    ("suffix H32", [300] + [1] * 8, 32, {}),
    ("middle H16", [300] + [1] * 5 + [200], 16, {}),
    ("interleaved H16", [1, 300, 1, 1, 200, 1], 16, {}),
    ("padding rows H16", [1] * 4 + [300, 0, 0], 16, {}),
    ("strided prefix H16", [1] * 8 + [300], 16, dict(strided=True)),
    ("packed op prefix H16", [1] * 8 + [300], 16, dict(op="packed")),
    ("packed op interleaved H32", [1, 300, 1, 1, 200, 1], 32, dict(op="packed")),
    ("chunk op prefix H16", [1] * 8 + [300], 16, dict(op="chunk")),
    ("chunk op interleaved H32", [1, 300, 1, 1, 200, 1], 32, dict(op="chunk")),
    ("SPLIT_L 16 H16", [5, 1, 16, 300, 17, 1], 16, dict(L=16)),
    ("all decode H16", [1] * 8, 16, {}),
    ("no decode H32", [300, 200], 32, {}),
]


def gate_num(a):
    import vllm_kda as VK
    VK.install()
    VK.MODE = "ref"
    R = Res()
    orig = VK._ORIG[0]
    for name, lens, H, ex in CASES:
        VK.SPLIT_L, VK.SPLIT_OP = ex.get("L", 1), ex.get("op", "recurrent")
        VK._SPLITC.clear()
        short = [i for i, n in enumerate(lens) if 0 < n <= VK.SPLIT_L]
        long_ = [i for i, n in enumerate(lens) if n > VK.SPLIT_L]
        offs = [0]
        for n in lens:
            offs.append(offs[-1] + n)
        ts = [t for i in short for t in range(offs[i], offs[i + 1])]
        tl = [t for i in long_ for t in range(offs[i], offs[i + 1])]
        for strong in (False, True):
            tag = f"{name} {'strong' if strong else 'weak'}"
            x = inputs(lens, H, seed=len(R.rows) + 7, strong=strong, strided=ex.get("strided", False))
            h0 = x[7]
            try:
                with torch.inference_mode():                 # vLLM runs the layer in inference mode
                    VK.SPLIT, VK.CHECK = False, False
                    o_u, f_u = call(VK, x, h0.clone(), fresh_v=True)
                    VK.SPLIT = True
                    s0 = dict(VK.STATS)
                    st_in = h0.clone()
                    o_s, f_s = call(VK, x, st_in, fresh_v=True)
                    d = {kk: VK.STATS.get(kk, 0) - (s0.get(kk, 0) if isinstance(s0.get(kk, 0), int) else 0)
                         for kk in ("split_calls", "split_all_short", "split_reloc", "split_gather_long", "split_gather_short",
                                    "split_op_recurrent", "split_op_packed", "split_op_chunk", "fallback")}
                    o_v, f_v = orig(x[0], x[1], x[2], x[3], x[4], x[5], x[6], initial_state=h0.clone(), output_final_state=True,
                                    lower_bound=None, use_qk_l2norm_in_kernel=True, cu_seqlens=x[8],
                                    out=torch.empty(1, sum(lens), H, D, dtype=torch.bfloat16, device="cuda"))
                    VK.CHECK = True
                    VK.STATS["check"].clear()
                    call(VK, x, h0.clone(), fresh_v=True)
                    VK.CHECK = False
                    ck = VK.STATS["check"][-1] if VK.STATS["check"] else {}
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                R.check(f"{tag}: ran", False, f"{type(e).__name__}: {e}")
                continue
            errs = [e for e in VK.STATS["errors"] if "split" in e]
            R.check(f"{tag}: no plugin error / fallback", not errs and d["fallback"] == 0, errs[-1:] or d)
            if not short:
                R.check(f"{tag}: no split (no short sequence), bitwise = SPLIT off", d["split_calls"] == 0 and torch.equal(o_s, o_u)
                        and torch.equal(f_s, f_u), d)
                continue
            if not long_:
                R.check(f"{tag}: all short -> the original, bitwise", d["split_all_short"] == 1 and torch.equal(o_s, o_v)
                        and torch.equal(f_s, f_v), d)
                continue
            op = ex.get("op", "recurrent")
            R.check(f"{tag}: split ran op {op}", d["split_calls"] == 1 and d[f"split_op_{op}"] == 1, d)
            if 0 in short:
                R.check(f"{tag}: row 0 relocated", d["split_reloc"] == (op != "chunk"), d)
            R.check(f"{tag}: final state = the passed state tensor, updated in place", f_s is st_in)
            tsi, tli = torch.tensor(ts, device="cuda"), torch.tensor(tl, device="cuda")
            si, li = torch.tensor(short, device="cuda"), torch.tensor(long_, device="cuda")
            R.check(f"{tag}: long tokens / rows bitwise = SPLIT off", torch.equal(o_s[:, tli], o_u[:, tli]) and torch.equal(f_s[li], f_u[li]))
            empty = [i for i, n in enumerate(lens) if n == 0]
            if empty:
                ei = torch.tensor(empty, device="cuda")
                R.check(f"{tag}: empty rows keep h0 (bitwise)", torch.equal(f_s[ei], h0[ei]))
            # the short sequences vs the exact recurrence: the split must be no less accurate than vLLM's own original on the same rows
            # (the chunk op keeps bf16 intermediates: ~1.5-2.6e-3 state error on a 1-token sequence; the recurrent op is fp32 throughout)
            o64, f64 = fp64_short(x, lens, short)
            r_o, r_f = rel(o_s[:, tsi], o64), rel(f_s[si], f64)
            v_o, v_f = rel(o_v[:, tsi], o64), rel(f_v[si], f64)
            lim_f = 1e-5 if op != "chunk" else 1.05 * v_f + 1e-7
            R.check(f"{tag}: short vs FP64 exact gate: o rel {r_o:.2e} (original {v_o:.2e}) <= max(4e-3, 1.05 x original), state rel "
                    f"{r_f:.2e} (original {v_f:.2e}) <= {lim_f:.1e}", r_o <= max(4e-3, 1.05 * v_o) and r_f <= lim_f)
            if not strong:                   # whole call; the bound is the chunk references' own short-row error (above), not the split's
                r1, r2 = rel(o_s, o_u), rel(f_s, f_u)
                R.check(f"{tag}: split vs SPLIT off (weak gate): o {r1:.2e} <= 5e-3, state {r2:.2e} <= 5e-3", r1 <= 5e-3 and r2 <= 5e-3)
                r3, r4 = rel(o_s, o_v), rel(f_s, f_v)
                R.check(f"{tag}: split vs vLLM original, whole call: o {r3:.2e} <= 5e-3, state {r4:.2e} <= 5e-3", r3 <= 5e-3 and r4 <= 5e-3)
            r5, r6 = ck.get("o_rel", 9), ck.get("state_rel", 9)
            R.check(f"{tag}: --check record (merged reference): o {r5:.2e} <= 5e-3, state {r6:.2e} <= 5e-3; short o "
                    f"{ck.get('o_rel_short', 9):.2e} state {ck.get('state_rel_short', 9):.2e}",
                    ck.get("split") == len(short) and r5 <= 5e-3 and r6 <= 5e-3)
    # the check path must leave vLLM's state tensor alone; the non-check split writes into it (the contract vLLM relies on: it scatters
    # the returned final state, which is that tensor)
    lens, H = [1] * 4 + [300], 16
    VK.SPLIT, VK.SPLIT_L, VK.SPLIT_OP = True, 1, "recurrent"
    x = inputs(lens, H, seed=99)
    h0 = x[7].clone()
    with torch.inference_mode():
        VK.CHECK = True
        call(VK, x, h0, fresh_v=True)
        VK.CHECK = False
    R.check("check mode leaves initial_state untouched", torch.equal(h0, x[7]))
    if a.out:
        json.dump(R.rows, open(a.out, "w"), indent=1)
    print(f"MIXSPLIT {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    return R.bad


# ------------------------------------------------------------------------------------------------------------------- (ii) serving loop
def spoof(jit, hook="check"):
    from triton.runtime import driver         # Triton (pack, vLLM's op) builds for the real GPU, the CuTe stack for the spoofed B200
    cap = tuple(torch.cuda.get_device_capability())
    driver.active.get_device_capability = lambda d=None, _c=cap: _c
    jit.spoof_b200()
    jit.install_hook(hook)


def hy_bytes(jit):
    """bytes of the device tensors reachable from the persistent modules' HY caches (kda_b200/persistent*/forward.py: per-shape plans
    and rings in 'bufs', per-call-object plan tensors in 'fast') -- not the plugin's; reported apart from the plugin's own memory"""
    seen, tot = set(), 0

    def walk(x, depth=0):
        nonlocal tot
        if depth > 6:
            return
        if isinstance(x, torch.Tensor):
            if x.is_cuda:
                s = x.untyped_storage()
                if s.data_ptr() not in seen:
                    seen.add(s.data_ptr())
                    tot += s.nbytes()
        elif isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, depth + 1)
    for F in jit.loaded_forks():
        HY = getattr(F, "HY", None)
        if isinstance(HY, dict):
            walk(HY)
    return tot


def hy_sizes(jit):
    n = dict(fast=0, ptr=0, bufs=0)
    for F in jit.loaded_forks():
        HY = getattr(F, "HY", None)
        if isinstance(HY, dict):
            for kk in n:
                n[kk] += len(HY.get(kk, {}) or {})
    return n


def serve(VK, jit, steps, H, budgets, split, cap, seed, layers=3, nmax=64, two=0.1, last=0.15):
    """steps of a chunked-prefill server: n running decodes (random walk 0..nmax, +-3 per step) + one prefill chunk of budget - n tokens
    (sometimes the last, shorter chunk of a prompt; sometimes two prefills); `layers` KDA calls per step with the same lens"""
    VK.reset()
    VK.SPLIT, VK.V3_CAP = split, cap
    seen = []                                 # the raw lens every routed (v3) call got: with the split, prefill sequences only
    mk = VK._ours_v3

    def spy(*a, **kw):
        seen.append(list(a[8]))
        return mk(*a, **kw)
    VK._ours_v3 = spy
    rng = random.Random(seed)
    n, rows = nmax // 2, []
    try:
        for s in range(steps):
            n = max(0, min(nmax, n + rng.randint(-3, 3)))
            bud = budgets[(s // 50) % len(budgets)]
            N = bud - n if rng.random() > last else rng.randint(64, bud - n)
            lens = [1] * n + ([N] if rng.random() > two else [N // 2, N - N // 2])
            x = inputs(lens, H, seed=s, dev="cuda")
            t0 = time.perf_counter()
            paths = []
            with torch.inference_mode():
                for _ in range(layers):
                    call(VK, x, x[7])
                    paths.append(VK.STATS.get("path"))
            host = (time.perf_counter() - t0) * 1e6
            del x
            torch.cuda.synchronize()
            hyb = hy_bytes(jit)
            rows.append(dict(step=s, n=n, lens_long=lens[n:], v3=len(VK._V3), alloc=torch.cuda.memory_allocated(), hy=hyb,
                             own=torch.cuda.memory_allocated() - hyb, reserved=torch.cuda.memory_reserved(), host_us=host, paths=paths))
    finally:
        VK._ours_v3 = mk
    return rows, seen


def gate_loop(a):
    import vllm_kda as VK
    from kda_b200 import jit
    jit.install()
    for c in a.cache.split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    spoof(jit)
    VK.install()
    VK.MODE = "ours"
    R = Res()
    out = {}
    # A: the default (split on, cap 8) over a long run; budgets 2K (route) and 8K (cp2SJ at H16, SRQH at H32)
    for H in (16, 32):
        hb = hy_sizes(jit)
        rows, seen = serve(VK, jit, a.steps, H, [2048, 8192], True, 8, seed=H)
        hy = {kk: hy_sizes(jit)[kk] - hb[kk] for kk in hb}
        warm = rows[len(rows) // 5:]
        al = [r["own"] for r in warm]            # the plugin's memory: allocated minus what forward.HY holds (reported below)
        q1, q4 = max(al[:len(al) // 4]), max(al[-len(al) // 4:])      # both windows span the 2K and the 8K phases (50 steps each)
        hy0, hy1 = warm[0]["hy"], rows[-1]["hy"]
        out[f"split_H{H}"] = dict(rows=rows, hy=hy)
        print(f"   A H{H}: forward.HY tensors {hy0 / 2**20:.0f} -> {hy1 / 2**20:.0f} MiB over steps {warm[0]['step']}..{rows[-1]['step']} "
              f"({(hy1 - hy0) / max(1, hy['bufs']) / 2**20:.1f} MiB per new 'bufs' entry; allocated {warm[0]['alloc'] / 2**20:.0f} -> "
              f"{rows[-1]['alloc'] / 2**20:.0f} MiB)", flush=True)
        R.check(f"A H{H}: v3 cache <= 8 on every step", max(r["v3"] for r in rows) <= 8, max(r["v3"] for r in rows))
        R.check(f"A H{H}: routed calls saw prefill lens only (min raw len > 1)", seen and min(min(s) for s in seen) > 1,
                f"{len(seen)} calls, min len {min(min(s) for s in seen) if seen else None}, fresh builds "
                f"{sum(r['paths'][0] == 'fresh' for r in rows)}")
        R.check(f"A H{H}: plugin memory (allocated - forward.HY) flat after warm-up: max of first quarter {q1 / 2**20:.0f} MiB, of last "
                f"quarter {q4 / 2**20:.0f} MiB "
                f"(max {max(al) / 2**20:.0f}, min {min(al) / 2**20:.0f})", q4 <= q1 * 1.10 + 64 * 2**20)
        R.check(f"A H{H}: evictions happened (cap reached), plugin errors 0", VK.STATS.get("v3_evicted", 0) > 0
                and not [e for e in VK.STATS["errors"]], (VK.STATS.get("v3_evicted"), VK.STATS["errors"][-1:]))
        print(f"   A H{H}: fresh steps {sum(r['paths'][0] == 'fresh' for r in rows)} / {len(rows)}, evicted {VK.STATS.get('v3_evicted', 0)}, forward.HY entries added {hy}, host us/step median "
              f"{statistics.median(r['host_us'] for r in rows):.0f} (fresh steps {statistics.median([r['host_us'] for r in rows if r['paths'][0] == 'fresh'] or [0]):.0f}, "
              f"replay steps {statistics.median([r['host_us'] for r in rows if r['paths'][0] == 'graph'] or [0]):.0f})", flush=True)
        VK.STATS["errors"].clear()
        VK.STATS["v3_evicted"] = 0
    # B: today's behaviour (split off, unbounded): the leak, priced (MiB per mixed step), short run at H16 2K; C / D: either fix alone
    grow = {}
    for split, cap, tag in ((False, 0, "B unsplit unbounded"), (False, 8, "C unsplit cap 8"), (True, 0, "D split unbounded")):
        hb = hy_sizes(jit)
        rows, seen = serve(VK, jit, a.leak_steps, 16, [2048], split, cap, seed=5, nmax=48)
        hy = {kk: hy_sizes(jit)[kk] - hb[kk] for kk in hb}
        al = [r["alloc"] for r in rows]
        i0 = 10                                   # after the cap-8 cache has filled
        per = (al[-1] - al[i0]) / max(1, len(al) - 1 - i0) / 2**20
        grow[tag[0]] = max(al[i0:]) - al[i0]
        out[tag] = dict(rows=rows, hy=hy)
        print(f"   {tag}: {len(rows)} steps, v3 max {max(r['v3'] for r in rows)}, allocated {al[i0] / 2**20:.0f} -> "
              f"{al[-1] / 2**20:.0f} MiB = {per:.1f} MiB/step; fresh steps {sum(r['paths'][0] == 'fresh' for r in rows)}, host us/step median "
              f"{statistics.median(r['host_us'] for r in rows):.0f} (fresh steps "
              f"{statistics.median([r['host_us'] for r in rows if r['paths'][0] == 'fresh'] or [0]):.0f}); forward.HY entries added {hy}",
              flush=True)
        if tag.startswith("B"):
            R.check(f"{tag}: grows (the leak this fixes): {per:.1f} MiB/step > 5", per > 5)
        if tag.startswith("C"):
            R.check(f"{tag}: bounded: v3 <= 8, growth after step {i0} {grow['C'] / 2**20:.0f} MiB < 1/4 of B's {grow['B'] / 2**20:.0f}",
                    max(r["v3"] for r in rows) <= 8 and grow["C"] < grow["B"] / 4)
    VK.reset()
    if a.cache:                               # with the box cache installed: which kernels of these shapes it would miss (arbitrary T)
        miss = sorted({f"{e['module']}/{e['kernel']} {e.get('arm')}" for e in jit.CACHE_EV if not e["hit"]})
        print(f"   cache: {len({e['kernel'] for e in jit.CACHE_EV})} kernels seen, misses {len(miss)}: {miss[:6]}", flush=True)
    if a.out:
        json.dump(dict(checks=R.rows, runs={k: dict(hy=v["hy"], rows=[{kk: r[kk] for kk in ("step", "n", "v3", "alloc", "hy", "own",
                                                                                                "host_us", "paths")} for r in v["rows"]])
                                             for k, v in out.items()}), open(a.out, "w"))
    print(f"MIXSPLIT {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    return R.bad


# ---------------------------------------------------------------------------------------------------------------------- B200 bench
def gate_bench(a):
    """per-call cost of the plugin on one mixed call ([1] * n + [N], H), modes alternating per round; CUDA events around K back-to-back
    calls (GPU time incl. host gaps), after a fresh + capture warm-up.  The B200 counterpart of the per-layer model (MIX_SPLIT.md 2)"""
    import vllm_kda as VK
    from kda_b200 import jit
    jit.install()
    for c in a.cache.split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    if a.dry:
        spoof(jit, "precompile" if a.precompile else "check")
    else:
        jit.install_hook("run")
    VK.install()
    modes = a.modes.split(",")
    res = []
    for cell in a.cells.split(","):
        H, N, n = (int(z) for z in cell.split(":"))
        lens = [1] * n + [N]
        x = inputs(lens, H, seed=n + N)
        h0 = x[7]
        tm = {m: [] for m in modes}
        VK.reset()
        try:
            with torch.inference_mode():
                for m in modes:
                    VK.MODE = m
                    for _ in range(3):                          # fresh, capture, replay
                        call(VK, x, h0)
                torch.cuda.synchronize()
                for r in range(a.rounds):
                    for m in (modes if r % 2 == 0 else modes[::-1]):
                        VK.MODE = m
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        for _ in range(a.reps):
                            call(VK, x, h0)
                        e1.record()
                        torch.cuda.synchronize()
                        tm[m].append(e0.elapsed_time(e1) * 1e3 / a.reps)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            res.append(dict(H=H, N=N, n=n, error=f"{type(e).__name__}: {e}"[:300]))
            continue
        rec = dict(H=H, N=N, n=n, **{f"us_{m}": round(statistics.median(v), 1) for m, v in tm.items()},
                   errors=VK.STATS["errors"][-2:], split_calls=VK.STATS.get("split_calls", 0))
        if "ours" in tm and "ours:nosplit" in tm:
            rec["split_vs_nosplit"] = round(statistics.median(tm["ours"]) / statistics.median(tm["ours:nosplit"]), 3)
        if "ours" in tm and "vllm" in tm:
            rec["ours_vs_vllm"] = round(statistics.median(tm["ours"]) / statistics.median(tm["vllm"]), 3)
        print(json.dumps(rec), flush=True)
        res.append(rec)
    for cell in [c for c in a.extra.split(",") if c]:  # more shapes to compile (no timing): 'H:l1+l2+...', '1xK' = K one-token sequences
        H, spec = cell.split(":")
        lens = [x for t in spec.split("+") for x in ([1] * int(t[2:]) if t.startswith("1x") else [int(t)])]
        x = inputs(lens, int(H), seed=len(lens))
        VK.reset()
        n0 = len(jit.CACHE_EV)
        with torch.inference_mode():
            for m in [m for m in modes if m != "vllm"]:
                VK.MODE = m
                call(VK, x, x[7])
        torch.cuda.synchronize()
        print(json.dumps(dict(extra=cell, kernels=len(jit.CACHE_EV) - n0, errors=VK.STATS["errors"][-2:])), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    miss = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV if not e["hit"]})
    print(f"KERNELS seen {len({e['kernel'] for e in jit.CACHE_EV})}, not in the installed cache {len(miss)}: {miss[:8]}", flush=True)
    if a.precompile:
        stage = pathlib.Path(os.environ["FLASHINFER_WORKSPACE_BASE"])
        kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
        man = jit.cache_pack(stage, a.precompile, kern)
        print(f"PRECOMPILE {len(kern)} kernels -> {a.precompile} (arch {man['arch']})", flush=True)
    return sum("error" in r for r in res)


BENCH_CELLS = ",".join(f"{H}:{N}:{n}" for H in (32, 16) for N in (8192, 2048) for n in (0, 16, 64, 128, 512))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("num", "loop", "bench"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--leak-steps", type=int, default=40)
    ap.add_argument("--cells", default=BENCH_CELLS)
    ap.add_argument("--modes", default="vllm,ours,ours:nosplit")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--cache", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--precompile", default="", help="with --dry: compile the cells' kernels (spoofed B200) and pack them into this tgz")
    ap.add_argument("--extra", default="", help="bench: more shapes run once per non-vllm mode (kernel coverage), e.g. 32:4+8176,32:1x12+4+8176")
    a = ap.parse_args()
    bad = {"num": gate_num, "loop": gate_loop, "bench": gate_bench}[a.what](a)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
