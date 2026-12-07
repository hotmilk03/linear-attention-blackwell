"""Bucketed v3 keys, the bounded plugin caches, the split threshold and the n = 0 diagnosis (e2e/vllm_kda.py; ksc/plan/e2e/MIX_SPLIT.md
§10-§12; PREREG results/mixb/PREREG_MIXB.md).

  CUTE_DSL_ARCH=sm_100a python tests/bucket.py dry  [--out r.json]     RTX 5090, spoofed B200 (CuTe kernels no-ops)
  python tests/bucket.py dry --real --cache <tgz>                      B200: + outputs bitwise
  CUTE_DSL_ARCH=sm_100a python tests/bucket.py loop [--out r.json]     RTX 5090, spoofed B200: churn loop + cache bounds
  CUTE_DSL_ARCH=sm_100a python tests/bucket.py host                    RTX 5090, spoofed B200: n = 0 host time, ours vs ours:nosplit
  python tests/bucket.py bench --cache <tgz> [--cells H:N:n,...]       B200: carry-over balanced split / nosplit microbench

dry, per group of raw lens that share a padded route (B = 1 and B > 1, H 16 / 32, the Kimi remap gate and the bounded gate):
  - each raw lens through the bucketed path (the entry built by the group's first lens, reused after: path 'eager-reuse', no rebuild)
    and through the raw-key path on a fresh entry: the same arm, the same launch log (tests/launchlog.py: fwd knobs / HY / argument
    metadata + integer contents, CuTe calls, driver launches), the same kernel-input contents (tests/reuse.py SNAP), bitwise the same
    packed buffers, pack map and gather index; --real: o and final state bitwise;
  - with GRAPH on: fresh -> graph capture -> replays over the group's raw lens, no plugin error (--real: bitwise vs the raw path);
  - a band whose raw lens pick two arms (H16 2890 / 2900: the nearest-cell rule) keeps both arms (two entries, spec0 in the key);
  - the per-entry raw-lens map LRU stays <= KDA_PLUGIN_BUCKET_MAPS.
loop: tests/mix_split.py's serving loop (n walk, budgets 2K / 8K, last chunks, two prefills), MODE ours (bucket) vs ours:nobucket: rebuild
  rate (fresh steps), v3 entries per namespace <= cap, plugin memory flat, errors 0; kda_b200.release availability and forward.HY growth
  are reported (growth fails nothing while release is absent); the other caches (_CALLS: MODE ours:v2, _EAGER: ours:eager, _SG: a stub
  arm under 'sota:stub+g', inplace._ZC) stay <= their cap with evictions and freed graphs.
Prints one line per check, 'BUCKET <ok>/<n>'; exit 1 on any failure."""
import argparse
import collections
import json
import os
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
# ident: MIXB_TREE = another tree (e.g. the base commit) whose plugin / package run under this file's driver
TREE = pathlib.Path(os.environ.get("MIXB_TREE") or ROOT)
sys.path.insert(0, str(TREE / "e2e"))
sys.path.insert(0, str(TREE))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402

D = 128


def front():
    """TREE's e2e / root first again (tests/reuse.py and tests/mix_split.py insert this file's tree at import)"""
    for p_ in (str(TREE), str(TREE / "e2e")):
        while p_ in sys.path:
            sys.path.remove(p_)
        sys.path.insert(0, p_)


class Res:
    def __init__(s):
        s.rows, s.bad = [], 0

    def check(s, name, ok, info=""):
        s.rows.append(dict(check=name, ok=bool(ok), info=str(info)[:400]))
        s.bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}"[:500], flush=True)


def setup(real, cache=""):
    from kda_b200 import jit
    jit.install()
    for c in cache.split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    if not real:
        from triton.runtime import driver        # Triton (pack, vLLM's ops) builds for the real GPU; the CuTe stack for the spoofed B200
        cap = tuple(torch.cuda.get_device_capability())
        driver.active.get_device_capability = lambda d=None, _c=cap: _c
        jit.spoof_b200()
    jit.install_hook("run" if real else "check")
    return jit


def vllm_like(lens, H, seed, A_shift=0.0):
    """vLLM-like tensors of one call: q / k / v strided views of one projection, beta a column slice, raw gate, A_log, dt_bias, h0 [B]"""
    T, B = sum(lens), len(lens)
    g_ = torch.Generator(device="cuda").manual_seed(1000 + seed)
    big = torch.randn(1, T, 3 * H * D + H, device="cuda", generator=g_).bfloat16()
    q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
    beta = big[..., 3 * H * D:]
    graw = torch.randn(1, T, H, D, device="cuda", generator=g_).bfloat16()
    A = torch.log(torch.linspace(1, 16, H, device="cuda")) + A_shift * seed
    dt = torch.linspace(-4, 1, H * D, device="cuda") - 0.1 * A_shift * seed
    st = 0.1 * torch.randn(B, H, D, D, device="cuda", generator=g_)
    return q, k, v, graw, beta, A, dt, st


def v3(VK, X, lens, bucket, bounded):
    q, k, v, graw, beta, A, dt, st = X
    if bounded:
        o, f = VK._ours_v3(q, k, v, graw, beta, A, dt, st, list(lens), None, VK.PAD, None, bucket=bucket)
    else:
        o, f = VK._ours_v3(q, k, v, None, beta, A, dt, st, list(lens), (graw, A, dt), VK.PAD, None, bucket=bucket)
    torch.cuda.synchronize()
    return o.clone(), f.clone(), VK.STATS.get("path")


def drop_ns(VK, kind):
    """free the v3 entries of one key kind ('b' bucket / 'r' raw): the next call of that kind is a fresh build"""
    torch.cuda.synchronize()
    for k_ in [k_ for k_, e in VK._V3.items() if e.get("ns", (None, None))[1] == kind]:
        VK._free_v3(VK._V3.pop(k_))


def entry_of(VK, lens, H, bucket):
    if bucket:
        pl, s0 = VK._bucket_of(lens, H, VK.PAD)
        return VK._V3.get((pl, s0, H, VK.PAD, VK.REUSE_V3, "b"))
    return VK._V3.get((tuple(lens), H, VK.PAD, VK.REUSE_V3))


GROUPS = [   # name, H, [raw lens ...] sharing one padded route (the first builds the bucket entry)
    ("H32 B1 8K band", 32, [[8100], [8128], [8065], [8127]]),
    ("H16 B1 2K band (route)", 16, [[2000], [2047], [1985]]),
    ("H16 B1 8K band (cp2SJ)", 16, [[8100], [8128], [8070]]),
    ("H16 B2 churn [k, 8K]", 16, [[13, 8115], [39, 8089], [60, 8070]]),
    ("H32 B2 [1K, tail]", 32, [[1000, 24], [990, 30], [1020, 64]]),
    ("H32 B17 unsplit [1] x 16 + 2K (k8dhs)", 32, [[1] * 16 + [2040], [1] * 16 + [2000]]),
]
# every group's arm is in stage/kda_b200_mixs_cache.tgz (H32 SRQH w4 / x5mnq1_w2 / k8dhs, H16 lzf5dx route / cp2SJ / rahWTME_x5mnq1_w3):
# the --real run on the box compiles nothing


def gate_dry(a):
    import reuse as RU                         # LL.install() at import; SNAP / wrap_snap / norm
    LL = RU.LL
    front()
    jit = setup(a.real, a.cache)
    import vllm_kda as VK
    from kda_b200 import arms as AR
    VK.MODE = "ours"
    S = torch.cuda.Stream()
    R = Res()
    for name, H, group in GROUPS:
        for bounded in (False, True):
            tag = f"{name} {'bounded' if bounded else 'remap'}"
            try:
                with torch.inference_mode():
                    VK.reset()
                    VK.GRAPH = False
                    v3(VK, vllm_like(group[0], H, seed=99), group[0], True, bounded)    # loads the group's generator module (SNAP wraps it)
                    VK.reset()
                    want = [(VK._bucket_of(lens, H, VK.PAD)) for lens in group]
                    R.check(f"{tag}: the group shares one padded route", len(set(want)) == 1, want[0])
                    for i, lens in enumerate(group):
                        X = vllm_like(lens, H, seed=i, A_shift=0.05 if bounded else 0.0)
                        RU.snap_forks(jit)
                        n0, m0 = len(LL.LOG), len(RU.SNAP)
                        o_b, f_b, p_b = v3(VK, X, lens, True, bounded)
                        Lb, Sb = LL.LOG[n0:], RU.SNAP[m0:]
                        eb = entry_of(VK, lens, H, True)
                        own_b = [t.clone() for t in eb["own"]] if eb else None
                        mp_b, ix_b, pd_b = eb["maps"][tuple(lens)] if eb else (None, None, None)
                        spec_b = eb["c"].spec if eb else None
                        drop_ns(VK, "r")
                        RU.snap_forks(jit)
                        n0, m0 = len(LL.LOG), len(RU.SNAP)
                        o_r, f_r, p_r = v3(VK, X, lens, False, bounded)
                        Lr, Sr = LL.LOG[n0:], RU.SNAP[m0:]
                        er = entry_of(VK, lens, H, False)
                        R.check(f"{tag} {lens[-2:]}: paths bucket {p_b} / raw {p_r}",
                                p_b == ("fresh" if i == 0 else "eager-reuse") and p_r == "fresh")
                        if eb is None or er is None:
                            R.check(f"{tag} {lens[-2:]}: both entries cached", False, (eb is None, er is None))
                            continue
                        R.check(f"{tag} {lens[-2:]}: same arm", spec_b == er["c"].spec, spec_b)
                        same_log = [RU.norm(x) for x in Lb] == [RU.norm(x) for x in Lr] and len(Lb) > 0
                        R.check(f"{tag} {lens[-2:]}: launch log bucket == raw", same_log, f"{len(Lb)} vs {len(Lr)} entries")
                        R.check(f"{tag} {lens[-2:]}: kernel-input contents bucket == raw", Sb == Sr and len(Sb) > 0, f"{len(Sb)} fwd calls")
                        R.check(f"{tag} {lens[-2:]}: pack map / gather index / padded flag bitwise",
                                torch.equal(mp_b, er["mp"]) and torch.equal(ix_b, er["idx"]) and pd_b == er["padded"])
                        R.check(f"{tag} {lens[-2:]}: packed q / k / v / z / beta bitwise",
                                all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(own_b, er["own"])))
                        if a.real:
                            R.check(f"{tag} {lens[-2:]}: o / final state bitwise bucket == raw (eager)", torch.equal(o_b, o_r) and
                                    torch.equal(f_b, f_r))
                    eb = entry_of(VK, group[0], H, True)
                    R.check(f"{tag}: raw-lens maps per entry <= {VK.BUCKET_MAPS}", eb is not None and len(eb["maps"]) <= VK.BUCKET_MAPS,
                            len(eb["maps"]) if eb else None)
                    # graph path over the group: fresh, capture, replays; outputs vs the raw path (--real)
                    VK.reset()
                    VK.GRAPH = True
                    paths, outs = [], []
                    e0 = len(VK.STATS["errors"])
                    for i, lens in enumerate(group + group[:1]):
                        X = vllm_like(lens, H, seed=10 + i, A_shift=0.05 if bounded else 0.0)
                        o, f, p = v3(VK, X, lens, True, bounded)
                        paths.append(p)
                        if a.real:
                            drop_ns(VK, "r")
                            o2, f2, _ = v3(VK, X, lens, False, bounded)
                            outs.append(torch.equal(o, o2) and torch.equal(f, f2))
                    errs = VK.STATS["errors"][e0:]
                    R.check(f"{tag}: graph path over the group", paths[0] == "fresh" and all(p == "graph" for p in paths[1:]) and not errs,
                            f"{paths} {errs[:1]}")
                    if a.real:
                        R.check(f"{tag}: graph replays bitwise == raw-key fresh calls", all(outs), outs)
                VK.reset()
                for F in jit.loaded_forks():
                    AR.reset_row(F)
            except Exception as ex:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                R.check(f"{tag}: ran", False, f"{type(ex).__name__}: {ex}")
    # a 64-band whose raw lens pick two arms (nearest measured cell by RAW length): both arms kept, as the raw path picks them
    try:
        with torch.inference_mode():
            VK.reset()
            VK.GRAPH = False
            specs = {}
            for lens in ([2890], [2900]):
                X = vllm_like(lens, 16, seed=3)
                v3(VK, X, lens, True, False)
                eb = entry_of(VK, lens, 16, True)
                drop_ns(VK, "r")
                v3(VK, X, lens, False, False)
                er = entry_of(VK, lens, 16, False)
                specs[lens[0]] = (eb["c"].spec, er["c"].spec, VK._bucket_of(lens, 16, VK.PAD))
            ok = all(b == r for b, r, _ in specs.values()) and specs[2890][0] != specs[2900][0] and \
                specs[2890][2][0] == specs[2900][2][0]
            R.check("H16 band 2944 (2890 / 2900): two arms kept, each = the raw path's (spec0 in the key)", ok, specs)
            VK.reset()
    except Exception as ex:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        R.check("band with two arms: ran", False, f"{type(ex).__name__}: {ex}")
    if a.out:
        json.dump(R.rows, open(a.out, "w"), indent=1)
    print(f"BUCKET {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    return R.bad


# ------------------------------------------------------------------------------------------------------------------- loop + caches
def serve(VK, jit, MS, steps, H, budgets, mode, seed, layers=3, nmax=64, two=0.1, last=0.15):
    """tests/mix_split.py serve() with the plugin MODE `mode`: per step the first layer's path (fresh = a rebuild), v3 entries per
    namespace, allocated / forward.HY memory, host time"""
    import random
    VK.reset()
    VK.MODE = mode
    rng = random.Random(seed)
    n, rows = nmax // 2, []
    for s in range(steps):
        n = max(0, min(nmax, n + rng.randint(-3, 3)))
        bud = budgets[(s // 50) % len(budgets)]
        N = bud - n if rng.random() > last else rng.randint(64, bud - n)
        lens = [1] * n + ([N] if rng.random() > two else [N // 2, N - N // 2])
        x = MS.inputs(lens, H, seed=s, dev="cuda")
        t0 = time.perf_counter()
        paths = []
        f0 = sum(v for k, v in VK.STATS.items() if k.startswith("fresh_"))
        with torch.inference_mode():
            for _ in range(layers):
                MS.call(VK, x, x[7])
                paths.append(VK.STATS.get("path"))
        host = (time.perf_counter() - t0) * 1e6
        fresh = sum(v for k, v in VK.STATS.items() if k.startswith("fresh_")) - f0
        del x
        torch.cuda.synchronize()
        hyb = MS.hy_bytes(jit)
        per_ns = collections.Counter(e.get("ns") for e in VK._V3.values())
        rows.append(dict(step=s, n=n, fresh=fresh, v3=len(VK._V3), v3_ns_max=max(per_ns.values()) if per_ns else 0,
                         alloc=torch.cuda.memory_allocated(), hy=hyb, own=torch.cuda.memory_allocated() - hyb, host_us=host, paths=paths))
    return rows


def stub_sota():
    """a graph-capturable stand-in for e2e/ops._Sota (the _SG cache check needs no SOTA kernel): out = q, final state = h0"""
    class Stub:
        def __init__(self, arm, q, k, v, g, beta, A, dt, st, lens, gate):
            self.q, self.st0 = q, st
            self.out = torch.empty_like(q)
            self.a = type("A", (), {})()
            self.a.st = torch.empty_like(st)

        def __call__(self):
            self.out.copy_(self.q)
            self.a.st.copy_(self.st0)
    return Stub


def gate_loop(a):
    import mix_split as MS
    jit = setup(False, a.cache)
    import vllm_kda as VK
    import inplace as IP
    import kda_b200
    VK.install()
    R = Res()
    has_rel = callable(getattr(kda_b200, "release", None))
    print(f"   kda_b200.release available: {has_rel} (absent: forward.HY growth below is expected, the peer's u3 fix; it fails nothing)",
          flush=True)
    out = dict(release=has_rel)
    for H in (16, 32):
        res = {}
        for mode in ("ours", "ours:nobucket"):
            hb = MS.hy_sizes(jit)
            rows = serve(VK, jit, MS, a.steps, H, [2048, 8192], mode, seed=H)
            hy = {kk: MS.hy_sizes(jit)[kk] - hb[kk] for kk in hb}
            fr = sum(r["fresh"] > 0 for r in rows) / len(rows)
            warm = rows[len(rows) // 5:]
            al = [r["own"] for r in warm]
            q1, q4 = max(al[:len(al) // 4]), max(al[-len(al) // 4:])
            fresh_h = [r["host_us"] for r in rows if r["fresh"]]
            rep_h = [r["host_us"] for r in rows if not r["fresh"]]
            res[mode] = dict(rebuild_rate=fr, ns_max=max(r["v3_ns_max"] for r in rows), q1=q1, q4=q4, hy=hy,
                             hy0=warm[0]["hy"], hy1=rows[-1]["hy"], host_fresh=statistics.median(fresh_h) if fresh_h else None,
                             host_replay=statistics.median(rep_h) if rep_h else None, saved=VK.STATS.get("bucket_saved", 0),
                             churn=VK.STATS.get("split_churn", 0), below=VK.STATS.get("split_below_nmin", 0),
                             errors=list(VK.STATS["errors"]))
            print(f"   H{H} {mode}: rebuild steps {fr:.3f}, v3 per namespace max {res[mode]['ns_max']}, plugin memory q1 {q1 / 2**20:.0f} -> "
                  f"q4 {q4 / 2**20:.0f} MiB, forward.HY {res[mode]['hy0'] / 2**20:.0f} -> {res[mode]['hy1'] / 2**20:.0f} MiB (+entries {hy}), "
                  f"host/step fresh {res[mode]['host_fresh']} replay {res[mode]['host_replay']} us, bucket_saved {res[mode]['saved']}, "
                  f"split churn / below-n_min {res[mode]['churn']} / {res[mode]['below']}", flush=True)
            VK.STATS["errors"].clear()
            for k_ in ("bucket_saved", "split_churn", "split_below_nmin", "v3_evicted"):
                VK.STATS[k_] = 0
        b, r = res["ours"], res["ours:nobucket"]
        out[f"H{H}"] = res
        R.check(f"H{H}: bucketed rebuild rate {b['rebuild_rate']:.3f} <= 0.5 x raw {r['rebuild_rate']:.3f} (model 0.17 vs 0.59-0.64)",
                b["rebuild_rate"] <= 0.5 * r["rebuild_rate"])
        for mode in res:
            x = res[mode]
            R.check(f"H{H} {mode}: v3 entries per namespace <= {VK.V3_CAP} on every step", x["ns_max"] <= VK.V3_CAP, x["ns_max"])
            R.check(f"H{H} {mode}: plugin memory (allocated - forward.HY) flat: q4 {x['q4'] / 2**20:.0f} <= 1.1 q1 {x['q1'] / 2**20:.0f} MiB + 64",
                    x["q4"] <= x["q1"] * 1.10 + 64 * 2**20)
            R.check(f"H{H} {mode}: plugin errors 0", not x["errors"], x["errors"][:2])
        if has_rel:
            R.check(f"H{H}: with kda_b200.release, forward.HY 'fast' entries bounded (<= 4 x cap per mode)",
                    all(x["hy"].get("fast", 0) <= 4 * VK.V3_CAP * 2 for x in res.values()), {m: x["hy"] for m, x in res.items()})
    # the other caches: _CALLS (v2), _EAGER, _SG (stub arm), inplace._ZC -- cap 3, 7 shapes, twice (capture on the second sight)
    cap0 = (VK.CACHE_CAP, IP.CAP)
    VK.CACHE_CAP, IP.CAP = 3, 3
    shapes = [[1024], [2048], [3072], [4096], [1024, 1024], [2048, 1024], [8192]]
    try:
        import ops
        sota0 = ops._Sota
        ops._Sota = stub_sota()
        for mode, d, cnt in (("ours:v2", VK._CALLS, "cache_evicted"), ("ours:eager", VK._EAGER, "cache_evicted"),
                             ("sota:stub+g", VK._SG, "cache_evicted")):
            VK.reset()
            VK.MODE = mode
            VK.STATS[cnt] = 0
            e0 = len(VK.STATS["errors"])
            mx = 0
            with torch.inference_mode():
                for rep in range(2):
                    for lens in shapes:
                        x = MS.inputs(lens, 32, seed=len(lens) + rep, dev="cuda")
                        MS.call(VK, x, x[7])
                        mx = max(mx, len(d))
            torch.cuda.synchronize()
            errs = VK.STATS["errors"][e0:]
            R.check(f"cache {mode}: <= 3 entries, evictions {VK.STATS.get(cnt, 0)} > 0, errors 0", mx <= 3 and VK.STATS.get(cnt, 0) > 0
                    and not errs, f"max {mx} {errs[:1]}")
        ops._Sota = sota0
        # inplace._ZC (the in-place path's per-shape objects): spoofed flow, vLLM-like dense q / k / v
        VK.reset()
        IP.STATS["zc_evicted"] = 0
        mx = 0
        with torch.inference_mode():
            for rep in range(2):
                for lens in ([2048], [4096], [8192], [1024] * 8, [2048, 2048], [1024, 1024], [16384]):
                    T = sum(lens)
                    q, k, v = (torch.randn(1, T, 32, D, device="cuda").bfloat16() for _ in range(3))
                    g1 = torch.randn(1, T, 32, D, device="cuda").bfloat16()
                    beta = torch.randn(1, T, 32, device="cuda").bfloat16()
                    st = torch.zeros(len(lens), 32, D, D, device="cuda")
                    A, dt = torch.zeros(32, device="cuda"), torch.zeros(32 * D, device="cuda")
                    IP.call(q, k, v, None, (g1, A, dt), beta, A, dt, st, lens)
                    mx = max(mx, len(IP._ZC))
        torch.cuda.synchronize()
        R.check(f"cache inplace._ZC: <= 3 entries, evictions {IP.STATS.get('zc_evicted', 0)} > 0, errors 0",
                mx <= 3 and IP.STATS.get("zc_evicted", 0) > 0 and not IP.STATS["errors"], f"max {mx} {IP.STATS['errors'][:1]}")
    except Exception as ex:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        R.check("other caches: ran", False, f"{type(ex).__name__}: {ex}")
    VK.CACHE_CAP, IP.CAP = cap0
    VK.reset()
    if a.out:
        json.dump(dict(checks=R.rows, runs=out), open(a.out, "w"), default=str)
    print(f"BUCKET {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    return R.bad


# ------------------------------------------------------------------------------------------------------- n = 0 diagnosis + bench
def williams(n):
    """a carry-over balanced order design for n (even) modes: every mode follows every other mode equally often across the n rows"""
    base = [0]
    lo, hi = 1, n - 1
    for i in range(1, n):
        base.append(lo if i % 2 else hi)
        lo, hi = (lo + 1, hi) if i % 2 else (lo, hi - 1)
    rows = [[(b + r) % n for b in base] for r in range(n)]
    if n % 2:
        rows += [r[::-1] for r in rows]
    return rows


def set_mode(VK, m):
    """'ours[min]': MODE ours under the old split rule (always split); else the MODE itself (rule 'fit')"""
    if m.endswith("[min]"):
        VK.MODE, VK.SPLIT_RULE = m[:-5], "min"
    else:
        VK.MODE, VK.SPLIT_RULE = m, "fit"


def gate_host(a):
    """item 2 of the b200r6 review: at n = 0 'ours' and 'ours:nosplit' run the same code (B = 1: no split bookkeeping) -- host time per
    call of each, back to back; and the mixs bench's order (vllm, ours, nosplit / reversed): ours follows vllm in rounds 0, 2, 4"""
    import mix_split as MS
    setup(False, a.cache)
    import vllm_kda as VK
    VK.install()
    R = Res()
    rows = []
    for cell in a.cells.split(","):
        H, N, n = (int(z) for z in cell.split(":"))
        lens = [1] * n + [N]
        x = MS.inputs(lens, H, seed=n + N)
        VK.reset()
        host = {m: [] for m in ("ours", "ours:nosplit")}
        with torch.inference_mode():
            for m in host:
                VK.MODE = m
                for _ in range(3):
                    MS.call(VK, x, x[7])
            torch.cuda.synchronize()
            for r in range(10):
                for m in (list(host) if r % 2 == 0 else list(host)[::-1]):
                    VK.MODE = m
                    for _ in range(20):
                        t0 = time.perf_counter()
                        MS.call(VK, x, x[7])
                        host[m].append((time.perf_counter() - t0) * 1e6)
                    torch.cuda.synchronize()
        md = {m: statistics.median(v) for m, v in host.items()}
        rec = dict(H=H, N=N, n=n, host_us=md, split_calls=VK.STATS.get("split_calls", 0))
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        if n == 0:
            R.check(f"H{H} N{N} n=0: host per call ours {md['ours']:.1f} vs ours:nosplit {md['ours:nosplit']:.1f} us (same code: within "
                    f"10 % + 5 us)", abs(md["ours"] - md["ours:nosplit"]) <= 0.10 * md["ours:nosplit"] + 5.0)
    order = [["vllm", "ours", "ours:nosplit"] if r % 2 == 0 else ["ours:nosplit", "ours", "vllm"] for r in range(5)]
    after_vllm = sum(1 for o in order if o[o.index("ours") - 1] == "vllm" and o.index("ours") > 0)
    print(f"   mixs bench order (tests/mix_split.py bench, 5 rounds): ours follows vllm in {after_vllm} of 5 rounds (its median is one of "
          f"those), ours:nosplit never does", flush=True)
    R.check("diagnosis: the mixs bench's alternation puts ours right after vllm's ~1 ms op in 3 of 5 rounds (median = a post-vllm "
            "round), nosplit in none", after_vllm == 3)
    if a.out:
        json.dump(dict(checks=R.rows, rows=rows), open(a.out, "w"))
    print(f"BUCKET {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    return R.bad


def gate_bench(a):
    """B200: one mixed call [1] * n + [N] per cell; modes in a carry-over balanced order (Williams rows, repeated), a pause after each
    mode's block; per mode the median of its blocks and per predecessor; µs per call (CUDA events around --reps back-to-back calls)"""
    import mix_split as MS
    setup(not a.dry, a.cache)
    import vllm_kda as VK
    VK.install()
    modes = a.modes.split(",")
    design = williams(len(modes))
    res = []
    for cell in a.cells.split(","):
        H, N, n = (int(z) for z in cell.split(":"))
        lens = [1] * n + [N]
        x = MS.inputs(lens, H, seed=n + N)
        VK.reset()
        tm = {m: [] for m in modes}
        pred = {m: collections.defaultdict(list) for m in modes}
        try:
            with torch.inference_mode():
                for m in modes:
                    set_mode(VK, m)
                    for _ in range(3 + (VK.SPLIT_STABLE if m == "ours" else 0)):   # fresh, capture, replay (+ past the stability window)
                        MS.call(VK, x, x[7])
                torch.cuda.synchronize()
                prev = None
                for r in range(a.rounds):
                    for i in design[r % len(design)]:
                        m = modes[i]
                        set_mode(VK, m)
                        time.sleep(a.gap)
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        for _ in range(a.reps):
                            MS.call(VK, x, x[7])
                        e1.record()
                        torch.cuda.synchronize()
                        us = e0.elapsed_time(e1) * 1e3 / a.reps
                        tm[m].append(us)
                        pred[m][prev].append(us)
                        prev = m
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            res.append(dict(H=H, N=N, n=n, error=f"{type(e).__name__}: {e}"[:300]))
            continue
        rec = dict(H=H, N=N, n=n, **{f"us_{m}": round(statistics.median(v), 1) for m, v in tm.items()},
                   by_pred={m: {str(p): round(statistics.median(v), 1) for p, v in d.items()} for m, d in pred.items()},
                   split_calls=VK.STATS.get("split_calls", 0), below_nmin=VK.STATS.get("split_below_nmin", 0), errors=VK.STATS["errors"][-2:])
        for m in modes:
            if m != "ours:nosplit" and "ours:nosplit" in tm:
                rec[f"ratio_{m}_nosplit"] = round(statistics.median(tm[m]) / statistics.median(tm["ours:nosplit"]), 3)
        print(json.dumps(rec), flush=True)
        res.append(rec)
    if a.out:
        with open(a.out, "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    return sum("error" in r for r in res)


IDENT = [   # H, lens: fixed-shape plugin calls through VK.patched (MODE ours), each 3 x (fresh, graph capture, replay)
    (32, [8192]), (32, [8100]), (16, [2048]), (16, [8192]), (16, [2000]), (32, [1000, 24]), (32, [1] * 16 + [2048]), (16, [1] * 8 + [8128]),
]


def gate_ident(a):
    """launch-log identity: the plugin's fixed-shape calls on the tree MIXB_TREE (default this one) -> a normalised dump (launch log +
    kernel-input contents + paths per call); --cmp compares two dumps entry by entry"""
    if a.cmp:
        A, B = (json.load(open(p)) for p in a.cmp.split(","))
        R = Res()
        for (ka, va), (kb, vb) in zip(A.items(), B.items()):
            R.check(f"ident {ka}: launch log / kernel inputs / paths identical", ka == kb and va == vb,
                    "" if va == vb else f"{len(va['log'])} vs {len(vb['log'])} log entries, paths {va['paths']} vs {vb['paths']}")
        R.check("ident: same call list", list(A) == list(B), f"{len(A)} vs {len(B)}")
        print(f"BUCKET {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
        return R.bad
    import vllm_kda as VK                     # TREE's plugin; vLLM's KDA ops imported BEFORE launchlog replaces ctypes.CDLL with a function
    VK.install()                              # (vllm/_aiter_ops.py evaluates `ctypes.CDLL | None` at import: TypeError under launchlog)
    from vllm.models.kimi_k3.nvidia.ops.third_party import kda as _KO  # noqa: F401  the split's op module
    import reuse as RU
    LL = RU.LL
    front()
    jit = setup(False, a.cache)
    import mix_split as MS
    VK.MODE = "ours"
    print(f"tree {TREE}: bucket {getattr(VK, 'BUCKET', None)} split_rule {getattr(VK, 'SPLIT_RULE', None)}", flush=True)
    dump = {}
    for H, lens in IDENT:
        x = MS.inputs(lens, H, seed=len(lens) + H)
        VK.reset()
        with torch.inference_mode():
            MS.call(VK, x, x[7].clone())                 # loads the generator module, then SNAP wraps it
            VK.reset()
            RU.snap_forks(jit)
            n0, m0 = len(LL.LOG), len(RU.SNAP)
            paths = []
            for _ in range(3):
                MS.call(VK, x, x[7].clone())
                paths.append(VK.STATS.get("path"))
            torch.cuda.synchronize()
        dump[f"H{H} {lens if len(lens) < 4 else str(len(lens)) + ' seqs ' + str(lens[-1])}"] = dict(
            log=[RU.norm(e) for e in LL.LOG[n0:]], snap=RU.SNAP[m0:], paths=paths)
        print(f"   H{H} {lens[-2:]}: {len(LL.LOG) - n0} log entries, {len(RU.SNAP) - m0} fwd calls, paths {paths}", flush=True)
    json.dump(dump, open(a.out, "w"), default=str)
    print(f"IDENT dumped {len(dump)} calls -> {a.out}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("dry", "loop", "host", "bench", "ident"))
    ap.add_argument("--cmp", default="", help="ident: two dumps a.json,b.json to compare")
    ap.add_argument("--out", default=None)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--dry", action="store_true", help="bench: spoofed flow (any GPU)")
    ap.add_argument("--cache", default="")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--cells", default="32:8192:0,32:2048:0,16:8192:0,16:2048:0,16:2048:16")
    ap.add_argument("--modes", default="vllm,ours,ours[min],ours:nosplit")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--gap", type=float, default=0.05)
    a = ap.parse_args()
    bad = {"dry": gate_dry, "loop": gate_loop, "host": gate_host, "bench": gate_bench, "ident": gate_ident}[a.what](a)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
