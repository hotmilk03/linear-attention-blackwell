"""HY lifetime gate (kda_b200/hylife.py, ksc/plan/unify/HY_LIFETIME.md): ownership, release, the KDA_HY_CACHE cap.

  CUTE_DSL_ARCH=sm_100a python tests/test_hy_lifetime.py [--out res.json]     dry: RTX 5090, spoofed B200 (jit.install_hook('check'))

The CuTe kernel is replaced by a probe that adds 1.0 to the last fp32 word of the hybrid workspace it is given (the expt argument; the
buffer's last row is slack), so a captured graph really writes into the workspace it was captured with.  Checks:
  O  ownership: a call's plan keeps its hybrid workspace when HY drops it; control: without the plan's keep the same drop frees the
     workspace of a live call (the pre-HY-lifetime hazard: HY was the only owner)
  R  release(c) frees only unshared entries: two calls of one (arm, shape) share an entry -> releasing one keeps it, releasing both drops
     it; per-call entries (ptr / fast) go with the release; idempotent; c() after release registers again; memory goes when the calls go
  G  a live call's CUDA graph: after other calls are released, dropped and evicted by a cap of 2 (+ fresh allocations on the stream), the
     workspace block is still allocated (memory snapshot), replays still write into it, the entry is still in HY
  C  the cap evicts only unreferenced entries, least recently used first; cap <= 0 never evicts; KDA_HY_CACHE parsing
  W  worlds: cp (CPCall.plan), ph (PHCall.mp.plan), pad (ws), cph on persistent_cph's HY (lay['plan']): registered + released
  E  no bookkeeping error; wrapper overhead per eager fast-path call (informational)
Prints one line per check and 'HYLIFE <ok>/<n>'; exit 1 on any failure."""
import argparse
import gc
import json
import os
import pathlib
import sys
import time
import weakref

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

H16 = "route:lzf5dx_rahWTME_x5rnq1_w4"       # the routed H16 2K arm (RAH WS v2 hybrid, lz) on persistent


class Res:
    def __init__(s):
        s.rows, s.bad = [], 0

    def check(s, name, ok, info=""):
        s.rows.append(dict(check=name, ok=bool(ok), info=str(info)[:300]))
        s.bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}"[:400], flush=True)


PROBE = {"n": 0}


def probe_hook(F):
    """after install_hook('check'): every compiled kernel of F becomes a probe (expt += 1 at its last word, on the current stream)"""
    inner = F.build_and_load_cute_dsl_kernel

    def hook(*a, **k):
        inner(*a, **k)

        def probe(*args):
            x = args[20] if len(args) > 20 else None
            if isinstance(x, torch.Tensor) and x.dtype == torch.float32 and x.dim() == 2 and x.shape[1] == 160 and x.shape[0] > 1:
                x.view(-1)[-1:].add_(1.0)
                PROBE["n"] += 1
        return probe
    F.build_and_load_cute_dsl_kernel = hook


def call(kda_b200, spec, H, T, seed=0):
    import inputs as IN
    q, k, v, g, beta, A, dt, cu = IN.make([T], H, seed=seed)
    st = IN.make_state(1, H, "fp32", seed=100 + seed).contiguous()
    c = kda_b200.make_call(q, k, v, g, beta, A, dt, initial_state=st, spec=spec)
    return c


def mine(F, c):
    """(owner record, its shared ckeys) of call c in F's registry.  The owner token is NOT returned: a test that holds it keeps the
    call's workspaces alive (that is the keep), so the 'freed' checks would fail on the test's own reference"""
    from kda_b200 import api, hylife
    L = hylife.life(F)
    for p in api._hy_plans(c):
        oid = L["byid"].get(id(p[8]))
        r = L["own"].get(oid) if oid is not None else None
        if r is not None and r["ref"]() is p[8]:
            return r, set(r["shared"])
    return None, set()


def clean(F):
    """drop F's unreferenced managed entries (a clean slate for count checks); returns the eviction counter after"""
    from kda_b200 import hylife
    L = hylife.life(F)
    hylife._sweep(F, L)
    for ck in list(L["lru"]):
        if not L["users"].get(ck):
            hylife._drop(F, L, ck)
    return L["evicted"]


def buf_of(F, ck):
    from kda_b200 import hylife
    return hylife._buf_of(F.HY["bufs"].get(ck))


def block_state(ptr):
    """the caching allocator's state of the block that starts at ptr (None: not found)"""
    for seg in torch.cuda.memory_snapshot():
        a = seg["address"]
        for b in seg["blocks"]:
            if a == ptr:
                return b["state"]
            a += b["size"]
    return None


def test_ownership(R, kda_b200, F):
    from kda_b200 import hylife
    c = call(kda_b200, H16, 16, 2048, 1)
    c()
    torch.cuda.synchronize()
    rec, cks = mine(F, c)
    R.check("O call registered with one shared entry", rec is not None and len(cks) == 1, f"{len(cks)} entries")
    ck = next(iter(cks))
    wb = weakref.ref(buf_of(F, ck))
    # a naive LRU: HY drops every reference it has to the entry (bufs ckey / bkey, fast, last)
    L = hylife.life(F)
    bk = L["lru"].get(ck)
    for d, k in [("bufs", ck), ("bufs", bk)] + [("fast", k) for (dn, k) in rec["per"] if dn == "fast"]:
        F.HY[d].pop(k, None)
    F.HY["last"] = None
    gc.collect()
    R.check("O the plan keeps its workspace when HY drops it (live call)", wb() is not None and block_state(wb().data_ptr()) == "active_allocated",
            block_state(wb().data_ptr()) if wb() is not None else "freed")
    # control: the same drop without the plan's keep = the pre-HY-lifetime ownership (HY was the only owner)
    c0 = call(kda_b200, H16, 16, 2112, 2)
    c0()
    torch.cuda.synchronize()
    rec0, cks0 = mine(F, c0)
    ck0 = next(iter(cks0))
    wb0 = weakref.ref(buf_of(F, ck0))
    bk0 = L["lru"].get(ck0)
    for d, k in [("bufs", ck0), ("bufs", bk0)] + [("fast", k) for (dn, k) in rec0["per"] if dn == "fast"]:
        F.HY[d].pop(k, None)
    F.HY["last"] = None
    from kda_b200 import api
    del api._hy_plans(c0)[0][8]._kda_hy_keep
    gc.collect()
    R.check("O control: without the keep, dropping HY's references frees a live call's workspace (the hazard a naive LRU had)",
            wb0() is None, "freed" if wb0() is None else "alive")
    kda_b200.release(c), kda_b200.release(c0)
    del c, c0
    gc.collect()
    R.check("O workspace freed once the call is gone", wb() is None)


def test_release(R, kda_b200, F):
    from kda_b200 import hylife
    L = hylife.life(F)
    a1, a2, b = call(kda_b200, H16, 16, 4096, 3), call(kda_b200, H16, 16, 4096, 4), call(kda_b200, H16, 16, 6144, 5)
    for c in (a1, a2, b):
        c()
    del c                                     # the loop variable would keep b (and so its workspaces) alive
    torch.cuda.synchronize()
    r1, k1 = mine(F, a1)
    r2, k2 = mine(F, a2)
    rb, kb = mine(F, b)
    R.check("R same (arm, shape) -> one shared entry, two users; other shape -> its own", k1 == k2 and len(k1) == 1 and not (k1 & kb)
            and len(L["users"][next(iter(k1))]) == 2, f"{len(k1)} / {len(kb)}")
    cka, ckb = next(iter(k1)), next(iter(kb))
    wa, wbb = weakref.ref(buf_of(F, cka)), weakref.ref(buf_of(F, ckb))
    per1 = set(r1["per"])
    n = kda_b200.release(a1)
    R.check("R release(a1): shared entry kept (a2 live), nothing dropped", n == 0 and cka in F.HY["bufs"], n)
    R.check("R release(a1): its per-call entries (ptr / fast) left HY, a2's stayed",
            all(k not in F.HY[d] for d, k in per1) and all(k in F.HY[d] for d, k in r2["per"]), f"{len(per1)} per-call keys")
    R.check("R release(a1) again: no-op", kda_b200.release(a1) == 0)
    n = kda_b200.release(a2)
    R.check("R release(a2): the now unshared entry is dropped from HY", n == 1 and cka not in F.HY["bufs"] and cka not in L["lru"], n)
    R.check("R released entries' memory stays while the calls live", wa() is not None and block_state(wa().data_ptr()) == "active_allocated")
    n = kda_b200.release(b)
    R.check("R release(b): its entry dropped", n == 1 and ckb not in F.HY["bufs"], n)
    b()                                       # eager again after release: rebuilt, registered again
    torch.cuda.synchronize()
    rb2, kb2 = mine(F, b)
    R.check("R b() after release registers again (same key back in HY)", rb2 is not None and kb2 == {ckb} and ckb in F.HY["bufs"])
    kda_b200.release(b)
    del a1, a2, b
    gc.collect()
    R.check("R memory goes when the released calls go", wa() is None and wbb() is None,
            dict(a_alive=wa() is not None, b_alive=wbb() is not None))
    st = hylife.stats(F)
    R.check("R no orphan owners / per-call keys of dead calls after a sweep", st["owners"] == len(L["own"]) and
            all(L["own"].get(o) is not None for o in L["pk"].values()), st)


def test_graph(R, kda_b200, F, S):
    from kda_b200 import hylife
    L = hylife.life(F)
    cap0 = L["cap"]
    ev0 = clean(F)
    hylife.set_cap(F, 2)
    cl = call(kda_b200, H16, 16, 8192, 6)
    cl()
    torch.cuda.synchronize()
    rl, kl = mine(F, cl)
    ckl = next(iter(kl))
    b = buf_of(F, ckl)
    wb, ptr = weakref.ref(b), b.data_ptr()
    del b
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=S):
        cl()
    torch.cuda.synchronize()
    v0 = float(wb().view(-1)[-1])
    gr.replay()
    torch.cuda.synchronize()
    v1 = float(wb().view(-1)[-1])
    R.check("G the captured graph writes into the live call's workspace", v1 == v0 + 1.0, f"{v0} -> {v1}")
    churn, wd = [], []
    for i, T in enumerate((2176, 2240, 2304, 2368, 2432, 2496, 2560, 2624, 2688, 2752)):
        c = call(kda_b200, H16, 16, T, 10 + i)
        c()
        torch.cuda.synchronize()
        kc = mine(F, c)[1]
        wd.append(weakref.ref(buf_of(F, next(iter(kc)))))
        if i % 2:
            kda_b200.release(c)
        del c                                 # even i: dropped without release -> unreferenced -> the cap evicts it
        gc.collect()
    junk = [torch.full((int(x), 160), 7.0, device="cuda") for x in (2000, 4000, 8000, 16000, 32000) for _ in range(3)]
    torch.cuda.synchronize()
    st = hylife.stats(F)
    R.check("G other calls were released / evicted (cap 2): <= 2 managed entries, the live one kept, released ones freed, at most one "
            "dead one still cached", st["managed"] <= 2 and ckl in F.HY["bufs"] and L["evicted"] - ev0 >= 4
            and all(wd[i]() is None for i in range(1, 10, 2)) and sum(w() is not None for w in wd) <= 1,
            dict(st, evicted_here=L["evicted"] - ev0, alive=[i for i, w in enumerate(wd) if w() is not None]))
    R.check("G the live call's workspace block is still allocated", wb() is not None and block_state(ptr) == "active_allocated",
            block_state(ptr))
    gr.replay()
    torch.cuda.synchronize()
    v2 = float(wb().view(-1)[-1])
    R.check("G replay after the churn still writes into it; fresh allocations untouched", v2 == v1 + 1.0 and
            all(bool((j == 7.0).all()) for j in junk), f"{v1} -> {v2}")
    del gr, junk
    kda_b200.release(cl)
    del cl
    gc.collect()
    R.check("G its workspace goes with the call (and its graph)", wb() is None)
    hylife.set_cap(F, cap0)


def test_cap(R, kda_b200, F):
    from kda_b200 import hylife
    L = hylife.life(F)
    cap0 = L["cap"]
    ev0 = clean(F)                            # baseline after dropping leftovers of the earlier tests
    hylife.set_cap(F, 2)
    cs = [call(kda_b200, H16, 16, T, 30 + i) for i, T in enumerate((2816, 2880, 2944, 3008))]
    keys = []
    for c in cs:
        c()
        torch.cuda.synchronize()
        keys.append(next(iter(mine(F, c)[1])))
    R.check("C 4 live calls > cap 2: nothing evicted (all referenced)", L["evicted"] == ev0 and all(k in F.HY["bufs"] for k in keys),
            L["evicted"] - ev0)
    del cs[1], cs[0]                          # keys[0], keys[1] unreferenced (least recently used first)
    gc.collect()
    c = call(kda_b200, H16, 16, 3072, 40)
    c()
    torch.cuda.synchronize()
    k5 = next(iter(mine(F, c)[1]))
    R.check("C next registration evicts exactly the unreferenced ones", keys[0] not in F.HY["bufs"] and keys[1] not in F.HY["bufs"]
            and all(k in F.HY["bufs"] for k in keys[2:] + [k5]) and L["evicted"] - ev0 == 2, L["evicted"] - ev0)
    del c
    gc.collect()                              # k5 unreferenced, most recent; keys[2], keys[3] referenced
    hylife.set_cap(F, 2)
    R.check("C set_cap: drops the unreferenced entry, keeps the referenced ones", k5 not in F.HY["bufs"]
            and all(k in F.HY["bufs"] for k in keys[2:]), hylife.stats(F))
    hylife.set_cap(F, 0)
    del cs
    gc.collect()
    c = call(kda_b200, H16, 16, 3136, 41)
    c()
    torch.cuda.synchronize()
    R.check("C cap 0 (unbounded): unreferenced entries stay", all(k in F.HY["bufs"] for k in keys[2:]), hylife.stats(F))
    kda_b200.release(c)
    del c
    old = os.environ.get(hylife.ENV)
    try:
        got = []
        for v in ("", "0", "-1", "40"):
            os.environ[hylife.ENV] = v
            got.append(hylife.cap_from_env())
        os.environ[hylife.ENV] = "x"
        try:
            hylife.cap_from_env()
            bad = False
        except ValueError:
            bad = True
    finally:
        if old is None:
            os.environ.pop(hylife.ENV, None)
        else:
            os.environ[hylife.ENV] = old
    R.check("C KDA_HY_CACHE: unset -> default, 0 / -1 unbounded, 40, junk -> ValueError",
            got == [hylife.CAP_DEFAULT, 0, -1, 40] and bad, got)
    hylife.set_cap(F, cap0)
    n = 0
    for ck in list(L["lru"]):                 # leave the generator clean for the next tests
        if not L["users"].get(ck):
            n += hylife._drop(F, L, ck)


def test_worlds(R, kda_b200, AR, jit):
    from kda_b200 import api, hylife
    cells = [("cp", 16, 8192, AR.route_of(16, 8192)), ("ph", 4, 8192, AR.route_of(4, 8192)), ("pad", 4, 32768, "pad:x4mq1_w2"),
             ("cph", 4, 2048, next(c.get("spec_cph") or c["spec"] for c in AR.ROUTES if (c["H"], c["T"]) == (4, 2048)))]   # int: H4 2K
    # routes to PH + cpx since 0ac31db; the cph world (persistent_cph's HY) is the cell's old arm, spec_cph
    for w, H, T, spec in cells:
        try:
            c = call(kda_b200, spec, H, T, 50)
            F = c.F
            c()
            torch.cuda.synchronize()
            r, ks = mine(F, c)
            L = hylife.life(F)
            ws = [weakref.ref(buf_of(F, k)) for k in ks if buf_of(F, k) is not None]
            ok_reg = r is not None and len(ks) >= 1 and all(L["users"].get(k) for k in ks) and len(api._hy_plans(c)) == 1
            n = kda_b200.release(c)
            gone = all(k not in F.HY["bufs"] for k in ks)
            alive = all(x() is not None for x in ws)
            del c
            gc.collect()
            freed = all(x() is None for x in ws)
            R.check(f"W {w} {spec} on {F.__name__.split('.')[-2]}: registered {len(ks)}, release dropped {n}, memory kept while "
                    f"the call lives, freed after", ok_reg and n == len(ks) and gone and alive and freed,
                    dict(reg=ok_reg, n=n, gone=gone, alive=alive, freed=freed))
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            R.check(f"W {w} {spec} ran", False, f"{type(ex).__name__}: {ex}")


def test_overhead(R, kda_b200, F):
    """eager fast-path calls of one RouteCall, with and without the wrapper (informational: the gate is no error)"""
    from kda_b200 import hylife
    c = call(kda_b200, H16, 16, 2048, 60)
    c()
    torch.cuda.synchronize()
    wrapped = F._launch_forward
    res = {}
    for tag in ("wrapped", "orig", "wrapped2"):
        F._launch_forward = wrapped if tag != "orig" else wrapped.__wrapped__
        for _ in range(20):
            c()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            c()
        torch.cuda.synchronize()
        res[tag] = (time.perf_counter() - t0) / 200 * 1e6
    F._launch_forward = wrapped
    kda_b200.release(c)
    st = {k: v for k, v in kda_b200.api.hy_stats().items()}
    R.check("E no bookkeeping errors in either generator", all(not (s or {}).get("errors") for s in st.values()), st)
    R.check("E wrapper overhead per eager call (informational)", True,
            f"us/call wrapped {res['wrapped']:.1f} / {res['wrapped2']:.1f}, original {res['orig']:.1f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    jit.spoof_b200()
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    jit.install_hook("check")
    import kda_b200
    from kda_b200 import arms as AR, hylife
    F, FC = jit.forks()
    probe_hook(F), probe_hook(FC)
    R = Res()
    R.check("installed on both generators, default cap", hylife.life(F) is not None and hylife.life(FC) is not None
            and hylife.life(F)["cap"] == hylife.cap_from_env(), hylife.life(F)["cap"])
    res = {}
    for name, fn, args in (("ownership", test_ownership, (R, kda_b200, F)), ("release", test_release, (R, kda_b200, F)),
                           ("graph", test_graph, (R, kda_b200, F, S)), ("cap", test_cap, (R, kda_b200, F)),
                           ("worlds", test_worlds, (R, kda_b200, AR, jit)), ("overhead", test_overhead, (R, kda_b200, F))):
        try:
            res[name] = fn(*args)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            R.check(f"{name} ran", False, f"{type(ex).__name__}: {ex}")
    R.check("probe kernel ran (the dry kernels did write into the workspaces)", PROBE["n"] > 0, PROBE["n"])
    print(f"HYLIFE {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    if a.out:
        json.dump(dict(rows=R.rows, overhead_us=res.get("overhead"), stats=kda_b200.api.hy_stats()), open(a.out, "w"), indent=1, default=str)
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
