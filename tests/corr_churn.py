"""corr plan-cache churn gate ($0, RTX 5090 dry mode; ksc/plan/e2e/CORR_KERNEL.md section 6.5): the back-end plan caches shared between
call objects stay bounded when the prefill length keeps changing, and a plan a live call (or its captured CUDA graph) uses is never freed.
  CUTE_DSL_ARCH=sm_100a python tests/corr_churn.py [--n 40] [--out res.json]
Shared caches: R5Corr.plans of PHCall._corr (the fused3 back end of the PH arms; fstep 3 plans carry a 2+ MiB scan scratch per T),
Cp2xCorr._plans (the cp2x back end of cp2SJ arms: host tables), CpxCorr._maps / PHBackCP2._r5.plans (per instance or held by the back end).
All are corr.PlanLRU (KDA_CORR_PLANS entries, default 16; <= 0 unbounded); the calls hold the plans they launch with (PHCall.pl3, CPCall.cx).
  (1) PH ph:8:0:3:0:il (H1, fstep 3): a call c0 at T0 runs eagerly and its correct() is captured; then n calls at n distinct T are made,
      run and released (fork workspaces reset) -> the shared cache holds <= cap entries; after the cache filled the bytes the live
      tensors requested (allocator requested_bytes), minus the forks' caches and the plans live calls hold outside the cache (c0's, once
      evicted), stay flat (<= 1 MiB drift) and memory_allocated's block slack stays within the allocator's no-split bound (CORR_KERNEL.md
      6.7: memory_allocated itself moves by up to 1 MiB per live 2 MiB plan with the free-block landscape, no leak); c0's key was
      evicted yet the replay of c0's graph is bitwise == its eager output; releasing c0 frees its plan
  (2) control, KDA_CORR_PLANS=0 (unbounded): the same churn grows the cache and the memory by about n x the plan bytes
  (3) cp2SJ|back=cp2x2 (H16): n calls at n distinct T -> Cp2xCorr._plans <= cap, memory flat (as (1)); a held call's graph replays
      bitwise after its key was evicted
Prints PASS / FAIL lines and 'CHURN <ok>/<n> checks passed'; exit 1 on any failure."""
import argparse
import copy
import gc
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "bench"), str(ROOT)]
import reuse as RU  # noqa: E402
import torch  # noqa: E402

PH_SPEC = "ph:8:0:3:0:il"
CP_SPEC = "cp:cp2SJ_lzf5dx_rahWTME_x5rnq1_w4"
MiB = 1 << 20


def plan_bytes(pl):
    return sum(v.numel() * v.element_size() for v in pl.values() if isinstance(v, torch.Tensor))


def cache_bytes(cache):
    return sum(plan_bytes(v) for v in cache.values() if isinstance(v, dict))


def fork_bytes(jit):
    """device bytes reachable from the persistent forks' module caches (HY, REPLAY, TRACE: per-shape plans, rings, side channels) --
    not this lever's caches; their lifetime is kda_b200.release()'s (the peer's HY fix), so the flatness check subtracts them"""
    seen, tot = set(), 0

    def walk(x, depth=0):
        nonlocal tot
        if depth > 8:
            return
        if isinstance(x, torch.Tensor):
            if x.is_cuda and x.untyped_storage().data_ptr() not in seen:
                seen.add(x.untyped_storage().data_ptr())
                tot += x.untyped_storage().nbytes()
        elif isinstance(x, dict):
            for v in list(x.values()):
                walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, depth + 1)
    for F in jit.loaded_forks():
        for nm in ("HY", "REPLAY", "TRACE"):
            d = getattr(F, nm, None)
            if isinstance(d, dict):
                walk(d)
    return tot


def release(jit, AR):
    for F in jit.loaded_forks():
        AR.reset_row(F)
    gc.collect()
    torch.cuda.synchronize()


def mem():
    """(requested, allocated, large-pool blocks, small-pool blocks) of the caching allocator.  requested = the bytes the live tensors asked
    for; allocated (memory_allocated) = the sizes of the blocks handed out, which for a large request (> 1 MiB) carries the unsplit rest of
    a reused free block when that rest is <= 1 MiB (no split below kSmallSize), and rounds small requests to 512 B"""
    st = torch.cuda.memory_stats()
    return (st.get("requested_bytes.all.current", 0), st.get("allocated_bytes.all.current", 0), st.get("allocation.large_pool.current", 0),
            st.get("allocation.small_pool.current", 0))


def churn(R, tag, kda_b200, IN, AR, jit, spec, H, Ts, cache_of, cap, held_of=lambda cache: 0):
    """make / run / release one call per T; -> per-step (cache entries, cache bytes, memory_allocated, fork bytes, requested bytes,
    bytes of the plans live calls hold outside the cache (held_of), large-pool blocks, small-pool blocks)"""
    steps = []
    for T in Ts:
        inp, st0 = IN.make_batch([T], H, "random")
        c = kda_b200.make_call(*inp[:7], st0, spec=spec, cu_seqlens=[T], h0=True)
        c()
        torch.cuda.synchronize()
        cache = cache_of(c)
        del c, inp, st0
        release(jit, AR)
        req, alloc, nl, ns = mem()
        steps.append((len(cache), cache_bytes(cache), alloc, fork_bytes(jit), req, held_of(cache), nl, ns))
    return steps


def flat(R, tag, steps, cap, n):
    """after the cache is full: the corr cache bytes and the device bytes the live tensors requested outside the forks' caches and the
    plans live calls hold outside the cache stay flat (<= 1 MiB); memory_allocated's block slack stays within the allocator's no-split
    bound.  Why requested bytes, not memory_allocated (CORR_KERNEL.md 6.7): a 2 MiB fstep 3 scan scratch reuses the best-fit free block
    whole when the rest would be <= 1 MiB, so memory_allocated moves by up to 1 MiB per live plan with the free-block landscape of the
    churn's T sequence (gate 951628: +8.64 MiB over calls 18 -> 40 at a flat requested footprint, up and down over 200 calls, 0 with a
    repeated T).  Why the held plans: c0's key is refreshed at the call whose T == T0 and evicted 16 inserts later; from then on c0's plan
    (held by c0 and its graph, by design) is outside the cache"""
    k = min(len(steps) - 1, cap + 1)
    dc = steps[-1][1] - steps[k][1]
    out = [s[4] - s[3] - s[5] for s in steps]
    dm = out[-1] - out[k]
    df = steps[-1][3] - steps[k][3]
    slack = [s[2] - s[4] for s in steps]
    bound = [s[6] * (MiB + 512) + s[7] * 512 for s in steps]
    R.check(f"{tag} corr cache bytes and requested device bytes outside the forks' caches and the held plans flat once the cache is full",
            abs(dc) <= MiB and abs(dm) <= MiB,
            f"calls {k + 1} -> {n}: corr cache {steps[k][1] / MiB:.1f} -> {steps[-1][1] / MiB:.1f} MiB, requested - fork caches - held "
            f"plans drift {dm / MiB:+.3f} MiB (held outside the cache {steps[k][5] / MiB:.2f} -> {steps[-1][5] / MiB:.2f} MiB); "
            f"memory_allocated drift {(steps[-1][2] - steps[k][2]) / MiB:+.2f} MiB; forks' HY / REPLAY caches {df / MiB:+.2f} MiB "
            f"(not this lever: kda_b200.release)")
    R.check(f"{tag} memory_allocated - requested (allocator block slack) within the no-split bound (1 MiB + 512 B per large block, "
            f"512 B per small)",
            all(s <= b for s, b in zip(slack, bound)),
            f"slack {slack[k] / MiB:.2f} -> {slack[-1] / MiB:.2f} MiB, max {max(slack[k:]) / MiB:.2f} MiB over calls {k + 1} -> {n}; "
            f"bound {bound[-1] / MiB:.1f} MiB ({steps[-1][6]} large / {steps[-1][7]} small blocks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ.pop("KDA_CORR_PLANS", None)
    from kda_b200 import jit
    jit.install()
    jit.spoof_b200()
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    jit.install_hook("check")
    import kda_b200
    from kda_b200 import arms as AR
    from kda_b200 import corr as R5
    from kda_b200.ph import PHCall
    import inputs as IN
    R = RU.Res()
    cap = R5.plans_cap()
    res = dict(cap=cap)
    g = AR.granule(PH_SPEC)
    # ---------------------------------------------------------------------------------------------- (1) PH fstep 3, bounded
    H, T0 = 1, 8192
    inp0, st00 = IN.make_batch([T0], H, "random")
    c0 = kda_b200.make_call(*inp0[:7], st00, spec=PH_SPEC, cu_seqlens=[T0], h0=True)
    c0()
    torch.cuda.synchronize()
    gen = torch.Generator(device="cuda").manual_seed(5)
    c0.mp.out.copy_(torch.randn(c0.mp.out.shape, device="cuda", generator=gen).to(c0.mp.out.dtype))
    c0.mp.fin.copy_(torch.randn(c0.mp.fin.shape, device="cuda", generator=gen).mul_(0.02))
    c0.correct()
    torch.cuda.synchronize()
    ref0 = (c0.out.clone(), c0.st.clone())
    gr0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr0, stream=S):
        c0.correct()
    cache = c0.c.plans
    key0 = next(k for k, v in cache.items() if v is c0.pl3)
    b0 = plan_bytes(c0.pl3)
    Ts = [4096 + g * (i + 1) for i in range(a.n)]
    steps = churn(R, "ph", kda_b200, IN, AR, jit, PH_SPEC, H, Ts, lambda c: c.c.plans, cap,
                  held_of=lambda cache: 0 if any(v is c0.pl3 for v in cache.values()) else b0)     # c0's plan once evicted
    n_max = max(s[0] for s in steps)
    R.check(f"(1) PH {PH_SPEC} fstep 3: shared R5Corr.plans <= cap {cap} over {a.n} distinct T", n_max <= cap,
            f"max {n_max} entries, {max(s[1] for s in steps) / MiB:.1f} MiB (one T0 plan {b0 / MiB:.2f} MiB)")
    flat(R, "(1)", steps, cap, a.n)
    R.check("(1) c0's plan key was evicted from the shared cache", key0 not in cache)
    c0.out.zero_()
    c0.st.zero_()
    gr0.replay()
    torch.cuda.synchronize()
    R.check("(1) replay of c0's graph after the eviction == its eager output (bitwise)", torch.equal(c0.out, ref0[0])
            and torch.equal(c0.st, ref0[1]))
    c0.c.launch3(c0.mp.out, c0.out, c0.mp.fin, c0.sbuf, c0.st, c0.H, c0.T, c0.N, torch.cuda.current_stream().cuda_stream, ph=c0.pa,
                 pl=c0.pl3)
    torch.cuda.synchronize()
    R.check("(1) eager correct() of c0 with its held plan after the eviction == before (bitwise)", torch.equal(c0.out, ref0[0]))
    m_before = torch.cuda.memory_allocated()
    del gr0, c0, inp0, st00
    release(jit, AR)
    m_after = torch.cuda.memory_allocated()
    R.check("(1) releasing c0 (and its graph) frees its plan", m_before - m_after >= b0,
            f"freed {(m_before - m_after) / MiB:.2f} MiB >= plan {b0 / MiB:.2f} MiB")
    res["ph"] = dict(steps=steps, plan_bytes=b0)
    # ---------------------------------------------------------------------------------------------- (2) control: unbounded
    os.environ["KDA_CORR_PLANS"] = "0"
    Ts2 = [4096 + g * (a.n + 1 + i) for i in range(a.n)]
    steps2 = churn(R, "ph0", kda_b200, IN, AR, jit, PH_SPEC, H, Ts2, lambda c: c.c.plans, 0)
    grow = (steps2[-1][4] - steps2[-1][3]) - (steps2[0][4] - steps2[0][3])
    R.check("(2) control KDA_CORR_PLANS=0: the cache and the memory grow with every new T", steps2[-1][0] >= steps2[0][0] + a.n - 1
            and grow >= (a.n - 1) * b0 * 0.9, f"{steps2[0][0]} -> {steps2[-1][0]} entries, requested memory +{grow / MiB:.1f} MiB "
            f"(memory_allocated +{(steps2[-1][2] - steps2[0][2]) / MiB:.1f} MiB)")
    os.environ.pop("KDA_CORR_PLANS", None)
    k0 = next(iter(PHCall._corr))
    PHCall._corr[k0].plans["_trim"] = {}                       # the next insert trims the unbounded cache back to the cap
    PHCall._corr[k0].plans.pop("_trim")
    R.check("(2) back to the default cap: the next insert trims the cache", len(PHCall._corr[k0].plans) <= cap,
            f"{len(PHCall._corr[k0].plans)} entries")
    release(jit, AR)
    res["ph_unbounded"] = dict(steps=steps2)
    # ---------------------------------------------------------------------------------------------- (3) cp2SJ back=cp2x2
    spec = copy.deepcopy(AR.arm(CP_SPEC))
    spec["back"] = "cp2x2"
    spec["hy"]["key"] += "|back=cp2x2"
    H, T0 = 16, 4096
    inp0, st00 = IN.make_batch([T0], H, "random")
    c0 = kda_b200.make_call(*inp0[:7], st00, spec=spec, cu_seqlens=[T0], h0=True)
    c0()
    torch.cuda.synchronize()
    c0.out_ext.copy_(torch.randn(c0.out_ext.shape, device="cuda", generator=gen).to(c0.out_ext.dtype))
    c0.fin3.copy_(torch.randn(c0.fin3.shape, device="cuda", generator=gen).mul_(0.02))
    src = c0.out_ext.clone()
    c0.correct()
    torch.cuda.synchronize()
    ref0 = (c0.out_ext.clone(), c0.st.clone())
    gr0 = torch.cuda.CUDAGraph()
    c0.out_ext.copy_(src)
    with torch.cuda.graph(gr0, stream=S):
        c0.correct()
    Ts = [2048 + 64 * (i + 1) for i in range(a.n)]
    steps3 = churn(R, "cp2x", kda_b200, IN, AR, jit, spec, H, Ts, lambda c: R5.Cp2xCorr._plans, cap)
    R.check(f"(3) cp2SJ|back=cp2x2: Cp2xCorr._plans <= cap {cap} over {a.n} distinct T", max(s[0] for s in steps3) <= cap,
            f"max {max(s[0] for s in steps3)} entries")
    flat(R, "(3)", steps3, cap, a.n)
    R.check("(3) c0's plan evicted from the shared cache, still held by c0", all(v is not c0.cx for v in R5.Cp2xCorr._plans.values()))
    c0.out_ext.copy_(src)
    c0.st.zero_()
    gr0.replay()
    torch.cuda.synchronize()
    R.check("(3) replay of c0's graph after the eviction == its eager output (bitwise)", torch.equal(c0.out_ext, ref0[0])
            and torch.equal(c0.st, ref0[1]))
    res["cp2x"] = dict(steps=steps3)
    del gr0, c0
    print(f"CHURN {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    if a.out:
        json.dump(dict(checks=R.rows, res=res), open(a.out, "w"), indent=1, default=str)
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
