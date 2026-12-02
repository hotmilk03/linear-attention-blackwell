"""srv: $0 dataflow model of the RAH hybrid's server supply (lazyd/lz route), to reproduce the measured server-alone floors and price levers.
Plan = kda_b200/persistent/hyplan32.build (the kernel's own plan code).  Per server s, position P -> (chain j, chunk c); instance P mod 5 = stage.
  start(P)    = free(P-5)                                  (the instance's stage is free once the dumper read record P-5 out)
  pend(P)     = start(P) + Lp                              (prep latency of one record under load; the calibrated parameter)
  dstart(P)   = max(pend(P), cons(j, c-5D) + Ln)            (dumper: ring slot of record n-D must have been consumed; Ln = poll notice)
  free(P)     = dstart(P) + Ls                              (store-B smem read -> SFREE)
  ready(P)    = free(P) + Lr                                (write completion + fence + st.release ready)
Chain j (one chain CTA; in-SM warm window = chunks 0..4, ready at Lw):
  land(c)     = max(ready(c) + Lq, done(c-5)) + Ll          (ring warp polls ready, waits the chain stage, bulk-loads; = cons(c))
  done(c)     = max(done(c-1), land(c)) + Tc                (chain step; Tc ~ skeleton for the server-alone probe)
python srvsim.py  (self-calibration printout)"""
import sys, pathlib, functools
sys.setrecursionlimit(1_000_000)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "kda_b200" / "persistent"))
import hyplan32 as HP  # noqa: E402

NST = 5


def plan(nch, T, D, sm=148):
    P = HP.build(list(range(nch)), [T] * nch, sm, 31, "inst", D, 1, warm=1, rah=True, ramp=3)
    pos = []   # per server: list of (j, c)
    for units in P["servers"]:
        seq = []
        for j, c0, n in units:
            for k in range(n):
                seq.append((j, c0 + k))
        pos.append(seq)
    return P, pos


def sim(nch, T, D, Lp, Tc, Ls=1500, Lr=900, Ln=600, Lq=600, Ll=850, Lw=None, lp_fn=None, warm=1, Tring=0.0, F0=0.0, t0=0.0):
    P, pos = plan(nch, T, D)
    nc = T // 32
    owner = {}
    for s, seq in enumerate(pos):
        for p, (j, c) in enumerate(seq):
            owner[(j, c)] = (s, p)
    Lw = Lp * 0.6 if Lw is None else Lw
    free, ready, done, land = {}, {}, {}, {}

    # iterative relaxation in increasing "round" order: process windows of chunks across chains together
    INF = float("inf")
    def get_free(s, p):
        return free.get((s, p))
    # event order: we iterate until fixed point over all nodes (monotone, DAG) with a worklist sweep
    fr = {(s, p): 0.0 for s, seq in enumerate(pos) for p in range(len(seq))}
    rd = dict(fr)
    dn = {(j, c): 0.0 for j in range(nch) for c in range(nc)}
    ld = dict(dn)
    for it in range(2000):
        ch = 0
        # servers
        for s, seq in enumerate(pos):
            for p, (j, c) in enumerate(seq):
                st = fr[(s, p - NST)] if p >= NST else t0
                lp = Lp if lp_fn is None else lp_fn(s, p)
                pe = st + lp
                rec = c // NST - warm            # record index n on ring (j, c % 5)
                if rec >= D:
                    cc = c - NST * D
                    pe = max(pe, ld[(j, cc)] + Ln)
                f = pe + Ls
                r = f + Lr
                if f > fr[(s, p)] + 1e-6 or r > rd[(s, p)] + 1e-6:
                    fr[(s, p)] = f; rd[(s, p)] = r; ch += 1
        # chains
        for j in range(nch):
            prev = 0.0
            for c in range(nc):
                if c < NST * warm:
                    l = Lw
                else:
                    s, p = owner[(j, c)]
                    l = max(rd[(s, p)] + Lq, dn[(j, c - NST)] if c >= NST else 0.0,
                            (ld[(j, c - NST)] + Tring) if c >= NST * (warm + 1) else 0.0) + Ll
                d = max(prev, l) + Tc
                if l > ld[(j, c)] + 1e-6 or d > dn[(j, c)] + 1e-6:
                    ld[(j, c)] = l; dn[(j, c)] = d; ch += 1
                prev = dn[(j, c)]
        if ch == 0:
            break
    end = max(dn[(j, nc - 1)] for j in range(nch)) + F0
    busy = sum(len(x) for x in pos)
    return dict(end=end, iters=it, recs_max=max(len(x) for x in pos), nsrv=len(pos))


if __name__ == "__main__":
    # measured server-alone (Lsduhnoz) in cycles: b2b us x clock MHz
    M = {("H32 8K w4 DR", 32, 8192, 4): 172.29 * 1824, ("H16 8K w4 DR", 16, 8192, 4): 107.47 * 1965,
         ("H16 16K w4 DR", 16, 16384, 4): 205.77 * 1879, ("H16 8K w3 lz", 16, 8192, 3): 123.2 * 1965,
         ("H32 8K w3 lz", 32, 8192, 3): 167.17 * 1824}
    for Lp in (14000, 16000, 18000, 20000):
        for Tc in (300, 600):
            out = []
            for (name, nch, T, D), m in M.items():
                r = sim(nch, T, D, Lp, Tc)
                out.append(f"{name}: {r['end']/m:.3f}")
            print(f"Lp {Lp} Tc {Tc} | " + "  ".join(out), flush=True)
