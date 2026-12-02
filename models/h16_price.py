#!/usr/bin/env python
"""Step 2 pricing ($0): the continuous-distribution spec priced at H16 on the refit model.
    python3 h16_price.py [H ...]   -> out/h16_price.txt / .json   (default H 16; step 3 reuses price() for H 4 / 8)

Model: fit_cal1_params.json (step-1 equations + the cal1 cells + the per-box CP-call length derate), its parameter spread from
boot_params.json (24 step-1 bootstrap sets), and the gate decision (i):
  <= 8K   a point prediction (held-out end-to-end within 1.6 %)
  16K     every Delta is evaluated on each box's derate (DER v56179 / verda / v96942 = 0.024 / 0.012 / 0.088: the measured 16K cp2SJ / route
          spread 0.748 .. 0.814) and the band is the union over boxes; no single box is predicted
Unmeasured terms, as corners (lo = optimistic, hi = pessimistic):
  phi    chain step per extra chain SM: 0.31 % / SM to M 48 (phi1b, lz); above 48 lo 0.31 %, hi the CP-H fit PHI_H (0.99 % / SM, boot
         0.76 .. 1.21 %)  <- step 3's main gap
  compd  compose per extra piece (N >= 3), sequential per head: lo 0.50 us (CP-H fit), hi 2.05 us (b1v2 measured compose slope)
  switch packing cost per extra job on a chain SM: 3 chunk-steps + 0.8 us lz frame [lo 2 + 0.8, hi 5 + 0.8]
  slab   compose slabs per extra piece, cs_c2 x (N - 1) (hi) or x 1 (lo: one slab set per head)
Delta % vs cp2SJ on the same parameters / box (N 2, equal cut 5 round(nc / 10), M 48).
"""
import itertools
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SMS, TAU, MIN_PIECE = 148, 0.99, 20
CP2SJ_MEAS = {4096: 76.9, 8192: 123.03, 16384: 219.14}     # cp3 box (round cp3) -- the anchor for absolute T only
ROUTE_MEAS = {4096: 86.32, 8192: 153.7, 16384: 286.98}
DER_BOX = {"v56179": 0.0238, "verda": 0.0116, "v96942": 0.0877}
CORNERS = dict(lo=dict(phi_hi=None, compd=0.50, switch=2.0, slab_all=False), central=dict(phi_hi="mid", compd=1.25, switch=3.0, slab_all=True),
               hi=dict(phi_hi="fit", compd=2.05, switch=5.0, slab_all=True))


def soft(hi, lo, c):
    return hi * (1 + c * (lo / hi) ** 4)


def step_of(P, M, cn):
    base = P["T16"] * P["SRQH_C"]
    lin = 1 + 0.0031 * max(0, M - 16)
    if M <= 48 or cn["phi_hi"] is None:
        return base * lin
    hi = (1 + 0.0031 * 32) * (1 + P["PHI_H"] * (M - 48))
    return base * (hi if cn["phi_hi"] == "fit" else math.sqrt(lin * hi))


def head_chains(nc, N, a):
    """one head with N pieces: main 0 of a chunks, the rest equal on 5-chunk windows; transfers tau L (DEDUP: no own records)"""
    if N == 1:
        return [(nc, nc - 5, "m0")]
    rest = nc - a
    w, extra = divmod(rest, 5)                     # pieces 1.. as equal as the 5-chunk window grid allows (max piece minimal)
    base, r = divmod(w, N - 1)
    L = [5 * (base + 1)] * r + [5 * base] * (N - 1 - r)
    L[-1] += extra
    if a < MIN_PIECE or min(L) < MIN_PIECE:
        return None
    out = [(a, a - 5, "m0")]
    for x in L:
        out += [(x, x - 5, "m"), (TAU * x, 0.0, "tr")]
    return out


def pack_span(jobs, M, sw):
    """McNaughton wrap-around (5-chunk wrap points, `sw` chunk-steps per extra job on an SM): makespan in chunk-steps and wraps"""
    span = math.ceil(max(sum(jobs) / M, max(jobs)))
    while True:
        sms, load, cur, wraps = 0, 0.0, 0, 0
        for L in sorted(jobs, reverse=True):
            need = L + (sw if cur else 0)
            if load + need <= span + 1e-9:
                load, cur = load + need, cur + 1
                continue
            room = 5 * int((span - load - (sw if cur else 0) - sw) // 5)
            sms += 1
            if room >= MIN_PIECE and L - room >= MIN_PIECE:
                cur, load, wraps = 1, L - room, wraps + 1
            else:
                cur, load = 1, L
        if sms + 1 <= M:
            return span, wraps
        span += 1


def price(P, T, H, Ns, a_of=None, M=None, cn=None, der=0.0, detail=False):
    """Ns: pieces per head (list of H ints); a_of(N) -> main-0 length (None: equal cut); M: chain SMs (None: one job per SM)"""
    cn = cn or CORNERS["central"]
    nc = T // 32
    chains = []
    for N in Ns:
        a = nc if N == 1 else (a_of(N) if a_of else 5 * round(nc / N / 5))
        hc = head_chains(nc, N, a)
        if hc is None:
            return None
        chains += hc
    nj = len(chains)
    M = nj if M is None else M
    if M > nj or SMS - M < 16:
        return None
    S = SMS - M
    t = step_of(P, M, cn)
    r = P["r_cp"] * P["SRQH_S"]
    recs = sum(c[1] for c in chains)
    if M == nj:
        pts = sorted(set([0.0] + [c[0] for c in chains]))
        ps = 0.0
        for x0, x1 in zip(pts, pts[1:]):
            act = [c for c in chains if c[0] > x0 + 1e-9]
            su = sum(c[1] / c[0] for c in act) / (S * r)
            ps += (x1 - x0) * soft(max(t, su), min(t, su), P["SOFT"])
        span, wraps = max(c[0] for c in chains), 0
    else:
        sw = cn["switch"] + 0.8 / t
        span, wraps = pack_span([c[0] for c in chains], M, sw)
        ch, su = span * t, recs / (S * r)
        ps = soft(max(ch, su), min(ch, su), P["SOFT"])
    cp = any(N > 1 for N in Ns)
    mb = sum((T - 32 * (a_of(N) if a_of else 5 * round(nc / N / 5))) for N in Ns if N > 1) * 768e-6
    nmax = max(Ns)
    corr = 0.0
    if cp:
        slabs = (nmax - 1) if cn["slab_all"] else 1
        corr = P["c0_c2"] + P["cs_c2"] * H / 16 * slabs + P["c1_c2"] * mb + P["q_c2"] * mb * mb / 100
    comp = max(0, nmax - 2) * cn["compd"]
    tot = (P["START"] + ps + corr + comp) * ((1 + der * max(0.0, math.log2(T / 8192))) if cp else 1.0)
    if not detail:
        return tot
    return dict(T=round(tot, 1), M=M, S=S, span=round(span, 1), pass_=round(ps, 1), chain=round(span * t, 1), supply=round(recs / (S * r), 1),
                corr=round(corr, 1), comp=round(comp, 1), wraps=wraps, step=round(t, 4))


def options(T, H):
    nc = T // 32
    a2 = 5 * round(nc / 10)
    out = [("integer N=1 (route-like, M H)", dict(Ns=[1] * H)), ("integer N=2 equal (cp2SJ, M 3H)", dict(Ns=[2] * H))]
    for N in (3, 4):
        out.append((f"integer N={N} equal (M {(2 * N - 1) * H})", dict(Ns=[N] * H)))
    for x in (-30, -20, -10, -5, 5, 10, 20, 30):
        out.append((f"U  uneven cut a {a2 + x} (all heads)", dict(Ns=[2] * H, a_of=(lambda N, aa=a2 + x: aa))))
    for M in range(3 * H - 12, 3 * H, 4):
        for x in (0, 5, 10):
            out.append((f"P  packing M {M}, a {a2 + x}", dict(Ns=[2] * H, M=M, a_of=(lambda N, aa=a2 + x: aa if N == 2 else 5 * round(nc / N / 5)))))
    for k in (2, 4, 8, 12):
        out.append((f"X  mixed N: {k} heads N=3, rest N=2", dict(Ns=[3] * k + [2] * (H - k))))
        out.append((f"X  mixed N: {k} heads N=1, rest N=2", dict(Ns=[1] * k + [2] * (H - k))))
    for k, M in itertools.product((4, 8), (3 * H - 4, 3 * H)):
        out.append((f"X+P {k} heads N=3, M {M + 2 * k}->packed {M}", dict(Ns=[3] * k + [2] * (H - k), M=M)))
    for M in (2 * H, 2 * H + 4, 2 * H + 8):
        x = round(nc / 3 / 5) * 5
        out.append((f"P  short tail (split 1/3: a {nc - x}), M {M}", dict(Ns=[2] * H, M=M, a_of=(lambda N, aa=nc - x: aa))))
    return out


def main():
    Hs = [int(x) for x in sys.argv[1:]] or [16]
    P0 = json.loads((HERE / "data" / "fit_cal1_params.json").read_text())["params"]
    boots = json.loads((HERE / "data" / "boot_params.json").read_text())
    sets = [P0] + [dict(P0, **{k: v for k, v in b.items() if k in P0}) for b in boots]
    L = ["Step 2 pricing (models/h16_price.py) on the refit model.  Delta % vs cp2SJ (same parameters, same box).  [lo, hi]: 16-84 %",
         "of the 24 bootstrap sets x the lo / hi corners of the unmeasured terms" + " x the three boxes' derates at 16K.", ""]
    res = {}
    for H in Hs:
        for T in (4096, 8192, 16384):
            ders = list(DER_BOX.values()) if T > 8192 else [0.0]
            ref = {(i, cn, d): price(Pp, T, H, [2] * H, cn=CORNERS[cn], der=d) for i, Pp in enumerate(sets) for cn in CORNERS for d in ders}
            rows = []
            for name, kw in options(T, H):
                vals, cen = [], None
                for (i, cn, d), r0 in ref.items():
                    v = price(sets[i], T, H, cn=CORNERS[cn], der=d, **kw)
                    if v is None or r0 is None:
                        continue
                    dv = 100 * (v / r0 - 1)
                    if i == 0 and cn == "central" and d == ders[0]:
                        cen = dv
                    vals.append((i, cn, d, dv))
                if cen is None:
                    continue
                cen_boot = [x[3] for x in vals if x[1] == "central"]
                lo = min(np.percentile([x[3] for x in vals if x[1] == "lo"], 16), np.percentile(cen_boot, 16))
                hi = max(np.percentile([x[3] for x in vals if x[1] == "hi"], 84), np.percentile(cen_boot, 84))
                det = price(P0, T, H, cn=CORNERS["central"], der=ders[0], detail=True, **kw)
                rows.append(dict(option=name, d=round(cen, 2), lo=round(lo, 2), hi=round(hi, 2), det=det))
            rows.sort(key=lambda r: r["d"])
            L.append(f"== 1x{T}:{H}  (cp2SJ measured {CP2SJ_MEAS.get(T) if H == 16 else '-'}; Delta vs cp2SJ) ==")
            for r in rows:
                d = r["det"]
                L.append(f"   {r['option']:44s} {r['d']:+7.2f} %  [{r['lo']:+7.2f}, {r['hi']:+7.2f}]   M {d['M']:3d} S {d['S']:3d} span {d['span']:6.1f} "
                         f"chain {d['chain']:6.1f} supply {d['supply']:6.1f} corr {d['corr']:5.1f} comp {d['comp']:4.1f} wraps {d['wraps']}")
            ints = [r for r in rows if r["option"].startswith("integer")]
            cont = [r for r in rows if not r["option"].startswith("integer")]
            bi, bc = min(ints, key=lambda r: r["d"]), min(cont, key=lambda r: r["d"])
            L.append(f"   integer best: {bi['option']} {bi['d']:+.2f} [{bi['lo']:+.2f}, {bi['hi']:+.2f}];  continuous best: {bc['option']} "
                     f"{bc['d']:+.2f} [{bc['lo']:+.2f}, {bc['hi']:+.2f}];  continuous - integer {bc['d'] - bi['d']:+.2f} pts;  "
                     f"build-eligible (hi <= -1 %): {[r['option'] for r in cont if r['hi'] <= -1.0] or 'none'}")
            L.append("")
            res[f"1x{T}:{H}"] = dict(rows=[{k: v for k, v in r.items()} for r in rows], best_int=bi["option"], best_cont=bc["option"])
    txt = "\n".join(L)
    print(txt)
    (HERE / "out").mkdir(exist_ok=True); (HERE / "out" / "h16_price.txt").write_text(txt + "\n")
    (HERE / "out" / "h16_price.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
