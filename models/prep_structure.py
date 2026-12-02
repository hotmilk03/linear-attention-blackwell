#!/usr/bin/env python3
"""str1 ($0, model only, nothing built or rented): structural options for the KDA prep (server) record cost on B200 sm_100a.

    python3 prep_structure.py         -> out/prep_structure.txt + .json (seconds; imports h16_price for the CP rows)
    python3 str1_model.py --selftest

Options priced:
  O1  LR   "light record": u/w leaves the server (records carry k8-style kd' = F kd + v-free stage, LK8 servers), the chain CTA forms
           w' = Tb kd' and u = Tb v itself.  Two chain forms: LR-T (tcgen05, transposed N32, conversion on the idle chain prep warps)
           and LR-H (the existing in-SM HMMA u/w block on the idle chain prep warps).
  O1b UIN  u folded into MMA1-U: the chain's two identity MMAs (VI2, A = u_img, B = -2^58 I16) become A = v, B = Tb (N32); the server
           keeps w, drops the u GEMM, the v TMA and the u dump.
  O2  K6   a 6th prep instance per server SM (warps / registers / barriers / TMEM / smem ledger) + the gat1 k-curve extrapolation.
  O3  others (two-phase servers, producer-written record bytes, scan to the chain, x-lite) -- priced or closed by citation.
Run-level: H32 2K / 8K / 16K / 32K via a co-bound p-norm smax(server step, chain step) anchored two ways (lv2's measured run
sensitivity 0.2 = model A; srq1's 0.35 / server-alone 0.953 = model B), chain floor = the H16 chain-bound slope 0.5218 us / chunk;
CP H16 8K / 16K via h16_price (the ilp1 cp_run path, router re-pick of N / M included).
Labels: [M] measured, [D] derived from measured numbers, [E] estimate (assumption stated), [C] cited constant."""
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUTD = HERE / "out"
OUT = []


def p(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


# ------------------------------------------------------------------------------------------------ constants (cited)
C0 = 3275.0            # cyc / record / SM, 1x8K H32 SA SRQH (smr1 AA base 3275; CEN1 3286) [M]
F_GHZ = 1.79           # SA clock (gat1c SA SQ 1.76-1.84; 3286 cyc = 1.83 us.SM) [M]
TARGET = 2389.0        # 1.33 us.SM at this clock (CEN1) [D]
CENSUS = dict(total=8477, work=7300, spin=1180, wf=1660, wf_eq_tma_dump=600)          # CEN1 [M]
UW = dict(instr=708, lds64=16, ldsm=48, stsm=32, fp32=128, cvt=128, intalu=176, uni=36, br=4, bar=12, hmma=128, wf=352)  # CEN1 [M]
FLOOR_ISSUE = CENSUS["total"] / 4.0      # 2119 cyc at 1 warp-instr / SMSP / cyc [D]
FLOOR_SMEM = CENSUS["wf"] + CENSUS["wf_eq_tma_dump"]   # 2260 wf-eq at 1 wf / cyc [D]

# removal prices, C = cyc / rec / SM per item: (lo, central, hi)
PRICE = dict(
    alu=(0.10, 0.14, 0.24),          # lv2 RPH removal [M]
    hmma=(0.10, 0.20, 0.43),         # issue slot .. 0.6 x prc2 injection 0.71 [E]
    smem_instr=(0.25, 0.36, 0.48),   # smr1 DEL (SC branch-skip) issue part [M]
    smem_wf=(0.143, 0.245, 0.31),    # smr1 ladder, UW group 0.143 / 0.208 (SQ) .. 0.31 (CP); pooled 0.22-0.27 [M]
    tma_wf=(0.05, 0.12, 0.25),       # TMA / bulk-copy smem wavefront-equivalents: unmeasured, below LSU [E]
    bar=(0.14, 0.50, 1.26),          # named-barrier round: issue .. 0.6 x prc1 injection 10.5 tau / 5 [E]
)


def ledger(items):
    """items: [(name, count, price key)] -> (lo, central, hi) in C and in % of C0 (negative = saving)"""
    tot = [0.0, 0.0, 0.0]
    rows = []
    for name, n, key in items:
        pr = PRICE[key] if isinstance(key, str) else key
        v = [n * x for x in pr]
        rows.append((name, n, key if isinstance(key, str) else "fixed", v))
        for i in range(3):
            tot[i] += v[i]
    return rows, tot


# ------------------------------------------------------------------------------------------------ k-curve (gat1c / gat1b)
# C (cyc / rec / SM) at k active instances; instance i owns stages {s : s mod k = i} -> per-window record counts n_i
KROWS = {
    "SA SRQH 8K H32 (gat1c)": {1: 8929, 2: 6224, 3: 4924, 4: 4770, 5: 3292},    # [M] gat1c SA:SQ (S1..S4, K5)
    "full SRQH 8K H32 (gat1c)": {1: 9155, 2: 6359, 3: 5032, 4: 4883, 5: 3630},  # [M] R:SQ
    "SA cp2SJ 8K H16 (gat1c)": {1: 8894, 2: 6179, 3: 4883, 4: 4613, 5: 3514},   # [M] SA:CP
}


def owners(k, stages=5):
    n = [0] * k
    for s in range(stages):
        n[s % k] += 1
    return n


def kpoints(row):
    """(k_eff, tau_rec): the busiest instance sets the window (W = n_max tau); the others block on the ring / stage order, so the
    time-average concurrency is k_eff = 5 / n_max.  tau_rec = W / n_max = 5 C / n_max."""
    pts = []
    for k, C in sorted(row.items()):
        nm = max(owners(k))
        pts.append((k, 5.0 / nm, 5.0 * C / nm))
    return pts


def fit_lin(pts):
    xs = [x for _, x, _ in pts]
    ys = [y for _, _, y in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    L = my - b * mx
    res = [y - (L + b * x) for x, y in zip(xs, ys)]
    rms = math.sqrt(sum(r * r for r in res) / n)
    return L, b, rms, res


def fit_quad(pts):
    """tau = L + b x + q x^2 (least squares, 3x3 normal equations)"""
    xs = [x for _, x, _ in pts]
    ys = [y for _, _, y in pts]
    S = [[sum(x ** (i + j) for x in xs) for j in range(3)] for i in range(3)]
    t = [sum(y * x ** i for x, y in zip(xs, ys)) for i in range(3)]
    # Gauss
    A = [row[:] + [t[i]] for i, row in enumerate(S)]
    for i in range(3):
        piv = A[i][i]
        for j in range(i, 4):
            A[i][j] /= piv
        for r in range(3):
            if r != i:
                f = A[r][i]
                for j in range(i, 4):
                    A[r][j] -= f * A[i][j]
    L, b, q = A[0][3], A[1][3], A[2][3]
    res = [y - (L + b * x + q * x * x) for x, y in zip(xs, ys)]
    rms = math.sqrt(sum(r * r for r in res) / len(xs))
    return L, b, q, rms


def smooth_floor(c, floor, pn=6.0):
    return (c ** pn + floor ** pn) ** (1.0 / pn)


def kcurve():
    p("## A. k-curve (gat1c), stage-ownership corrected")
    p("k = 2 / 3 / 4 give instances 3/2, 2/2/1, 2/1/1/1 of the 5 stages: the busiest instance sets the window, so the measured C is")
    p("NOT C at k balanced instances. Corrected points: k_eff = 5 / n_max, tau_rec = 5 C / n_max.")
    out = {}
    for name, row in KROWS.items():
        pts = kpoints(row)
        L, b, rms, res = fit_lin(pts)
        Lq, bq, qq, rmsq = fit_quad(pts)
        c5 = row[5]
        lin = {k: (L + b * k) / k for k in range(1, 9)}
        quad = {k: (Lq + bq * k + qq * k * k) / k for k in range(1, 9)}
        # anchor both to the measured C(5)
        lin_r = {k: lin[k] / lin[5] for k in lin}
        quad_r = {k: quad[k] / quad[5] for k in quad}
        flo = FLOOR_SMEM / 0.85
        fl_r = {k: smooth_floor(lin[k] * c5 / lin[5], flo) / smooth_floor(c5, flo) for k in lin}
        p(f"- {name}: points " + ", ".join(f"k{k}->(k_eff {x:.2f}, tau {y:.0f})" for k, x, y in pts))
        p(f"  linear tau = {L:.0f} + {b:.0f} k_eff  (rms {rms:.0f} cyc = {100 * rms / (sum(y for _, _, y in pts) / len(pts)):.1f} %);"
          f" quadratic q = {qq:+.1f} (rms {rmsq:.0f})")
        p(f"  => C(k) = b + L / k: work / contention term b = {b:.0f} cyc, exposed-latency term L/5 = {L / 5:.0f} cyc at k = 5")
        p("  C(k)/C(5): " + "  ".join(f"k{k} lin {lin_r[k]:.3f} quad {quad_r[k]:.3f} floor {fl_r[k]:.3f}" for k in (4, 5, 6, 7, 8)))
        out[name] = dict(L=L, b=b, rms=rms, quad=(Lq, bq, qq, rmsq), lin_ratio=lin_r, quad_ratio=quad_r, floor_ratio=fl_r,
                         points=pts)
    sa = out["SA SRQH 8K H32 (gat1c)"]
    k6 = [sa["quad_ratio"][6], sa["floor_ratio"][6], sa["lin_ratio"][6]]
    k7 = [sa["quad_ratio"][7], sa["floor_ratio"][7], sa["lin_ratio"][7]]
    p(f"- SA SRQH extrapolation: k = 6 -> {min(k6):.3f} .. {max(k6):.3f} (linear {sa['lin_ratio'][6]:.3f});"
      f" k = 7 -> {min(k7):.3f} .. {max(k7):.3f} (linear {sa['lin_ratio'][7]:.3f})")
    need_k = sa["L"] / (TARGET - sa["b"]) if TARGET > sa["b"] else float("inf")
    p(f"- Target 2 389 at today's b ({sa['b']:.0f}) needs L / k <= {TARGET - sa['b']:.0f} -> k >= {need_k:.1f} instances,"
      f" or the exposed latency L cut {100 * (1 - 5 * (TARGET - sa['b']) / sa['L']):.0f} % at k = 5.")
    p(f"- CEN1's 'tau grows only 9 % from k 3 to 5 -> latency-bound per instance' read the k = 3 point uncorrected (2 of 3 instances own")
    p(f"  2 stages). Corrected, tau grows ~linearly with co-running instances: each added instance adds b ~ the record's issue work.")
    out["k6_band"] = (min(k6), sa["lin_ratio"][6], max(k6))
    out["k7_band"] = (min(k7), sa["lin_ratio"][7], max(k7))
    return out


# ------------------------------------------------------------------------------------------------ option ledgers (server side)
def option_ledgers():
    p("")
    p("## B. Server-side removal ledgers (calibrated removal prices; C = cyc / rec / SM; % of C0 = 3 275)")
    res = {}
    lr_items = [
        ("u/w ALU-class (FP32 128 + cvt 128 + int 176 + uniform 36 + branch 4)", 472, "alu"),
        ("u/w HMMA.16816", UW["hmma"], "hmma"),
        ("u/w smem instr (LDS.64 16 + LDSM 48 + STSM 32)", 96, "smem_instr"),
        ("u/w smem wavefronts", UW["wf"], "smem_wf"),
        ("u/w named-barrier rounds (BAR 12 warp-instr = 3 rounds x 4 warps)", 12, "bar"),
        ("server v TMA landing (8 KB) + u dump smem read (8 KB), wf-eq", 128, "tma_wf"),
        ("VRAW wait + U-ring bulk op (~20 instr)", 20, "alu"),
        ("LK8 kd' frame scaling (+12 HMUL2 / warp, ralz1)", -48, "alu"),
    ]
    uin_items = [
        ("u half of u/w ALU-class", 236, "alu"),
        ("u half of HMMA", 64, "hmma"),
        ("u smem instr (LDSM.trans v 16 + STSM u 16)", 32, "smem_instr"),
        ("u smem wavefronts (B frags of v + u stores)", 150, "smem_wf"),
        ("server v TMA landing + u dump read, wf-eq", 128, "tma_wf"),
        ("VRAW wait + U-ring bulk op", 20, "alu"),
        ("T_beta (2 KB) shipped instead: dumper read wf-eq", -16, "tma_wf"),
    ]
    for key, items, cross in (("LR", lr_items, "ralz1 k8+lz / RA+lz = 1.12 / 1.29 -> -13 %; sv1 u/w knock-out share 0.110 (copy 1) [D]"),
                              ("UIN", uin_items, "about half of the RA increment: -5…-7 % by ralz1 / sv1 [D]")):
        rows, tot = ledger(items)
        p(f"### {key}")
        for name, n, k, v in rows:
            p(f"  {name}: n {n}, {k} -> {v[1]:+.1f} C [{v[0]:+.1f}, {v[2]:+.1f}]")
        pct = [-100 * x / C0 for x in tot]
        p(f"  total {tot[1]:.0f} C [{tot[0]:.0f}, {tot[2]:.0f}] = {pct[1]:+.1f} % [{pct[0]:+.1f}, {pct[2]:+.1f}] of the record;"
          f" cross-check: {cross}")
        res[key] = dict(C=tot, pct=pct)
    # adopted bands (ledger x cross-check)
    res["LR"]["adopted"] = (-0.05, -0.10, -0.13)
    res["UIN"]["adopted"] = (-0.02, -0.04, -0.065)
    p("Adopted record deltas (lo-gain, central, hi-gain): LR -5 / -10 / -13 %; UIN -2 / -4 / -6.5 %."
      " (Ledger and the ralz1 / sv1 cross-checks bracket the central.)")
    return res


# ------------------------------------------------------------------------------------------------ chain-side cost
CHAIN = {
    # delta of the chain step (fraction), (lo, central, hi); mechanism: the chain CTA's issue / smem share
    "LR-T": (0.005, 0.015, 0.035),
    "LR-H": (0.02, 0.04, 0.08),
    "UIN": (0.0, 0.003, 0.009),
    "K6": (0.0, 0.0, 0.0),
    "none": (0.0, 0.0, 0.0),
}


def chain_side():
    p("")
    p("## C. Chain-side TC / issue added per chunk (C = 32 tokens), from the hy2 ub constants (N32 17.25 cyc / instr, N128 63.9, SS 40)")
    rows = []
    # LR-T: W^T = kd'^T Tb^T and U^T = v^T Tb^T: M = 128 (d), N = 32 (t), K = 32 (j) -> 2 K-steps each at N32
    tc_t = 2 * 2 * 17.25
    # straight form M64 (rows 32-63 padding), N = 128, K = 32: 2 K-steps at N128 each
    tc_m64 = 2 * 2 * 63.9
    rows.append(("LR-T transposed N32 (4 UTCHMMA)", tc_t, "TMEM 64 cols; LDTM 32 KB + F2FP + STSM.trans 16 KB (~200 warp-instr, 128 wf) on idle prep warps"))
    rows.append(("LR straight M64 N128 (4 UTCHMMA)", tc_m64, "rows 0-31 only in lanes 0-31 -> one warp converts (x4 latency): rejected"))
    rows.append(("LR-H HMMA on chain prep warps", 0.0, "708 warp-instr incl. 128 HMMA, 352 wf per chunk on the chain SM; mma.sync may share the tensor datapath with tcgen05 (unmeasured)"))
    rows.append(("UIN identity pair -> (v, Tb) pair", 2 * 17.25 - 2 * 9.0, "2 SS MMAs N16 -> N32; R-NID: the identity pair costs 0.25-0.9 % of the H16 route"))
    for name, tc, note in rows:
        p(f"- {name}: +{tc:.0f} TC cyc / chunk; {note}")
    p("- Chain TC budget: 417 cyc busy of a 978-1029 cyc step (hy2 / tr1): the LR-T MMAs fit the FIN -> next MMA1-U gap (>= 372 cyc:")
    p("  wake 121 + image 251) if a 2nd issuer waits FIN(t) first; the MMA warp is not touched (DS lesson: runtime descriptors on it +14 %).")
    p("- Adopted chain-step deltas (lo, central, hi): " + "; ".join(f"{k} {v[0]:+.1%} / {v[1]:+.1%} / {v[2]:+.1%}" for k, v in CHAIN.items() if k != "none"))
    return dict(tc_t=tc_t, tc_m64=tc_m64)


# ------------------------------------------------------------------------------------------------ run-level models
# H32 rows: sc1 route T (bnd1 map) x srq1 paired ratio = today's SRQH route
H32 = {2048: (59.15, 0.975, 64), 8192: (166.094, 0.9705, 256), 16384: (303.038, 0.9951, 512), 32768: (593.115, 0.978, 1024)}
I_FIX = 18.7            # fixed cost us: route intercept 20.6 (ceil1) minus about half of SRQH's -3.76 start (srq1 model) [E]
CHAIN_STEP = 0.5218     # us / chunk: the chain-bound H16 route slope = chain-only floor (ilp1 h32_run, ceil1: legs H-independent) [M]
SENS_A = 0.20           # lv2 measured H32 run sensitivity per 1 % record (8K / 16K; 32K 0.13) [M]
SA_RATIO = 0.953        # server-alone / route at 8K H32, pre-SRQH (lz round) [M]
SRQH_SA = 0.916         # SRQH SA / copy-1 SA (srt1 row d) [M]


def smax(a, b, pn):
    return (a ** pn + b ** pn) ** (1.0 / pn)


def h32_params(T, model):
    Tr, srq, L = H32[T]
    Tn = Tr * srq
    s = (Tn - I_FIX) / L
    c = CHAIN_STEP
    if c >= s:
        return dict(Tn=Tn, s=s, c=c, pn=None, sig=None, L=L)
    if model == "A":
        f = L * s / Tn
        w = min(0.95, SENS_A / f)
        pn = math.log(1 - w) / math.log(c / s)
        sig = s * w ** (1.0 / pn)
    else:
        # server-alone step: 0.953 of the pre-SRQH route at 8K, scaled by SRQH's SA ratio; same ratio to s at every T
        s8 = (H32[8192][0] * 0.9705 - I_FIX) / 256
        sig8 = (SA_RATIO * H32[8192][0] - I_FIX) / 256 * SRQH_SA
        sig = s * sig8 / s8
        lo, hi = 1.01, 200.0
        for _ in range(200):
            pn = (lo + hi) / 2
            v = smax(sig, c, pn)
            lo, hi = (pn, hi) if v > s else (lo, pn)
    return dict(Tn=Tn, s=s, c=c, pn=pn, sig=sig, L=L)


def h32_run(T, x, d, model):
    """run-time ratio at H32 T for record change x (fraction, negative = cheaper) and chain-step change d"""
    P = h32_params(T, model)
    if P["pn"] is None:
        return (I_FIX + P["L"] * P["c"] * (1 + d)) / P["Tn"]
    st = smax(P["sig"] * (1 + x), P["c"] * (1 + d), P["pn"])
    return (I_FIX + P["L"] * st) / P["Tn"]


def cp_run(T, x, d=0.0):
    """CP H16 cp2SJ (M48 N2) via h16_price (refit model, router re-pick of N / M); chain-side d enters as T16 x (1 + d)"""
    sys.path.insert(0, str(HERE))
    import h16_price as HP
    P0 = json.loads((HERE / "data" / "fit_cal1_params.json").read_text())["params"]
    base = HP.price(P0, T, 16, [2] * 16)
    c = 1.0 + x
    Q = dict(P0, r_cp=P0["r_cp"] / c, r_route=P0["r_route"] / c)
    if "T16" in Q:
        Q["T16"] = Q["T16"] * (1 + d)
    fixed = HP.price(Q, T, 16, [2] * 16) / base
    best, bo = fixed, "cp2SJ (M48 N2)"
    for name, kw in HP.options(T, 16):
        t = HP.price(Q, T, 16, **kw)
        if t is not None and t / base < best:
            best, bo = t / base, name
    return fixed, best, bo


def run_tables(led, kc):
    p("")
    p("## D. Run level")
    for model in ("A", "B"):
        p(f"- model {model}: " + "; ".join(
            f"{T // 1024}K s {h32_params(T, model)['s']:.4f} sig {h32_params(T, model)['sig']:.4f} p {h32_params(T, model)['pn']:.2f}"
            for T in H32))
    p("- chain floor (record cost -> 0, chain unchanged): " + "  ".join(
        f"{T // 1024}K {h32_run(T, -0.9999, 0.0, 'A'):.3f}" for T in H32))
    k6 = kc["k6_band"]
    opts = {
        "LR-T": (led["LR"]["adopted"], "LR-T"),
        "LR-H": (led["LR"]["adopted"], "LR-H"),
        "UIN": (led["UIN"]["adopted"], "UIN"),
        "K6 (if smem allowed)": ((k6[2] - 1, k6[1] - 1, k6[0] - 1), "K6"),
        "UIN + K6": (((1 + led["UIN"]["adopted"][0]) * k6[2] - 1, (1 + led["UIN"]["adopted"][1]) * k6[1] - 1,
                      (1 + led["UIN"]["adopted"][2]) * k6[0] - 1), "UIN"),
        "LR-T + K6": (((1 + led["LR"]["adopted"][0]) * k6[2] - 1, (1 + led["LR"]["adopted"][1]) * k6[1] - 1,
                       (1 + led["LR"]["adopted"][2]) * k6[0] - 1), "LR-T"),
        "in-place stack (CEN1 list, -4 / -6 / -8 %)": ((-0.04, -0.06, -0.08), "none"),
        "target -27 % (2 389 cyc)": ((-0.27, -0.27, -0.27), "none"),
    }
    table = {}
    hdr = "| option | record % (lo / c / hi gain) | chain % (c) | " + " | ".join(f"H32 {T // 1024}K" for T in H32) + \
          " | CP 8K | CP 16K |"
    p(hdr)
    p("|" + "---|" * (3 + len(H32) + 2))
    for name, ((xlo, xc, xhi), ck) in opts.items():
        dlo, dc, dhi = CHAIN[ck]
        cells = []
        row = {}
        for T in H32:
            # band: worst = least record gain with worst chain, model A; best = most gain, best chain, model B; central = mean of A, B
            worst = max(h32_run(T, xlo, dhi, "A"), h32_run(T, xlo, dhi, "B"))
            best = min(h32_run(T, xhi, dlo, "A"), h32_run(T, xhi, dlo, "B"))
            cen = 0.5 * (h32_run(T, xc, dc, "A") + h32_run(T, xc, dc, "B"))
            cells.append(f"{cen:.3f} [{best:.3f}, {worst:.3f}]")
            row[f"H32_{T}"] = (best, cen, worst)
        for T in (8192, 16384):
            fc, bc, oc = cp_run(T, xc, dc)
            fw, bw, _ = cp_run(T, xlo, dhi)
            fb, bb, ob = cp_run(T, xhi, dlo)
            cells.append(f"{bc:.3f} [{bb:.3f}, {bw:.3f}]" + ("" if oc.startswith("cp2SJ") else f" ({oc})"))
            row[f"CP_{T}"] = (bb, bc, bw, oc)
        p(f"| {name} | {100 * xlo:+.1f} / {100 * xc:+.1f} / {100 * xhi:+.1f} | {100 * dc:+.1f} | " + " | ".join(cells) + " |")
        table[name] = row
    gm = {}
    for name, row in table.items():
        vals = [row[f"H32_{T}"][1] for T in H32]
        gm[name] = math.exp(sum(math.log(v) for v in vals) / len(vals))
    p("- H32 geomean (central): " + "; ".join(f"{k} {v:.4f}" for k, v in gm.items()))
    # chain-cost break-even for LR at 8K H32
    for x in (-0.05, -0.10, -0.13):
        lo, hi = 0.0, 0.2
        for _ in range(60):
            m = (lo + hi) / 2
            r = 0.5 * (h32_run(8192, x, m, "A") + h32_run(8192, x, m, "B"))
            lo, hi = (m, hi) if r < 1.0 else (lo, m)
        p(f"- LR break-even chain inflation at 8K H32 for record {100 * x:+.0f} %: {100 * lo:.1f} %")
    return table, gm


# ------------------------------------------------------------------------------------------------ K6 resource ledger
def k6_ledger():
    p("")
    p("## E. 6th server instance: resource ledger (server CTA; persistent/kernel.py)")
    rows = [
        ("warps", "32 / 32 used, but WG0 (compute, dealloc 24 after its empty role, SRG) and WG2 (24) carry no server work",
         "a 6th instance takes WG0's 4 warps", "OK (verify WG2 / WG0 have no server role left)"),
        ("registers (setmaxnreg pool, per-thread sum over 8 WGs)", "24 + 80 + 24 + 5 x 72 = 488 / 512",
         "24 + 56 + 6 x 72 = 512 (dumper 80 -> 56) or 24 + 80 + 6 x 68 = 512 (prep 72 -> 68, decoration peak 65)",
         "OPEN: dumper peak unmeasured; 68 leaves 3 regs over the decoration peak"),
        ("named barriers", "16; instances use 7 + inst (7-11); 14 = SRG one-shot; 15 = d34 GS (off on 5-instance routes)",
         "one more instance barrier (15, or a chain-role id 1-6 unused on servers)", "OK"),
        ("mbarriers", "stage blocks of 5 ids (MB_QK 0.., GRAW 5.., ...)", "x 6 / 5 re-index (the dsp4 R6 PkdStorage4 precedent, < 1 KB)",
         "OK (code exists for chain-CTA R6 / I6, bit-rotted)"),
        ("TMEM", "Gram windows 5 x 32 at 256-415; ~352 cols idle on servers", "window 6 at 416-447", "OK"),
        ("smem", "231.9 / 232.4 KB: arena 5 x 40 KB = 200 KB + s_out 16 KB (servers: lz X table 5 KB + stamps) + side arrays ~9.6 KB + mbar 1 KB",
         "6 x 40 KB = 240 KB > 232.4 KB cap even with s_out and the side arrays gone",
         "BLOCKED: needs the stage <= ~34 KB"),
    ]
    for r in rows:
        p(f"- {r[0]}: today {r[1]}; needed {r[2]}; -> {r[3]}")
    p("- Why the stage is 40 KB: qd 8 | kd (w under RAH) 8 | ft 8 | GCS 8 (gcs scratch, then Gram image / F_q / inv' (R_D under LZD))")
    p("  | V slot 8. With HALF off (route P4_ = 0) the gcs scratch spans GCS + V before TAB; after TAB the V slot holds v(ci) then u.")
    p("  The pre-HALF/pre-RAH k8 stage was 32 KB (dsp7 I6 fitted 6 stages: 233 112 B naive, 664 B over, fixed by moving rf).")
    p("- A 34 KB server stage needs BOTH: (i) HALF on the SRQH server copy (gcs scratch 16 rows = 8 KB, the dsp4 path, cost unmeasured")
    p("  on SRQH), and (ii) no v / u in the server stage (LR or UIN). UIN still needs T_beta (2 KB) in the record while LZD's R_D")
    p("  overwrites inv' -> 36 KB stage -> 6 x 36 KB = 216 KB + side arrays + lz X > the server's 221 KB (arena + s_out) by ~5 KB.")
    p("  LR (LK8 servers: LZD off, inv' kept) fits at 34 KB: 6 x 34 816 = 208 896 B <= arena 204 800 + s_out head 8 192 (lz X moved")
    p("  to the s_out tail), 4 KB slack; the 6th stage's side arrays (gt / rf / bt / beta, ~1.8 KB) go into stage slack + s_out tail.")
    return rows


# ------------------------------------------------------------------------------------------------ reachability
def reach(kc, led):
    p("")
    p("## F. Reachability of 2 389 cyc (1.33 us.SM)")
    sa = kc["SA SRQH 8K H32 (gat1c)"]
    L, b = sa["L"], sa["b"]
    scale = C0 / ((L + 5 * b) / 5)
    p(f"- Decomposition C(k) = b + L / k, anchored at C(5) = {C0:.0f}: b = {b * scale:.0f}, L / 5 = {L * scale / 5:.0f} cyc")
    stacks = []
    inpl = 0.94       # realistic in-place stack (CEN1 -8 % listed; lv2 / smr1 measured RPH -1.3, DN2 0, SPB ~0) [E]
    lr = 1 + led["LR"]["adopted"][1]
    uin = 1 + led["UIN"]["adopted"][1]
    k6 = kc["k6_band"][1]
    k7 = kc["k7_band"][1]
    for name, f in (("today", 1.0), ("in-place stack (-6 %)", inpl), ("+ UIN", inpl * uin), ("+ LR (instead of UIN)", inpl * lr),
                    ("+ LR + K6 (needs HALF)", inpl * lr * k6), ("+ LR + K7 (infeasible: regs / smem)", inpl * lr * k7),
                    ("LR + K6, optimistic ends", 0.92 * 0.87 * kc["k6_band"][0])):
        c = C0 * f
        p(f"- {name}: {c:.0f} cyc = {c / F_GHZ / 1e3:.2f} us.SM ({100 * (f - 1):+.0f} %)")
        stacks.append((name, c))
    p(f"- Floors at today's op counts: issue {FLOOR_ISSUE:.0f}, smem {FLOOR_SMEM:.0f} wf-eq (100 %); with LR: issue"
      f" {FLOOR_ISSUE - UW['instr'] / 4:.0f}, smem {FLOOR_SMEM - UW['wf'] - 128:.0f}")
    return stacks


def wide_heads():
    """ralz1 §3 crude route-mode model (pre-SRQH constants, H32-calibrated; its error exceeds small margins): T/chunk = max(chain,
    H C_srv / (148 - H)).  LR = the lzRA chain (+ chain-side delta) fed by k8+lz records."""
    p("")
    p("## G. Where LR's real value would be: the RA-off band (H >= ~36, B > 1 with many chains) -- crude ralz1 route-mode model")
    ch = dict(lzRA=1150, k8lz=1370)
    cs = dict(lzRA=4000, k8lz=3478)
    res = {}
    for H in (24, 32, 36, 40, 44, 48, 56, 64):
        t = {k: max(ch[k], H * cs[k] / (148 - H)) for k in ch}
        best = min(t, key=t.get)
        lr = {d: max(ch["lzRA"] * (1 + d), H * cs["k8lz"] / (148 - H)) for d in (0.005, 0.015, 0.035)}
        res[H] = (best, t[best], lr)
        p(f"- H{H}: today's best {best} {t[best]:.0f} cyc/chunk; LR (chain +0.5 / +1.5 / +3.5 %) "
          + " / ".join(f"{lr[d] / t[best]:.3f}" for d in lr))
    return res


def main():
    p("# str1 model output (models/prep_structure.py; $0)")
    kc = kcurve()
    led = option_ledgers()
    chain_side()
    table, gm = run_tables(led, kc)
    k6_ledger()
    stacks = reach(kc, led)
    wide = wide_heads()
    OUTD.mkdir(exist_ok=True); (OUTD / "prep_structure.txt").write_text("\n".join(OUT) + "\n")
    js = dict(kcurve={k: {kk: vv for kk, vv in v.items() if kk != "points"} if isinstance(v, dict) else v for k, v in kc.items()},
              ledgers=led, chain=CHAIN, run=table, h32_geomean=gm, stacks=stacks, wide=wide)
    (OUTD / "prep_structure.json").write_text(json.dumps(js, indent=1, default=str))


def selftest():
    assert owners(2) == [3, 2] and owners(3) == [2, 2, 1] and owners(4) == [2, 1, 1, 1] and owners(5) == [1] * 5
    pts = kpoints({1: 1000, 5: 400})
    assert abs(pts[1][2] - 2000) < 1e-9
    L, b, rms, _ = fit_lin([(1, 1, 3.0), (2, 2, 5.0), (3, 3, 7.0)])
    assert abs(b - 2) < 1e-9 and abs(L - 1) < 1e-9 and rms < 1e-9
    for model in ("A", "B"):
        assert abs(h32_run(8192, 0.0, 0.0, model) - 1.0) < 1e-6, model
        assert h32_run(8192, -0.1, 0.0, model) < 1.0
        assert h32_run(8192, 0.0, 0.02, model) > 1.0
    a = h32_params(8192, "A")
    sens = (h32_run(8192, -0.01, 0, "A") - 1) / -0.01
    assert abs(sens - SENS_A) < 0.01, sens
    print("str1 selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
