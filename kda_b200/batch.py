"""B > 1 (varlen, cu_seqlens) router: which arm runs a batch of sequences (lens, H, h0).  Pure python, host-only, no GPU sync.

The decision of the research router of 11-30 (route steps 1-7), frozen here; tests/test_batch.py checks it decision for decision
against that router (tests/ref/batch.json.gz: the scoreboard rows + the measured-table keys + 220 seeded length profiles x H 4-96 x h0
modes).  h0 is a bool here: a state tensor is passed (random, zero or mixed rows) or not (absent).

  route(lens, H, h0=True)                        the default: steps 1-6 (route_t0), then step 7 = the tail rule (route_tail)
  route(lens, H, h0, brule="t0")                 steps 1-6 only (env KDA_BRULE=t0|tail switches the default)
  route(lens, H, h0, ws=0, c_base="k8", rah=False, table=False)   every older choice stays reachable by knob

Steps (t0):
  1. a measured batch shape (F35 scoreboard): its best-of-ours arm, else
  2. the pre-registered hybrid: idle SMs = 148 - B H < 40 -> k8; chains <= 52 -> r5 'x5mn' (W3 at 24-40 chains), 53-68 -> r4 'x4m',
     69-84 -> r3 'x3mn', else r2 'x2m' (W2); the D34-tested 2 x 8K H32 -> x4m_w2;
  3. a k8-base hybrid gets the warm-start stage WS J0 = ws (x4m_w2 -> x4mq1_w2);
  4. k8 becomes c_base (k8dhs);
  5. an r5 WS hybrid becomes its RA twin rah_<hybrid> when the modelled server load rho < 0.9;
  6. a measured batch shape's adopted arm (F42 table) overrides 1-5.
Step 7 (tail rule; B > 1 with the default knobs): a fluid model over the batch's length profile prices the WS hybrids r 5 / 4 / 3 / 2 and
the RA arm rahWTME_x5mnq1_w<RA_DEPTH> (the t0 arm's rah_ -> rahWTME_) and flips the t0 arm only on a predicted gain >= MARGIN; a step-6
table arm that differs from the step 1-5 arm is kept.  The MR RA arms (rahWTME_x5rnq1_w3 / _w4) are off unless ALLOW_MR or env
KDA_BRULE_MR=1.
PKH (packed hybrid, after steps 1-7; B > 1): route(..., pkh=) / env KDA_PKH / PKH_DEFAULT_ON (on since pkh2) flips a k8dhs row (idle SMs
< 40) to route:pkh<m>_x5mnq1_w2 on a predicted gain >= PKH_MARGIN; its hybrid-domain extension (pkh3: route(..., pkh_hyb=) / env
KDA_PKH_HYB / PKH_HYB_ON) does the same on a default-knob WS / RA hybrid row, priced against the pick's tail-rule fluid model.
KDA_PKH=0 turns both off (route() == the pre-PKH router); KDA_PKH_HYB=0 turns off the extension alone (route() == the pkh2 router).
PKH-RAH (pkh4, PKH stage 2; ON for the box-measured H only: PKH_RA_ON True, PKH_RA_H (8, 16, 24) after pkh4a1 / pkh4a2 / pkh4b, env KDA_PKH_RA_H sets
it, env KDA_PKH_RA 1 / 0 forces it on for every H / off, route(..., pkh_ra=)): on top of the PKH result, a default-knob row flips to
route:pkh<m>_rahWTME_x5mnq1_w3 on a predicted gain >= PKH_RA_MARGIN over the modelled time of that result's arm.  KDA_PKH_RA=0 ->
route() == the pre-pkh4 router (fc2c9e7); KDA_PKH=0 turns it off with the rest of PKH.

Note: the k8 family, the WS hybrids and the RA arms need every sequence to be a whole number of 64-token chunks.  This module
reproduces the research router, which does not check that; the package does (arms.route_batch): any call with a length that is not a
multiple of 64 and no measured row goes to k8bet, the arm measured on the unaligned rows (8 x 1000), before this router is asked."""
import os
import re

N_SM = 148
# ------------------------------------------------------------------------------------------------ steps 1-6 (route_t0)
NAME = re.compile(r"^(?P<b>[xbs])(?P<r>[1-5])(?P<L>[mrge])(?P<n>n?)(?P<x>[tfjd]?)(?:_w(?P<D>\d+))?(?:_g(?P<G>\d+))?$")
WSN = re.compile(r"^(?P<core>[xbs][1-5][mrge]n?[tfjd]?)q(?P<J>[1-3])(?P<tail>(?:_w\d+)?(?:_g\d+)?)$")
D_MAX = 8
D34_TESTED = {(1, 8192, 32): "x5rn_w3", (1, 8192, 48): "x5rn_w3", (1, 4096, 32): "x5rn_w4", (1, 16384, 32): "x5rn_w4",
              (1, 8192, 16): "x5mn_w3", (2, 8192, 32): "x4m_w2"}
# step 1: the F35 scoreboard's best-of-ours arm per measured batch shape (B > 1 keys; (lens, H, h0))
F35_TABLE = {
    ((512,) * 16, 96, True): "k8", ((1024,) * 8, 8, True): "x4m_w2", ((1024,) * 8, 32, True): "k8", ((1024,) * 8, 96, True): "k8",
    ((1024, 3072, 4096), 16, True): "x5mn_w2", ((2048,) * 4, 16, False): "x4m_w2", ((2048,) * 4, 16, True): "x4m_w2",
    ((2048,) * 4, 64, True): "k8", ((4096, 2048, 1024, 512, 512), 96, True): "k8", ((4096, 4096), 16, False): "x5mn_w3",
    ((4096, 4096), 16, True): "x5mn_w3", ((4096, 4096), 32, True): "x4m_w2", ((4096, 4096), 96, True): "k8",
    ((4224, 4928, 1344, 5888), 16, True): "x4m_w2", ((8192, 8192), 32, True): "x4m_w2", ((8192, 8192), 64, True): "k8"}
# step 6: the F42 adoption table (B > 1 keys)
F42_TABLE = {
    ((512,) * 16, 96, True): "k8dhs", ((1024,) * 8, 8, True): "x4mq1_w2", ((1024,) * 8, 32, True): "k8dhs",
    ((1024,) * 8, 96, True): "k8dhs", ((1024, 3072, 4096), 16, True): "x5mnq1_w2", ((2048,) * 4, 16, False): "x4mq1_w2",
    ((2048,) * 4, 16, True): "x4mq1_w2", ((2048,) * 4, 64, True): "k8dhs", ((4096, 2048, 1024, 512, 512), 96, True): "k8dhs",
    ((4096, 4096), 16, False): "rah_x5mnq1_w3", ((4096, 4096), 16, True): "rah_x5mnq1_w3", ((4096, 4096), 32, True): "x4mq1_w2",
    ((4096, 4096), 96, True): "k8dhs", ((4224, 4928, 1344, 5888), 16, True): "x4mq1_w2", ((8192, 8192), 32, True): "x4mq1_w2",
    ((8192, 8192), 64, True): "k8dhs"}
SRV_REC_PER_US = 0.667          # server prep: records / us / SM
DELTA = 0.175                   # RAH server cost
RA_PERIOD = ((16, 0.619), (32, 0.666), (48, 0.689))   # RA chunk period (us) vs chains
RHO_MAX = 0.9
RAH_PFX = "rah_"


def _valid_v2(core_tail):
    """an arms grammar v2 hybrid name the knob table accepts (stock has no GPF-off 'n'; 1 <= D <= 8)"""
    m = NAME.match(core_tail)
    if not m or (m.group("b") == "s" and m.group("n")):
        return None
    D = int(m.group("D") or 2)
    return m if 1 <= D <= D_MAX else None


def hyb_rule(nch, sm=N_SM):
    """-> primary hybrid arm or None (idle SMs < 40: no hybrid)"""
    if sm - nch < 40:
        return None
    base = "x5mn" if nch <= 52 else "x4m" if nch <= 68 else "x3mn" if nch <= 84 else "x2m"
    if base == "x5mn" and 24 <= nch <= 40:
        return "x5mn_w3"
    return base + "_w2"


def hyb_primary(lens, H, sm=N_SM):
    p = hyb_rule(len(lens) * H, sm)
    if p is None:
        return None
    key = (len(lens), lens[0], H) if len(set(lens)) == 1 else None
    if key in D34_TESTED:
        return D34_TESTED[key]
    return p


def with_ws(arm, j=1):
    """the WS twin of a v2 hybrid name (x5rn_w3 -> x5rnq1_w3); other names unchanged"""
    if not arm or WSN.match(arm) or not NAME.match(arm):
        return arm
    if NAME.match(arm).group("x") in ("d", "j"):
        return arm
    core = arm.split("_")[0]
    return core + f"q{j}" + arm[len(core):]


def rah_of(name):
    """the RA twin of a WS r5 v2 hybrid (all five instances served, WS on, no RA knob yet), else None"""
    if not isinstance(name, str) or name.startswith(RAH_PFX):
        return None
    m = WSN.match(name)
    if not m or m.group("core")[-1] in "dj" or not _valid_v2(m.group("core") + m.group("tail")):
        return None
    return RAH_PFX + name if m.group("core")[1] == "5" else None


def ra_period(nch):
    pts = RA_PERIOD
    if nch <= pts[0][0]:
        return pts[0][1]
    for (a, pa), (b, pb) in zip(pts, pts[1:]):
        if nch <= b:
            return pa + (pb - pa) * (nch - a) / (b - a)
    return pts[-1][1]


def rah_load(lens, H, sm=N_SM):
    """modelled RAH server load rho (steady state)"""
    nch = len(lens) * H
    srv = sm - nch
    if srv <= 0:
        return float("inf")
    return (nch / ra_period(nch)) / (srv * SRV_REC_PER_US / (1.0 + DELTA))


def route_t0(lens, H, h0=True, ws=1, c_base="k8dhs", rah=True, table=True):
    """steps 1-6"""
    key = (tuple(int(x) for x in lens), int(H), bool(h0))
    if key in F35_TABLE:
        arm0, why = F35_TABLE[key], "measured best-of-ours (F35)"
    else:
        p = hyb_primary(list(key[0]), H)
        arm0, why = (p, "pre-registered hybrid") if p is not None else ("k8", "C (idle SMs < 40)")
    arm = arm0
    if ws and NAME.match(arm) and arm[0] == "x" and _valid_v2(arm):
        arm = with_ws(arm, ws)
        why += f"; WS J0 = {ws}"
    if arm == "k8" and c_base != "k8":
        arm = c_base
        why += f"; C base {c_base}"
    f41 = arm
    rho = None
    if rah and rah_of(arm):
        rho = rah_load(lens, H)
        if rho < RHO_MAX:
            arm = rah_of(arm)
            why += f"; RAH (server load {rho:.2f} < {RHO_MAX})"
        else:
            why += f"; no RAH (server load {rho:.2f} >= {RHO_MAX})"
    if table and key in F42_TABLE and F42_TABLE[key] != arm:
        arm = F42_TABLE[key]
        why += f"; measured: {arm}"
    return dict(arm=arm, f41_arm=f41, f35_arm=arm0, rho=rho, why=why)


# ------------------------------------------------------------------------------------------------ step 7 (tail rule)
BRULES = ("t0", "tail")
DEFAULT_RULE = "tail"
MARGIN = 0.01
RA_DEPTH = 3
R_SET = (5, 4, 3, 2)
ALLOW_RA = True
ALLOW_R = True
ALLOW_MR = False
MR_DEPTHS = (3, 4)
MR_RW = 0.7028
MR_CUT = 0.36
REC_TOUCHED = 31296
L2_LIMIT_MB = 30.0
NAME_R = {5: "x5mnq1", 4: "x4mq1", 3: "x3mnq1", 2: "x2mq1"}
WE = "rahWTME_"
CM = [(16, 1.000), (32, 1.016), (48, 1.076), (64, 1.199), (80, 1.269), (96, 1.384)]
FIT = {"b_off": 0.7725, "b_on": 0.7146, "c_off": 1.3907, "c_on": 2.1031, "st_off": 10.1729, "st_on": 12.277, "lat_off": 0.8606,
       "lat_on": 1.1152, "p_self": 0.4107, "we": 0.9808}


def cm(n):
    if n <= CM[0][0]:
        return CM[0][1]
    for (m0, c0), (m1, c1) in zip(CM, CM[1:]):
        if n <= m1:
            return c0 + (c1 - c0) * (n - m0) / (m1 - m0)
    (m0, c0), (m1, c1) = CM[-2], CM[-1]
    return c1 + (c1 - c0) * (n - m1) / (m1 - m0)


def phases(lens, H, chunk=32):
    """[(steps, active chains)] of a varlen batch: sorted breakpoints"""
    ch = sorted(-(-x // chunk) for x in lens)
    out, prev, B = [], 0, len(ch)
    for i, L in enumerate(ch):
        if L > prev:
            out.append((L - prev, (B - i) * H))
            prev = L
    return out


def predict(lens, H, ra, r, D, th):
    """modelled us of arm (ra in off / rah / we, r servers' instance count, ring depth D); None without servers"""
    N = len(lens) * H
    S = N_SM - N
    if S <= 0:
        return None
    on = ra != "off"
    if on and r != 5:
        return None
    b = th["b_on"] * (th["we"] if ra == "we" else 1.0) if on else th["b_off"]
    c = th["c_on"] if on else th["c_off"]
    lat = th["lat_on"] if on else th["lat_off"]
    f = r / 5.0
    t = th["st_on"] if on else th["st_off"]
    for k, n in phases(lens, H):
        t += k * max(b * cm(n) / cm(32) + (1 - f) * th["p_self"], f * n / S * c, lat / D)
    return t


def footprint_mb(nch, r, D):
    return REC_TOUCHED * D * nch * r / 1e6


def old_depth(r, nch):
    return 3 if (r == 5 and 24 <= nch <= 40) else 2


def parse(arm):
    """'x5mnq1_w3' / 'rahWTME_x5mnq1_w2' / 'rah_x4mq1_w2' -> (ra, r, D) or None; 'rahWTME_x5rnq1_w3' -> ('wemr', 5, 3)"""
    ra = "off"
    for pfx, k in ((WE, "we"), ("rah_", "rah")):
        if arm.startswith(pfx):
            ra, arm = k, arm[len(pfx):]
    if not (arm.startswith("x") and "q1_w" in arm and arm[1].isdigit()):
        return None
    if ra == "we" and arm.startswith("x5rnq1_w"):
        ra = "wemr"
    return ra, int(arm[1]), int(arm.split("_w")[1])


def name(ra, r, D):
    if ra == "wemr":
        return f"{WE}x5rnq1_w{D}"
    return (WE if ra == "we" else "rah_" if ra == "rah" else "") + f"{NAME_R[r]}_w{D}"


def allow_mr():
    return ALLOW_MR or os.environ.get("KDA_BRULE_MR") == "1"


def mr_ratio(lens, H, D, th, rw=None):
    rw = MR_RW if rw is None else rw
    S = N_SM - len(lens) * H
    b = th["b_on"] * th["we"]
    t_mn = t_mr = th["st_on"]
    for k, n in phases(lens, H):
        base = max(b * cm(n) / cm(32), n / S * th["c_on"], th["lat_on"] / D)
        t_mn += k * max(base, rw)
        t_mr += k * max(base, rw * (1 - MR_CUT))
    return t_mr / t_mn


def price(lens, H, c, th):
    if c[0] == "wemr":
        t = predict(lens, H, "we", c[1], c[2], th)
        return None if t is None else t * mr_ratio(lens, H, c[2], th)
    return predict(lens, H, c[0], c[1], c[2], th)


def candidates(lens, H):
    nch = len(lens) * H
    out = []
    for r in (R_SET if ALLOW_R else ()):
        D = old_depth(r, nch)
        if footprint_mb(nch, r, D) >= L2_LIMIT_MB and D > 2:
            D = 2
        if footprint_mb(nch, r, D) < L2_LIMIT_MB:
            out.append(("off", r, D))
    if ALLOW_RA and 5 in R_SET:
        D = RA_DEPTH
        while D > 2 and footprint_mb(nch, 5, D) >= L2_LIMIT_MB:
            D -= 1
        if footprint_mb(nch, 5, D) < L2_LIMIT_MB:
            out.append(("we", 5, D))
    if ALLOW_RA and 5 in R_SET and allow_mr():
        for D in MR_DEPTHS:
            if footprint_mb(nch, 5, D) < L2_LIMIT_MB:
                out.append(("wemr", 5, D))
    return out


def tail_rule(lens, H, r0, th=None):
    """the tail rule on the steps 1-5 result r0 -> dict(arm, why, pred_ratio)"""
    th = th or FIT
    a0 = r0["arm"]
    if a0.startswith("rah_"):
        a0 = WE + a0[4:]
    out = dict(arm=a0, why=r0["why"], pred_ratio=None)
    p0 = parse(a0)
    if p0 is None:
        out["why"] += "; tail rule: t0 arm is not a hybrid (kept)"
        return out
    cands = candidates(lens, H) if ALLOW_R else [c for c in candidates(lens, H) if c[1] == p0[1] or c[0] != "off"]
    pred = {}
    for c in cands + [p0]:
        t = price(lens, H, c, th)
        if t is not None:
            pred[name(*c)] = t
    best = min(pred, key=pred.get)
    t0p = pred[name(*p0)] if name(*p0) in pred else pred.get(a0)
    if best != a0 and pred[best] <= (1 - MARGIN) * t0p:
        out["arm"] = best
        out["why"] += f"; tail rule: {best} pred {pred[best] / t0p:.3f} x t0 arm {a0}"
    else:
        out["why"] += f"; tail rule keeps {a0} (best {best} {pred[best] / t0p:.3f})"
    out["pred_ratio"] = round(pred[out["arm"]] / t0p, 4)
    return out


def arm_of(name):
    """the arms.json route arm name (without 'route:') that runs a router decision.  Steps 1-6 name the RA twin of an r5 WS hybrid
    'rah_<hybrid>' (step 5 rah_of, and the F42 table's rah_x5mnq1_w3): the research router's name, which has no arm of its own; the
    package runs it as the adopted RA arm rahWTME_<hybrid>, the tail rule's own map (tail_rule: rah_ -> rahWTME_) and the arm
    routes_old.json runs on the F42 rows (2 x 4096 H16 random / absent: route:rahWTME_x5mnq1_w3).  U3 (12-05): before this, env
    KDA_BRULE=t0 (and a step-6 table override under the tail rule) returned rah_x5mnq1_w2 / _w3 -> no arm -> make_call KeyError.
    route() itself is unchanged (tests/test_batch.py compares its names with the reference decisions); every other name as is."""
    if isinstance(name, str) and name.startswith(RAH_PFX):
        return WE + name[len(RAH_PFX):]
    return name


def brule_of(brule=None):
    rule = brule or os.environ.get("KDA_BRULE") or DEFAULT_RULE
    assert rule in BRULES, rule
    return rule


def route_tail(lens, H, h0=True, table=True):
    """step 7 on top of steps 1-6 (default knobs); a step-6 table arm that differs from the steps 1-5 arm is kept"""
    r0 = route_t0(lens, H, h0, table=False)
    key = (tuple(int(x) for x in lens), int(H), bool(h0))
    if table and key in F42_TABLE and F42_TABLE[key] != r0["arm"]:
        out = route_t0(lens, H, h0, table=True)
        out.update(brule="tail", t0_arm=out["arm"], pred_ratio=None)
        out["why"] += "; tail rule: measured arm kept"
        return out
    t = tail_rule(list(lens), H, r0)
    out = dict(r0)
    out.update(arm=t["arm"], brule="tail", t0_arm=r0["arm"], pred_ratio=t["pred_ratio"], why=t["why"])
    return out


# ------------------------------------------------------------------------------------------------ PKH (packed hybrid; on since pkh2)
# Where steps 1-7 end on k8 / k8dhs because idle SMs < 40 (hyb_rule None), PKH packs the B H chains as whole chains (LPT) onto m chain
# CTAs and serves them from the other 148 - m SMs (P32_ bit 6, arms route:pkh<m>_x5mnq1_w2; persistent since U3).  Priced with the tail rule's
# fluid model on the PKH packing (predict_pkh) against a k8dhs fluid fit (predict_k8); flips only on a predicted gain >= PKH_MARGIN.
# On with route(..., pkh=True), env KDA_PKH=1, ALLOW_PKH or PKH_DEFAULT_ON (env KDA_PKH=0 forces it off); off, route() returns exactly
# what it returned before PKH.  The hybrid-domain extension (pkh3, PKH_HYB_ON / KDA_PKH_HYB) is below pkh_rule's helpers.
ALLOW_PKH = False
PKH_DEFAULT_ON = True               # ON since round pkh2 (12-05: G clean, mix8k:16 0.696 / :24 0.939, 6 flips confirmed, 4 keeps right); env KDA_PKH=0 forces it off
PKH_MS = (32, 40, 48, 56, 64)       # chain-CTA counts with an arms.json entry route:pkh<m>_x5mnq1_w<PKH_D>
PKH_D = 2
PKH_MARGIN = 0.04                   # pkh2 refit (12-05): a predicted gain >= 4 % flips (user 12-05: mix8k H24 0.936 x k8dhs is worth it)
PKH_MIN_SRV = 16                    # = hyplan32.MIN_SRV
PKH_MAX_CHAINS = 2048               # = hyplan32.PKH_MAX_PIECES (the DUMP base table below the header)
PIECE_OVERHEAD = 3                  # = forward.PIECE_OVERHEAD
# pkh2 refit of the PKH term on 15 same-harness points: pkh1's 13 PKH arms + its ctrlB x5mnq1_w2 + axes1's A2 16K H8 x5mnq1_w2 (one chain
# per CTA = PKH with m = chains): meas / pred 0.972 .. 1.084 (rms 5.0 %) -> 0.968 .. 1.030 (rms 1.7 %) (ksc/plan/mixed/pkh_work/pkhfit2.py,
# record results/pkh2/gates/refit.txt), two physical terms on top of the tail rule's WS step:
PKH_PIECE = 1.6                     # chain-side piece switch (final state out, next h0 in, ring restart): chunk steps per chain piece on
#                                     top of the planner's PIECE_OVERHEAD (the planner's LPT assignment is kept; only durations change)
PKH_Q = 13.5                        # soft max (a^q + s^q)^(1/q) of chain step a vs server step s: ring queueing near server load 1
# k8dhs: k8's whole-chain LPT over min(B H, 148) CTAs -> phases (steps, active CTAs); t = a + b sum steps (1 + g (active - 16) / 132).
# pkh2 refit: routes_old.json's 11-22 k8dhs rows + the same-harness (CUDA graph, rotated rounds) pkh1 / axes1 k8dhs medians, a shape
# re-measured in that harness replacing its 11-22 value (13 rows; meas / pred: same-harness 6 rows 0.919 .. 1.023, was 0.905 .. 1.005;
# all rows 0.919 .. 1.127, was 0.905 .. 1.104; ksc/plan/mixed/pkh_work/k8fit4.py / .json).  Was k8fit3 {a -1.356, b 1.3504, g 0.2393}.
K8FIT = {"a": -1.5449, "b": 1.3152, "g": 0.2578}


def pkh_on(pkh=None):
    """the PKH branch: an explicit pkh argument wins, then env KDA_PKH (1 on / 0 off), then ALLOW_PKH or PKH_DEFAULT_ON"""
    if pkh is not None:
        return bool(pkh)
    env = os.environ.get("KDA_PKH")
    if env in ("0", "1"):
        return env == "1"
    return ALLOW_PKH or PKH_DEFAULT_ON


def pkh_name(m, D=PKH_D):
    return f"pkh{int(m)}_x5mnq1_w{int(D)}"


def _lpt_slots(costs, nslots):
    """forward._lpt's (loads, pieces) per slot (pure python)"""
    import heapq
    heap = [(0, s) for s in range(nslots)]
    heapq.heapify(heap)
    loads, pieces = [0] * nslots, [0] * nslots
    for c in sorted(range(len(costs)), key=lambda c: (-costs[c], c)):
        load, s = heapq.heappop(heap)
        loads[s] = load + costs[c]
        pieces[s] += 1
        heapq.heappush(heap, (loads[s], s))
    return loads, pieces


def _lpt_loads(costs, nslots):
    """forward._lpt's loads (pure python)"""
    return _lpt_slots(costs, nslots)[0]


def packed_phases(lens, H, m, chunk=32, pp=0.0):
    """[(steps, busy CTAs)] of whole chains LPT-packed onto min(m, B H) CTAs (cost chunks + PIECE_OVERHEAD per chain); pp: extra steps
    per chain piece in the CTA durations (the planner's assignment is kept)"""
    ch = [-(-int(x) // chunk) for x in lens for _ in range(H)]
    G = max(1, min(int(m), len(ch)))
    loads, pieces = _lpt_slots([c + PIECE_OVERHEAD for c in ch], G)
    loads = sorted(L + pp * n for L, n in zip(loads, pieces)) if pp else sorted(loads)
    out, prev = [], 0
    for i, L in enumerate(loads):
        if L > prev:
            out.append((L - prev, G - i))
            prev = L
    return out


def predict_k8(lens, H):
    """modelled k8dhs us (K8FIT on k8's whole-chain LPT over min(B H, 148) CTAs)"""
    k = K8FIT
    return k["a"] + sum(s * k["b"] * (1 + k["g"] * (n - 16) / 132) for s, n in packed_phases(lens, H, N_SM))


def predict_pkh(lens, H, m, D=PKH_D, th=None, pp=None, q=None):
    """modelled us of PKH with m chain CTAs (the tail rule's WS step on the packed phases: chain step a = b cm(n) / cm(32), server supply
    s = n / S c, ring latency lat / D; all five instances served), with the pkh2 terms: pp (PKH_PIECE) steps per chain piece in the CTA
    durations, soft max (a^q + s^q)^(1/q) (PKH_Q); None when it cannot run"""
    th = th or FIT
    pp = PKH_PIECE if pp is None else pp
    q = PKH_Q if q is None else q
    nch = len(lens) * H
    m = min(int(m), nch)
    S = N_SM - m
    if S < PKH_MIN_SRV or nch > PKH_MAX_CHAINS:
        return None
    t = th["st_off"]
    for k, n in packed_phases(lens, H, m, pp=pp):
        a, s = th["b_off"] * cm(n) / cm(32), n / S * th["c_off"]
        t += k * max((a ** q + s ** q) ** (1.0 / q) if q else max(a, s), th["lat_off"] / D)
    return t


def _pkh_preds(lens, H, nch):
    """{m: predict_pkh} over PKH_MS (m < chains: packing; ring footprint under the L2 limit; enough servers)"""
    preds = {}
    for m in PKH_MS:
        if m >= nch or footprint_mb(m, 5, PKH_D) >= L2_LIMIT_MB:
            continue
        t = predict_pkh(lens, H, m, PKH_D)
        if t is not None:
            preds[m] = round(t, 2)
    return preds


# pkh3 (12-05): the hybrid-domain extension.  A B > 1 row whose default-knob pick is a WS hybrid (x5mn / x4m / x3mn / x2m, any _w / q1)
# or an RA hybrid (rahWTME_* from the tail rule, rah_* from a table) has one chain per chain CTA: with r < 5 too few servers, and the SMs
# of short chains idle once they finish.  PKH packs the chains onto m CTAs and serves them from 148 - m SMs.  The pick is priced with
# the tail rule's own fluid model (price(): the WS / RA step, FIT; RA with its b_on / c_on / we terms), the PKH arms with predict_pkh, and
# the row flips on a predicted gain >= PKH_HYB_MARGIN.  Validated on the pkh2 probe rows (same session, H16 mixed h0): predicted /
# measured PKH : route = cp8a 0.973 / 0.966 (keep), cp8b 0.846 / 0.845, cp16 0.825 / 0.825 (ksc/plan/mixed/pkh_work/pkh3_fit.py).
# On the 2 522 recorded B > 1 rows it flips 170 (x5mn 25, x4m 73, x3mn 40, x2m 32; RA 0: best 0.972; table rows 0; ksc/plan/mixed/pkh_work/
# pkh3_census.py).  Switch: PKH_HYB_ON, env KDA_PKH_HYB (1 on / 0 off), route(..., pkh_hyb=); off -> exactly the pkh2 router (k8dhs-
# domain PKH only).  KDA_PKH=0 turns all of PKH off (this extension included).  OFF until round pkh3 (results/pkh3/PREREG_PKH3.md §6
# ADOPT-HYB); the coordinator flips it.
PKH_HYB_ON = True    # ON since round pkh3b (12-05: G PASS; 7 flips confirmed 0.76-0.92 x route, 5 keeps right, model median 0.999); env KDA_PKH_HYB=0 forces it off
PKH_HYB_MARGIN = PKH_MARGIN         # same 4 % rule as the k8dhs domain


def pkh_hyb_on(pkh_hyb=None):
    """the hybrid-domain extension: an explicit pkh_hyb argument wins, then env KDA_PKH_HYB (1 on / 0 off), then PKH_HYB_ON"""
    if pkh_hyb is not None:
        return bool(pkh_hyb)
    env = os.environ.get("KDA_PKH_HYB")
    if env in ("0", "1"):
        return env == "1"
    return PKH_HYB_ON


def hyb_price(lens, H, arm):
    """the tail rule's fluid-model price (us, FIT) of a WS / RA hybrid route arm; None for anything else"""
    if not isinstance(arm, str) or arm.startswith("pkh"):
        return None
    p = parse(arm)
    return None if p is None else price(lens, H, p, FIT)


def pkh_rule(lens, H, r0, hyb=False):
    """PKH on top of a route() result r0: a k8 / k8dhs row with idle SMs < 40 -> the best route:pkh<m> arm when its modelled time is
    <= (1 - PKH_MARGIN) x the modelled k8dhs; with hyb (the pkh3 extension, default knobs only), a WS / RA hybrid row -> the best
    route:pkh<m> arm when it is <= (1 - PKH_HYB_MARGIN) x the tail-rule price of the pick; every other row: r0 unchanged"""
    nch = len(lens) * H
    if len(lens) < 2:
        return r0
    if r0["arm"] in ("k8", "k8dhs") and hyb_rule(nch) is None:
        t8 = predict_k8(lens, H)
        preds = _pkh_preds(lens, H, nch)
        out = dict(r0)
        out["pkh"] = dict(k8_pred=round(t8, 2), preds=preds, m=None)
        if not preds:
            out["why"] = r0["why"] + "; PKH: no m fits"
            return out
        m = min(preds, key=lambda x: (preds[x], x))
        if preds[m] <= (1 - PKH_MARGIN) * t8:
            out.update(arm=pkh_name(m), pkh_from=r0["arm"])
            out["pkh"]["m"] = m
            out["why"] = r0["why"] + f"; PKH m {m}: pred {preds[m]:.1f} us = {preds[m] / t8:.3f} x k8dhs {t8:.1f}"
        else:
            out["why"] = r0["why"] + f"; PKH kept {r0['arm']} (best m {m} {preds[m] / t8:.3f} x k8dhs)"
        return out
    tb = hyb_price(lens, H, r0["arm"]) if hyb else None
    if tb is None:
        return r0
    preds = _pkh_preds(lens, H, nch)
    if not preds:                     # <= 32 chains or nothing fits: PKH cannot pack (row and dict unchanged)
        return r0
    out = dict(r0)
    out["pkh"] = dict(base_arm=r0["arm"], base_pred=round(tb, 2), preds=preds, m=None, hyb=True)
    m = min(preds, key=lambda x: (preds[x], x))
    if preds[m] <= (1 - PKH_HYB_MARGIN) * tb:
        out.update(arm=pkh_name(m), pkh_from=r0["arm"])
        out["pkh"]["m"] = m
        out["why"] = r0["why"] + f"; PKH-HYB m {m}: pred {preds[m]:.1f} us = {preds[m] / tb:.3f} x {r0['arm']} {tb:.1f}"
    else:
        out["why"] = r0["why"] + f"; PKH-HYB kept {r0['arm']} (best m {m} {preds[m] / tb:.3f} x {r0['arm']})"
    return out


# pkh4 (12-06): PKH on the RAH arm (PKH stage 2; ksc/plan/mixed/PKH2_DESIGN.md).  route:pkh<m>_rahWTME_x5mnq1_w3 = the rahWTME RA chain
# + RAH servers packed like PKH: m chain CTAs (LPT, whole chains), 148 - m RAH servers.  Model (PKH2 model.py predict_pkh_ra): the pkh2
# PKH term (packed_phases with PKH_PIECE, PKH_Q soft max) with the tail rule's RA terms (chain b_on we cm(n) / cm(32), server n / S c_on,
# ring lat_on / D, start st_on).  PKH_RA_MS m < chains, the U ring on the L2 footprint (x PKH_RA_U), >= 16 servers, H % 8 == 0, and the
# planner's first-piece guard (pkh_ra_guard == hyplan32.pkh_first_min >= 5 J0: the kernel loader's in-SM test is per CTA).  The rule runs
# on the PKH result of a default-knob row (pkh_rule's, both domains) and flips it when the best PKH-RAH arm is <= (1 - PKH_RA_MARGIN) x
# the router's own modelled time of that result's arm (pkh<m> WS: its predict_pkh; k8 / k8dhs: predict_k8; a hybrid: hyb_price) -- the
# PKH2 census rule; with it off route() is exactly the pre-pkh4 router.  ON since the vast boxes pkh4a1 / pkh4a2 (12-06, B200 host
# 379418, ~$0.52 / $0.58; results/pkh4a1, results/pkh4a2, PREREG results/pkh4/PREREG_PKH4A.md §11): G PASS (bitwise PKH-RAH == the
# unpacked RA arm 8 / 8 + 17 / 17, FP64, graph == eager, 200-call stress, 0 hangs); ADOPT 4 / 4 decide rows, pick / route cp8a:16 0.875,
# a2:16 0.892, cp16b:16 0.924, cp8f:16 0.916; probes cp16 0.916 / cp16h 0.915 / cp3 0.922; keeps right (mix8k:16 1.186, cp8b:8 0.983);
# router m within 1.02 of the best measured m; model meas / pred median 0.973 / 0.962 (conservative).
PKH_RA_ON = True                    # env KDA_PKH_RA (1: on for every H / 0: off); route(..., pkh_ra=); KDA_PKH=0 turns it off with the rest of PKH
PKH_RA_H = (8, 16, 24)              # the H where the default is on: the box-measured regimes -- H16 pkh4a1 / pkh4a2 (cp8b:8 was a keep there);
#                                     H24 / H8 box pkh4b (12-06, results/pkh4b/pkh4b_report.txt: ADOPT both, G PASS, H24 6 / 6 rows 0.917-0.927,
#                                     H8 4 / 4 census rows 0.843-0.906 x the route; m miss cp8c:24 1.057, refit only).  H32 stays off (2
#                                     recorded flips, no box row); env KDA_PKH_RA_H="8,16,24,32" sets it
PKH_RA_MS = (16, 20, 24, 28, 32, 36)  # chain-CTA counts with an arms.json entry route:pkh<m>_rahWTME_x5mnq1_w<PKH_RA_D>
PKH_RA_D = 3                        # the RA routes' RA_DEPTH (rtb1: w3 1-4 % better than w2 on the long-tail RA rows)
PKH_RA_MARGIN = PKH_MARGIN          # the same 4 % rule
PKH_RA_U = 1 + 8192 / REC_TOUCHED   # RAH: + one 8 KiB u tile per record slot (the U ring) on the ring footprint


def pkh_ra_hs():
    """the H of the PKH-RAH default: env KDA_PKH_RA_H ("16,24,8"; empty = none) else PKH_RA_H"""
    env = os.environ.get("KDA_PKH_RA_H")
    if env is not None:
        return tuple(int(x) for x in env.replace(" ", "").split(",") if x)
    return PKH_RA_H


def pkh_ra_on(pkh_ra=None, H=None):
    """PKH-RAH: an explicit pkh_ra argument wins (every H), then env KDA_PKH_RA (1 on for every H / 0 off), then PKH_RA_ON for the H in
    pkh_ra_hs() (H None: the switch alone)"""
    if pkh_ra is not None:
        return bool(pkh_ra)
    env = os.environ.get("KDA_PKH_RA")
    if env in ("0", "1"):
        return env == "1"
    return PKH_RA_ON and (H is None or int(H) in pkh_ra_hs())


def pkh_ra_name(m, D=PKH_RA_D):
    return f"pkh{int(m)}_rahWTME_x5mnq1_w{int(D)}"


def pkh_ra_guard(lens, H, m, warm=1, chunk=32):
    """the planner's first-piece guard (hyplan32.pkh_first_min(chunks, m) >= 5 J0; forward._pkh32_sched routes to k8 otherwise): the
    m-th largest chain (LPT gives each of the m largest chains its own CTA first) holds >= 5 warm chunks"""
    ch = sorted((-(-int(x) // chunk) for x in lens), reverse=True)
    mm = max(1, min(int(m), len(ch) * H))
    return ch[(mm - 1) // H] >= 5 * warm


def predict_pkh_ra(lens, H, m, D=PKH_RA_D, th=None, pp=None, q=None):
    """modelled us of PKH-RAH with m chain CTAs (PKH2 model.py): predict_pkh's form with the RA terms -- chain step a = b_on we cm(n) /
    cm(32), RAH server supply s = n / S c_on, ring latency lat_on / D, start st_on; None when it cannot run"""
    th = th or FIT
    pp = PKH_PIECE if pp is None else pp
    q = PKH_Q if q is None else q
    nch = len(lens) * H
    m = min(int(m), nch)
    S = N_SM - m
    if S < PKH_MIN_SRV or nch > PKH_MAX_CHAINS:
        return None
    b = th["b_on"] * th["we"]
    t = th["st_on"]
    for k, n in packed_phases(lens, H, m, pp=pp):
        a, s = b * cm(n) / cm(32), n / S * th["c_on"]
        t += k * max((a ** q + s ** q) ** (1.0 / q) if q else max(a, s), th["lat_on"] / D)
    return t


def _pkh_ra_preds(lens, H, nch):
    """{m: predict_pkh_ra} over PKH_RA_MS (m < chains, U ring footprint under the L2 limit, H % 8 == 0, first-piece guard)"""
    preds = {}
    if H % 8:
        return preds                    # the persistent kernels need H divisible by 8
    for m in PKH_RA_MS:
        if m >= nch or footprint_mb(m, 5, PKH_RA_D) * PKH_RA_U >= L2_LIMIT_MB or not pkh_ra_guard(lens, H, m):
            continue
        t = predict_pkh_ra(lens, H, m, PKH_RA_D)
        if t is not None:
            preds[m] = round(t, 2)
    return preds


def pkh_ra_rule(lens, H, r):
    """pkh4 PKH-RAH on top of a PKH result r (pkh_rule's): the best route:pkh<m>_rahWTME arm when its modelled time is <= (1 -
    PKH_RA_MARGIN) x the modelled time of r's arm (pkh<m> WS: its predict_pkh; k8 / k8dhs: predict_k8; a WS / RA hybrid: hyb_price);
    r unchanged when B < 2, r's arm has no price, or no PKH-RAH arm fits"""
    nch = len(lens) * H
    if len(lens) < 2:
        return r
    a = r["arm"]
    if a.startswith("pkh") and isinstance(r.get("pkh"), dict) and r["pkh"].get("m") in (r["pkh"].get("preds") or {}):
        t0 = r["pkh"]["preds"][r["pkh"]["m"]]
    elif a in ("k8", "k8dhs"):
        t0 = predict_k8(lens, H)
    else:
        t0 = hyb_price(lens, H, a)
    if t0 is None:
        return r
    preds = _pkh_ra_preds(lens, H, nch)
    if not preds:
        return r
    out = dict(r)
    out["pkh_ra"] = dict(base_arm=a, base_pred=round(t0, 2), preds=preds, m=None)
    m = min(preds, key=lambda x: (preds[x], x))
    if preds[m] <= (1 - PKH_RA_MARGIN) * t0:
        out.update(arm=pkh_ra_name(m), pkh_ra_from=a)
        out["pkh_ra"]["m"] = m
        out["why"] = r["why"] + f"; PKH-RAH m {m}: pred {preds[m]:.1f} us = {preds[m] / t0:.3f} x {a} {t0:.1f}"
    else:
        out["why"] = r["why"] + f"; PKH-RAH kept {a} (best m {m} {preds[m] / t0:.3f} x {a})"
    return out


def route(lens, H, h0=True, ws=1, c_base="k8dhs", rah=True, table=True, brule=None, pkh=None, pkh_hyb=None, pkh_ra=None):
    """-> dict(arm, why, ...): the arm name of a (lens, H, h0) batch (B > 1: step 7 with the default knobs; pkh: the PKH branch;
    pkh_hyb: its hybrid-domain extension, default knobs only; pkh_ra: PKH-RAH (pkh4) on top, default knobs only)"""
    if pkh_on(pkh) and len(lens) > 1:
        dflt = ws == 1 and c_base == "k8dhs" and rah and brule_of(brule) == "tail"
        r = pkh_rule(list(lens), H, route(lens, H, h0, ws, c_base, rah, table, brule, pkh=False),
                     hyb=dflt and pkh_hyb_on(pkh_hyb))
        return pkh_ra_rule(list(lens), H, r) if dflt and pkh_ra_on(pkh_ra, H) else r
    if len(lens) > 1 and ws == 1 and c_base == "k8dhs" and rah and brule_of(brule) == "tail":
        return route_tail(lens, H, h0, table)
    return route_t0(lens, H, h0, ws=ws, c_base=c_base, rah=rah, table=table)
