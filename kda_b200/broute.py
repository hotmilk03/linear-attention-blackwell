"""B > 1 (varlen, cu_seqlens) router: which arm runs a batch of sequences (lens, H, h0).  Pure python, host-only, no GPU sync.

The decision of the research router of 11-30 (route steps 1-7), frozen here; tests/test_broute.py checks it decision for decision
against that router (tests/ref/broute.json.gz: the scoreboard rows + the measured-table keys + 220 seeded length profiles x H 4-96 x h0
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


def route(lens, H, h0=True, ws=1, c_base="k8dhs", rah=True, table=True, brule=None):
    """-> dict(arm, why, ...): the arm name of a (lens, H, h0) batch (B > 1: step 7 with the default knobs)"""
    if len(lens) > 1 and ws == 1 and c_base == "k8dhs" and rah and brule_of(brule) == "tail":
        return route_tail(lens, H, h0, table)
    return route_t0(lens, H, h0, ws=ws, c_base=c_base, rah=rah, table=table)
