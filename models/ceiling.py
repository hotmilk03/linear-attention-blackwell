#!/usr/bin/env python3
"""ceil1: offloading-aware performance-ceiling table for KDA chunked prefill on B200 ($0, analysis only).

Every constant below carries its source (the measurement round that produced it). Labels in the output:
  [M] measured on a B200 (box named), [P] measured probe / proxy (timing-only, not a faithful kernel),
  [D] derived from measured numbers by arithmetic stated here, [E] estimate / model (assumption stated).
No new measurement is made. Run:  python3 ceiling.py  -> out/ceiling.txt + out/ceiling.json (+ --fig for the PNG).

Model (one chunk-step = one 32-token chunk of one chain; L = chunks per chain piece):
  T(level, shape) = I_level + L * max(F_chain, F_ring, F_srv) (+ CP back end)
  F_chain  = zero-gap chain floor = max(MMA-only dependent latency (hy2 ub), in-loop tc legs + CUDA-core hand-off legs (tr1 / hy1 traces))
             i.e. the level's own serial work with every issue / barrier / wake gap set to 0
  F_ring   = chain-CTA ring-warp ingest: 1.048 * busy(record) / 5 instances (sup1 fit S = 4095 cyc / window);
             busy = 3906 cyc / record at 35.4 KB (RLOG), KLN (no bytes) -1272 -> 2634 fixed + 35.9 cyc / KB; faithful WDS +201
  F_srv    = H * c_rec / (148 - M_chain)   (non-CP: M = H; CP cp2SJ: N*H records per step over 148 - 48 servers, x0.909 SRQH)
  GPU roofline = max over resources of (all chain + prep work) / (148 SMs * peak rate)
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
F = 1.80          # GHz, central chain clock for cycle -> us [E]; band 1.767 (tr1 route, traced) .. 1.828 (wds2 route, MST)
F_LO, F_HI = 1.767, 1.828
NSM = 148

# ---------------------------------------------------------------------------------------------- hardware / microbench constants
HW = dict(
    tc_flop_per_cyc_sm=8192,     # [D] hy2 ub: u1 M128 N32 K16 = 131 kFLOP in 17.25 cyc = 92.8 % of peak -> peak 8192 FLOP/cyc/SM
    tc_pflops=2.25,              # brief: B200 dense BF16
    issue_cyc_per_winstr=0.25,   # 4 SMSPs x 1 warp-instr / cyc; dsp19 syn_alu2 measured 0.21-0.22 cyc / instance warp-instr
    smem_wf_per_cyc=1.0,         # brief (~1 wavefront / cyc / SM)
    mufu_lanes_per_cyc=16,       # b-ceiling-prep-budget memory (16 / clk / SM)
    hbm_tbs=(6.6, 8.0),          # achievable 6.6 (b200-memory-bound-is-power-bound, MEM2) .. 8.0 spec
    l2_tbs=(20.0, 30.0),         # [E] NOT in the record: assumed L2 ring bandwidth band (only used for the L2 column)
)
UB = dict(                       # round hy2 (B200, raw-PTX tcgen05 microbench)
    u1_8=293, a4_lat1=266, a4_instr=63.92, u1_instr=17.25, mix_tp=417, mix_lat=579,
    m0=972, m1=979, m2=1207, pass_r8=256, u2r=114,
    m0_legs=dict(u1_to_cwake=280, u2r=108, r_to_mwake=91, a4_issue=84, fin_to_cwake=231, pass_=46, snap_to_mwake=90, mwake_to_u1=42),
)
MMA_DEP_RA = UB["u1_8"] + UB["a4_lat1"] + UB["a4_instr"]          # 623: MMA1-U (8 K-steps) -> MMA4a (2 K-steps), isolated latencies
MMA_DEP_K8 = MMA_DEP_RA + 211 + UB["u1_instr"]                    # [E] + MMA3 (2 x N32: lat1 211 + 17); tr1 traced MMA3 leg 92-93
PIPE_RA, PIPE_K8 = UB["mix_tp"], UB["mix_tp"] + 2 * 17.25         # 417 [M ub mix]; k8 + MMA3 [E]
CHAIN_MF_RA = PIPE_RA * HW["tc_flop_per_cyc_sm"] / 1e6 * 0.998    # 3.41 MFLOP / chunk-head (20 MMAs at 99.8 % peak)
CHAIN_MF_K8 = CHAIN_MF_RA + 128 * 32 * 32 * 2 / 1e6               # [E] + MMA3 0.26 MF

# ---------------------------------------------------------------------------------------------- ring ingest (sup1)
RING = dict(busy=3906, kln=-1272, kb=35.4, stretch=1.048, inst=5, wds_extra=201)
RING_PER_KB = -RING["kln"] / RING["kb"]                            # 35.9 cyc / KB [D]
RING_FIXED = RING["busy"] + RING["kln"]                            # 2634 [D]


def ring_S(kb, extra=0.0):
    return RING["stretch"] * (RING_FIXED + RING_PER_KB * kb + extra) / RING["inst"]


# ---------------------------------------------------------------------------------------------- prep per record (RA+lz route record)
REC_ROUTE = dict(winstr=7200, wf=2400, mufu=13600,
                 mf=(64 * 32 * 128 * 2 + 128 * 4096 + 8 * 4096) / 1e6,   # Gram 8 UTCHMMA [64x32, K128] + u/w 32 HMMA x 4 warps + solve 8 HMMA
                 hbm_kb=(40.6, 48.6))     # q 8 + k 8 + g 8..16 (bf16 / fp32: §1 TMA 32.5 KB = q+k+g fp32) + V 8 + O 8 + beta  [D]
# c_rec in us * SM per record (server time to make one record).  route RA+lz 2.1 (prb1; 4.0 k cyc @1.82 = 2.2);
# others by the ralz1 pricing ratios (k8 1.00 | RA 1.15 | RA+lz 1.29, H32-calibrated C_srv 3106 / 3571 / 4000 cyc)
C_ROUTE = 2.1

LEVELS = [
  # key, label, tr1 legs (tc, cuda, issue, wait) traced cyc [M tr1 1x8K H32], ring KB, c_rec, prep scale, MMA dep, pipe, chain MF
  dict(k="L0s", lab="stock chain, f = 1 hybrid (s5m_w3)", legs=(387, 880, 322, 207), kb=34.0, c=C_ROUTE / 1.29, sc=1 / 1.29,
       dep=MMA_DEP_K8, pipe=PIPE_K8, mf=CHAIN_MF_K8, I=11.4, note_c="[E] stock servers ~ k8 servers (no stock census)"),
  dict(k="L0", lab="k8 + WS1, f = 1 (x5rnq1_w3)  RA off, lz off", legs=(416, 561, 281, 146), kb=34.0, c=C_ROUTE / 1.29, sc=1 / 1.29,
       dep=MMA_DEP_K8, pipe=PIPE_K8, mf=CHAIN_MF_K8, I=11.4, note_c="ralz1 k8 1.00 (= 1.63; prb1 CP-H <= 1.7; cp_model3 fit 1.15)"),
  dict(k="L1", lab="+ RA (+ WTM.E) (rahWTME_x5rnq1_w3)", legs=(326, 466, 222, 110), kb=34.6, c=C_ROUTE * 1.15 / 1.29, sc=1.15 / 1.29,
       dep=MMA_DEP_RA, pipe=PIPE_RA, mf=CHAIN_MF_RA, I=17.9, note_c="ralz1 RA 1.15 (R51: +13-18 % server)"),
  dict(k="L2", lab="+ lz = route (lzf5dx_rahWTME_x5rnq1_w4)", legs=(297, 371, 238, 123), legs16=(289, 362, 245, 121), kb=35.4, c=C_ROUTE, sc=1.0,
       dep=MMA_DEP_RA, pipe=PIPE_RA, mf=CHAIN_MF_RA, I=20.6, note_c="prb1 2.1 (H32 server-alone 4.0 k cyc)"),
  dict(k="L3", lab="+ DS-W lag-1 (proxy DWZL-DWQ-CTW; faithful never built)", legs=None, kb=36.6, c=C_ROUTE * 1.04, sc=1.04,
       dep=MMA_DEP_RA, pipe=PIPE_RA + 2 * 17.25, mf=CHAIN_MF_RA + 0.26, I=22.5,
       note_c="[E] faithful G' / Z~ terms on servers ~ WDS-like (+4 %, +1.2..3.2 KB)"),
  dict(k="L4", lab="+ WDS faithful (window DS, wdsF)", legs=None, kb=35.4 + 3.2, extra=RING["wds_extra"] - RING_PER_KB * 3.2,
       c=C_ROUTE * 1.04, sc=1.04, dep=MMA_DEP_RA, pipe=555, mf=CHAIN_MF_RA * 25.2 / 22, I=23.1,
       note_c="wds1 risk (4): server +4 %, +3.2 KB + overflow copy (+201 busy, sup1 §5)"),
  dict(k="L5", lab="snapshot-free (R-KLS probe = the R-KLS bound)", legs=(289, 114, 0, 0), kb=35.4, c=C_ROUTE, sc=1.0,
       dep=MMA_DEP_RA, pipe=PIPE_RA, mf=CHAIN_MF_RA, I=20.1, note_c="route servers"),
  dict(k="L6", lab="all CUDA-core hand-offs free (U2->R, image, rebase = 0)", legs=(289, 0, 0, 0), kb=35.4, c=C_ROUTE, sc=1.0,
       dep=MMA_DEP_RA, pipe=PIPE_RA, mf=CHAIN_MF_RA, I=20.1, note_c="route servers"),
  dict(k="L7", lab="ideal: MMA dependent latency only, ring ingest free", legs=(289, 0, 0, 0), kb=0.0, ring_free=True, c=C_ROUTE, sc=1.0,
       dep=MMA_DEP_RA, pipe=PIPE_RA, mf=CHAIN_MF_RA, I=20.1, note_c="route servers"),
  dict(k="L8", lab="ideal: tensor-pipe (MMA-issue) bound on 16 chain SMs", legs=(0, 0, 0, 0), kb=0.0, ring_free=True, c=C_ROUTE, sc=1.0,
       dep=PIPE_RA, pipe=PIPE_RA, mf=CHAIN_MF_RA, I=20.1, note_c="route servers"),
]
for lv in LEVELS:
    lv.setdefault("extra", 0.0)
    lv.setdefault("ring_free", False)

# ---------------------------------------------------------------------------------------------- measured calls / steps
# non-CP H16 8K: abl box, route on the wds2 box (slope 0.5218 us/chunk, intercept 20.6);
# H32 8K: tr1 (one box) + sc1a route 166.1 (slope 0.565, bnd1)
MEAS = {
  ("8K16", "L0s"): (244.6, "M abl"), ("8K16", "L0"): (195.4, "M abl"), ("8K16", "L1"): (168.6, "M abl"),
  ("8K16", "L2"): (153.9, "M cp1-era / wds2 fit 154.2"),
  ("8K16", "L3"): (0.975 * 153.9, "P wds1 DWZL-DWQ-CTW 0.975 (G'=0)"), ("8K16", "L4"): (0.967 * 153.9, "P wds1 WDS proxy 0.967; faithful pred 0.94-0.96"),
  ("8K16", "L5"): (0.907 * 153.9, "P wds2 R-KLS 0.907"),
  ("16K16", "L2"): (286.7, "M sc1a"), ("16K16", "L3"): (0.966 * 286.7, "P wds1 0.966"), ("16K16", "L4"): (0.952 * 286.7, "P wds1 WDS 0.952"),
  ("16K16", "L5"): (0.902 * 286.7, "P wds2 R-KLS 0.902"),
  ("8K32", "L0s"): (250.1, "M tr1"), ("8K32", "L0"): (197.5, "M tr1"), ("8K32", "L1"): (171.8, "M tr1"), ("8K32", "L2"): (166.1, "M sc1a (tr1 168.2)"),
  ("8K32", "L3"): (0.998 * 166.1, "P dsw6 DWZL-DWQ 0.998 (no CTW; proxy keeps route servers, G'=0)"),
}
# measured per-chunk slopes (us / chunk-step) where two T points exist
SLOPE = {("16", "L2"): 0.5218, ("16", "L3"): 0.4977, ("16", "L4"): 0.4887, ("16", "L5"): 0.4668, ("32", "L2"): 0.565}
H32_SRV_ALONE = 0.953            # lz round: 1x8K H32 server-alone (tight pairs) = 0.953 of the route

SHAPES = {
  "8K16": dict(H=16, L=256, M=16, R=16, label="1x8K H16 (non-CP)"),
  "16K16": dict(H=16, L=512, M=16, R=16, label="1x16K H16 (non-CP)"),
  "8K32": dict(H=32, L=256, M=32, R=32, label="1x8K H32 (non-CP)"),
}
# CP cp2SJ (N 2, M 48, 100 servers, DEDUP: 32 record streams / step). Same-box arms: bnd1 medians
CP = {
  "8K16cp": dict(H=16, L=128, label="1x8K H16 CP cp2SJ (M48 / 100 srv)", arms={
      "L0": dict(full=141.3, pass_=117.8, src="M bnd1 sf:2:off (RA off = k8 chain, frame off)"),
      "L1": dict(full=127.8, pass_=101.9, src="M bnd1 sf:2:onF (RA on, lz frame off)"),
      "L2": dict(full=125.1, pass_=99.75, src="M bnd1 cp2SJ (sc1 box 123.3 / pass 99.6)")}),
  "16K16cp": dict(H=16, L=256, label="1x16K H16 CP cp2SJ", arms={
      "L0": dict(full=260.3, pass_=221.3, src="M bnd1 sf:2:off"),
      "L1": dict(full=223.1, pass_=181.5, src="M bnd1 sf:2:onF"),
      "L2": dict(full=213.9, pass_=177.2, src="M bnd1 cp2SJ (sc1 box 213.2)")}),
}
CP_PHI = 0.597 / 0.5218          # chain inflation at M 48 (bnd1 chain floor 0.597 vs single-piece route slope): x1.144 [D]
CP_SUP = dict(L0s=0.32 * 1.7, L0=0.32 * 1.7, L1=0.611 * 0.97, L2=0.611, L3=0.611 * 1.04, L4=0.611 * 1.04, L5=0.611, L6=0.611, L7=0.611, L8=0.611)
#   route 0.611 (bnd1 SRQH); RA off c_rec 1.7 (bnd1 / prb1) x 32 / 100; frame off servers x0.97 (bnd1 F_SRV); DS +4 % [E]


def zero_gap(lv, H=32):
    if lv["legs"] is None:
        return None
    tc, cu, _, _ = lv["legs16"] if (H == 16 and "legs16" in lv) else lv["legs"]
    return max(lv["dep"], tc + cu)


def floors(lv, H, M=None, recs_per_step=None, servers=None):
    M = H if M is None else M
    zg = zero_gap(lv, H)
    if lv["k"] == "L3":
        zg = 0.925 / 0.907 * 816          # [P] CTW-KLS 0.925 (snapshot hidden, ers1) relative to R-KLS's 816 cyc window mean
    if lv["k"] == "L4":
        zg = 776                          # [E] wds1 model window mean (pipe-bound interiors 585-654 + snapshot positions) 3880 / 5
    S = 0.0 if lv["ring_free"] else ring_S(lv["kb"], lv["extra"])
    srv_us = (recs_per_step or H) * lv["c"] / (servers or (NSM - M))
    return dict(chain_cyc=zg, ring_cyc=S, srv_us=srv_us, pipe_cyc=lv["pipe"], dep_cyc=lv["dep"])


def ceiling(lv, sh):
    fl = floors(lv, sh["H"], sh["M"])
    cand = {"chain (zero-gap)": fl["chain_cyc"] / F / 1e3, "ring ingest": fl["ring_cyc"] / F / 1e3, "servers": fl["srv_us"]}
    if sh["H"] == 32:
        # calibrate the H32 server floor to the measured server-alone ratio (model c_rec is +3 % high there: bnd1 margin 1.03)
        cand["servers"] = cand["servers"] * 0.565 / 0.579
    b = max(cand, key=cand.get)
    s = cand[b]
    T = lv["I"] + sh["L"] * s
    return dict(T=T, s=s, bind=b, cand=cand, fl=fl)


def gpu_roof(sh, lv, cp=False):
    H, L = sh["H"], sh["L"] * (2 if cp else 1)
    ch = H * L * (1.5 if cp else 1.0)             # chunk-heads of chain work (CP: + transfer chain on piece 1 = +50 %)
    rec = H * L                                   # records (DEDUP: once)
    sc = lv["sc"]
    out = {}
    out["tensor"] = (ch * lv["mf"] + rec * REC_ROUTE["mf"] * (1.04 if lv["k"] in ("L3", "L4") else 1.0) + (2.1e3 * L / 256 if cp else 0)) \
        * 1e6 / (HW["tc_pflops"] * 1e15) * 1e6
    for lo, hi, key, chain_w in ((0.5e3, 1.5e3, "issue", True),):
        w_lo = rec * REC_ROUTE["winstr"] * sc + ch * lo
        w_hi = rec * REC_ROUTE["winstr"] * sc + ch * hi
        out["issue"] = tuple(w * HW["issue_cyc_per_winstr"] / NSM / F / 1e3 for w in (w_lo, w_hi))
    out["smem"] = rec * REC_ROUTE["wf"] * sc / NSM / F / 1e3
    out["mufu"] = rec * REC_ROUTE["mufu"] / HW["mufu_lanes_per_cyc"] / NSM / F / 1e3
    extra = (768 * H * (L * 32 / 2) if cp else 0)     # correction: 768 B per corrected token-head 
    hb = [rec * kb * 1024 + extra for kb in REC_ROUTE["hbm_kb"]]
    out["hbm"] = (hb[0] / (HW["hbm_tbs"][1] * 1e12) * 1e6, hb[1] / (HW["hbm_tbs"][0] * 1e12) * 1e6)
    l2 = 2 * rec * lv["kb"] * 1024
    out["l2ring"] = (l2 / (HW["l2_tbs"][1] * 1e12) * 1e6, l2 / (HW["l2_tbs"][0] * 1e12) * 1e6)
    vals = {k: (v[1] if isinstance(v, tuple) else v) for k, v in out.items() if k != "l2ring"}
    out["max_key"] = max(vals, key=vals.get)
    out["max_hi"] = vals[out["max_key"]]
    vals_lo = {k: (v[0] if isinstance(v, tuple) else v) for k, v in out.items() if k not in ("l2ring", "max_key", "max_hi")}
    out["max_lo"] = max(vals_lo.values())
    return out


def fmt(x, n=1):
    if x is None:
        return "-"
    if isinstance(x, tuple):
        return f"{x[0]:.{n}f}-{x[1]:.{n}f}"
    return f"{x:.{n}f}"


def main():
    out, J = [], dict(levels=[], ceil={}, cp={}, roof={}, consts=dict(HW=HW, UB=UB, RING=RING, F=F))
    p = out.append
    p("ceil1 — offloading-aware ceiling table (B200 sm_100a, KDA chunked prefill). $0, no new measurement.")
    p(f"clock for cyc->us: {F} GHz (band {F_LO}-{F_HI}); MMA-only dependent latency RA {MMA_DEP_RA:.0f} / k8 {MMA_DEP_K8:.0f} cyc;"
      f" tensor pipe RA {PIPE_RA} / k8 {PIPE_K8:.1f} cyc; ring busy = {RING_FIXED} + {RING_PER_KB:.1f} cyc/KB")
    p("")
    p("== A. chain side per chunk (cycles; legs = tr1 1x8K H32 traced twins [M], H16 route = hy1 C3 [M]; legs are H-independent within 2 %)")
    p("| level | tc | CUDA-core | issue | wait | traced step | MMA-only dep (ub) | tensor pipe | zero-gap floor | ring floor S | gaps = step - zero-gap |")
    p("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lv in LEVELS:
        zg = zero_gap(lv)
        fl = floors(lv, 16)
        if lv["legs"]:
            tc, cu, iss, wa = lv["legs"]
            step = tc + cu + iss + wa if lv["k"] < "L5" else None
            gap = (step - zg) if step else None
            row = f"| {lv['k']} {lv['lab']} | {tc} | {cu} | {iss} | {wa} | {fmt(step, 0)} | {lv['dep']:.0f} | {lv['pipe']:.0f} | {zg:.0f} | {fl['ring_cyc']:.0f} | {fmt(gap, 0)} |"
        else:
            row = f"| {lv['k']} {lv['lab']} | - | - | - | - | - | {lv['dep']:.0f} | {lv['pipe']:.0f} | {fl['chain_cyc']:.0f} (P/E) | {fl['ring_cyc']:.0f} | - |"
        p(row)
        J["levels"].append(dict(k=lv["k"], lab=lv["lab"], legs=lv["legs"], zero_gap=fl["chain_cyc"], dep=lv["dep"], pipe=lv["pipe"],
                                ring=fl["ring_cyc"], c_rec=lv["c"], kb=lv["kb"], I=lv["I"]))
    p("  H16 route (hy1 C3, traced 1017 / untraced 978): tc 289 (u1_exec 149 + m4a_fin 140), CUDA 362 (image 251 + U2->R 111),"
      " issue 245 (sig_u1 187 + m4a_is 58), wait 121 (FIN -> wake) -> zero-gap 651; ring S 819 > 651 -> after the gaps the ring binds")
    p("")
    p("== B. prep side per record and per chunk-step")
    p("| level | c_rec us*SM [src] | warp-instr | smem wf | MUFU lane-ops | tensor MF | ring KB | ring busy cyc | srv us/step H16 (132) | H32 (116) | CP H16 (32 rec / 100) |")
    p("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lv in LEVELS[:6]:
        busy = RING_FIXED + RING_PER_KB * lv["kb"] + lv["extra"]
        p(f"| {lv['k']} | {lv['c']:.2f} ({lv['note_c']}) | {REC_ROUTE['winstr'] * lv['sc']:.0f} | {REC_ROUTE['wf'] * lv['sc']:.0f} | "
          f"{REC_ROUTE['mufu']:.0f} | {REC_ROUTE['mf'] * (1.04 if lv['k'] in ('L3', 'L4') else 1):.2f} | {lv['kb']:.1f} | {busy:.0f} | "
          f"{16 * lv['c'] / 132:.3f} | {32 * lv['c'] / 116:.3f} | {CP_SUP[lv['k']]:.3f} |")
    p("  route record: ~7.2 k warp-instr, ~2.4 k L1 wf (est.), ~13.6 k MUFU lane-ops; at C_srv 4.0 k cyc: issue ~45 %, L1 ~60 %, XU ~30 %"
      " -> servers are latency-bound (5 instances x1.4-1.7 contention, dsp17), not at any unit's peak. Other levels' instr / wf scaled by c_rec [E].")
    p("  ring ingest (sup1): acq 116 + issue 554 + land 1018 + cons 1595 + rest 607 = 3906 cyc busy / record (free wait 921 excluded);"
      " 5 ring warps in parallel -> S = 1.048 x busy / 5 = 819 cyc / chunk; bytes-linear part 35.9 cyc / KB (KLN -1272 at 35.4 KB)")
    p("")
    p("== C. GPU-wide roofline (all chain + prep work over 148 SMs at each unit's peak; us, no fixed cost)")
    p("| shape | level | tensor | CUDA-core issue | smem wf (est.) | MUFU | HBM (8 / 6.6 TB/s) | L2 ring [E bw] | roofline (lo-hi) | binding |")
    p("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for sk, sh in list(SHAPES.items()) + [("8K16cp", dict(H=16, L=128, M=48, label="1x8K H16 CP")), ("16K16cp", dict(H=16, L=256, M=48, label="1x16K H16 CP"))]:
        cp = sk.endswith("cp")
        for lk in ("L0", "L2", "L4"):
            lv = next(x for x in LEVELS if x["k"] == lk)
            r = gpu_roof(sh, lv, cp=cp)
            J["roof"][f"{sk}|{lk}"] = r
            p(f"| {sh['label']} | {lk} | {fmt(r['tensor'])} | {fmt(r['issue'])} | {fmt(r['smem'])} | {fmt(r['mufu'])} | {fmt(r['hbm'])} | "
              f"{fmt(r['l2ring'])} | {r['max_lo']:.1f}-{r['max_hi']:.1f} | {r['max_key']} |")
    p("")
    p("== D. ceiling per level and shape: T_ceil = I + L x max(zero-gap chain, ring, servers)  vs measured")
    p("| shape | level | I us [src] | chain us/step | ring | servers | binds | T_ceil | measured T [src] | meas / route | ceil / route | gap meas-ceil |")
    p("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    route_T = {"8K16": 153.9, "16K16": 286.7, "8K32": 166.1}
    for sk, sh in SHAPES.items():
        for lv in LEVELS:
            c = ceiling(lv, sh)
            if sh["H"] == 32 and lv["k"] >= "L2":
                # from the route on, H32 is co-bound (model servers 0.565 = chain 0.565 us/step); the measured server-alone probe
                # (chain work removed, real loads / dumps / protocol) is the floor for every chain-side lever: 0.953 x route x server scale
                c["T"] = H32_SRV_ALONE * route_T[sk] * lv["sc"]; c["bind"] = "servers (server-alone 0.953 x scale)"
            m = MEAS.get((sk, lv["k"]))
            mt, ms = (m if m else (None, ""))
            J["ceil"][f"{sk}|{lv['k']}"] = dict(T=c["T"], bind=c["bind"], cand=c["cand"], meas=mt, src=ms)
            p(f"| {sh['label']} | {lv['k']} | {lv['I']:.1f} | {c['cand']['chain (zero-gap)']:.3f} | {c['cand']['ring ingest']:.3f} | "
              f"{c['cand']['servers']:.3f} | {c['bind']} | {c['T']:.1f} | {fmt(mt)} {ms} | {fmt(mt / route_T[sk] if mt else None, 3)} | "
              f"{c['T'] / route_T[sk]:.3f} | {fmt((mt - c['T']) if mt else None)} |")
        p("|  |  |  |  |  |  |  |  |  |  |  |  |")
    p("  H32 server floor calibrated to the measured server-alone ratio 0.953 (the c_rec model gives 0.579 us/step vs chain 0.565, margin 1.03).")
    p("")
    p("== E. CP column (cp2SJ geometry: N 2, M 48 chain SMs, 100 servers, DEDUP 32 records / chunk-step; bnd1 same box)")
    p("| shape | level | START us [D] | back end us [M] | chain us/step meas [D] | zero-gap chain (x phi 1.144) | supply us/step | binds (ceiling) | T_ceil | measured | gap |")
    p("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for sk, sh in CP.items():
        arms = sh["arms"]
        # slopes from the two T rows (8K / 16K) of the same arm
        for lk in ("L0", "L1", "L2", "L5", "L4"):
            lv = next(x for x in LEVELS if x["k"] == lk)
            a8, a16 = CP["8K16cp"]["arms"].get(lk if lk in arms else "L2"), CP["16K16cp"]["arms"].get(lk if lk in arms else "L2")
            slope = (a16["pass_"] - a8["pass_"]) / 128
            start = a8["pass_"] - 128 * slope
            a = arms.get(lk if lk in arms else "L2")
            back = a["full"] - a["pass_"]
            zg = floors(lv, 16)["chain_cyc"] * CP_PHI / F / 1e3
            sup = CP_SUP[lk]
            ring = ring_S(lv["kb"], lv["extra"]) / F / 1e3
            cand = {"chain (zero-gap)": zg, "supply": sup, "ring": ring}
            b = max(cand, key=cand.get)
            st = start + (2.5 if lk == "L4" else 0.0)
            T = st + sh["L"] * cand[b] + back
            meas = a["full"] if lk in arms else None
            J["cp"][f"{sk}|{lk}"] = dict(T=T, bind=b, cand=cand, meas=meas, slope=slope, start=start, back=back)
            p(f"| {sh['label']} | {lk} | {st:.1f} | {back:.1f} | {slope:.3f} | {zg:.3f} | {sup:.3f} | {b} | {T:.1f} | "
              f"{fmt(meas)} {a['src'] if lk in arms else '(model on cp2SJ)'} | {fmt((meas - T) if meas else None)} |")
    p("  phi: chain inflation at M 48 = 0.597 / 0.5218 (bnd1). CP supply: route 0.611 (SRQH, bnd1); RA off c_rec 1.7 (bnd1/prb1); frame off x0.97;"
      " DS +4 % [E]; cpds1 prices WDSF inside cp2SJ at +1.98 % (8K) / +2.25 % (16K) raw, 'free' DS -0.46 / -0.59 %.")
    (HERE / "out").mkdir(exist_ok=True); (HERE / "out" / "ceiling.txt").write_text("\n".join(out) + "\n")
    (HERE / "out" / "ceiling.json").write_text(json.dumps(J, indent=1, default=str))
    print("\n".join(out))
    if "--fig" in sys.argv:
        fig(J)


def fig(J):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = ["L0s", "L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"]
    xl = ["stock\nf=1", "k8\n+WS1", "+RA", "+lz\n(route)", "+DS-W", "+WDS\nfaithful", "snapshot\nfree", "hand-offs\nfree",
          "ring\nfree", "tensor\npipe"]
    x = list(range(len(ks)))
    lv = {l["k"]: l for l in LEVELS}
    zg = [floors(lv[k], 16)["chain_cyc"] / F / 1e3 for k in ks]
    ring = [ring_S(lv[k]["kb"], lv[k]["extra"]) / F / 1e3 if not lv[k]["ring_free"] else None for k in ks]
    s16 = [16 * lv[k]["c"] / 132 for k in ks]
    s32 = [32 * lv[k]["c"] / 116 * 0.565 / 0.579 for k in ks]
    cps = [CP_SUP[k] for k in ks]
    # measured per-chunk steps (us): (T - I) / 256, or measured slopes
    m16 = {"L0s": (244.6 - 11.4) / 256, "L0": (195.4 - 11.4) / 256, "L1": (168.6 - 17.9) / 256, "L2": 0.5218, "L3": 0.4977, "L4": 0.4887,
           "L5": 0.4668}
    m32 = {"L0s": (250.1 - 11.4) / 256, "L0": (197.5 - 11.4) / 256, "L1": (171.8 - 17.9) / 256, "L2": 0.565}
    C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac", green="#008a17", violet="#6a4ce2")
    fig_, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
    ax.set_facecolor("white")
    def line(ys, col, lab, ls="-", mk="o", lw=2, xs=None):
        xs = xs or x
        pts = [(a, b) for a, b in zip(xs, ys) if b is not None]
        ax.plot([a for a, _ in pts], [b for _, b in pts], ls, color=col, lw=lw, marker=mk, ms=7, label=lab,
                markeredgecolor="white", markeredgewidth=1.5)
    line([m16.get(k) for k in ks], C["blue"], "1x8K H16 measured step [abl / wds1 / wds2; L3-L5 = timing proxies]")
    line([m32.get(k) for k in ks], C["orange"], "1x8K H32 measured step [tr1 / sc1a]")
    line(zg, C["violet"], "zero-gap chain floor (tr1 tc + CUDA legs, >= ub MMA latency)", ls="--", mk="s")
    line(ring, C["magenta"], "chain-CTA ring-ingest floor (sup1, grows with record bytes)", ls="--", mk="D")
    line(s16, C["aqua"], "server floor H16 non-CP (16 c_rec / 132)", ls=":", mk="^")
    line(s32, C["green"], "server floor H32 (32 c_rec / 116, calibrated to server-alone 0.953)", ls=":", mk="^")
    line(cps, C["yellow"], "server floor H16 CP cp2SJ (32 rec / 100 servers)", ls=":", mk="v")
    for i, k in enumerate(ks):
        if m16.get(k) is not None:
            ax.annotate(f"{m16[k]:.3f}", (i, m16[k]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color="#191919")
    ax.annotate("route: ring floor\n0.455 < step 0.522", (3, 0.455), textcoords="offset points", xytext=(20, -30), fontsize=7.5,
                color="#666666", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    ax.annotate("H32: servers 0.565 = chain 0.565\n(co-bound: offload crossover reached at lz)", (3, 0.565), textcoords="data",
                xytext=(6.0, 0.672), fontsize=7.5, color="#666666", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    ax.annotate("CP H16: supply 0.611 >= chain 0.597\n(past the crossover: more offload costs 1:1)", (4, 0.635), textcoords="data",
                xytext=(6.0, 0.745), fontsize=7.5, color="#666666", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(xl, fontsize=8.5)
    ax.set_ylabel("us per chunk-step (32 tokens of one chain)", fontsize=9.5)
    ax.set_xlabel("offloading level  (left: measured kernels | middle: DS proxies / faithful predictions | right: idealised bounds)", fontsize=9)
    ax.set_ylim(0.15, 1.0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axvspan(3.5, 5.5, color="#f4f4f4", zorder=0)
    ax.axvspan(5.5, 9.5, color="#fafafa", zorder=0)
    ax.set_title("KDA prefill on B200: chain floors fall, prep / ingest floors rise as work is offloaded (ceil1)", fontsize=11, loc="left")
    ax.legend(fontsize=7.3, loc="upper right", frameon=False, bbox_to_anchor=(1.0, 1.0))
    fig_.text(0.01, 0.005, "Sources: abl_report (H16 calls, I 11.4 / 17.9), tr1_report (H32 legs, calls), wds2 (slopes, sup1 S = 819 cyc),"
              " hy2 sv_ub (MMA 623 / pipe 417), ralz1 c_rec ratios, bnd1 (CP 0.597 / 0.611).  cyc->us at 1.80 GHz.", fontsize=6.5, color="#666666")
    fig_.tight_layout(rect=(0, 0.02, 1, 1))
    outp = HERE / "out" / "ceiling_ladder.png"
    fig_.savefig(outp)
    print("figure ->", outp)


if __name__ == "__main__":
    main()
