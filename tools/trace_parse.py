"""Parsers of the persistent kernels' in-kernel trace buffers (numpy only; no torch, no GPU).  Used by tools/ktrace.py on the box and by
tests/test_profiling.py offline.

Two stamp families, one per kind of arm (tools/ktrace.py picks the family from the arm's knobs):

  clg   RA hybrid arms of the `persistent` generator.  Twin = arm | P42_ bits 67-68 (CLG 3: per-chunk clock64 stamps of every chain CTA)
        | P37_ bit 8 (SLOG: per-CTA (globaltimer, clock64) pairs at entry / prologue / exit) [| P37_ bit 4 (RLOG: ring / server log)].
        All three land in the hybrid timer buffer (forward.HY["tbuf"], int64 words):
          CLG   word CLG0 + (cta * CLG_MAXC + chunk) * CLG_K + slot      (slots: CLG_SLOTS below)
          SLOG  word R65_SL + cta * R65_SLW + 2 k (globaltimer ns) / + 1 (clock64);  + 120 smid, + 121 pieces (> 0: chain CTA), + 122 written
          RLOG  word R64_LOG + ((chain * 5 + instance) * R64_LR + record) * 32 + field   (dumped raw, not parsed here)
  htr   every other arm the kernel lets trace (k8 family, stock / tuned hybrids, REPLAY).  Twin = arm | TRACE_ 1 | P24_ bit 1 (branch-free
        stamps) | P25_ bit 8 (extra stamps) | P36_ bit 0 (HTR: ring-warp and dumper stamps).  Buffer = forward.TRACE["buf"]:
          [0, TR_NP) per-piece chunk bases   [TR_NP, TR_EV0) per-CTA header (TR_HDR words: 0 smid, 1 / 2 globaltimer / clock64 at start,
          3 / 4 at end)   [TR_EV0, ...) events [cta][row < TR_MAXC][TR_SLOTS] = clock64 (0 = not stamped)

Chain-step legs (cycles of the chain SM's clock; one step t -> t + 1):
  clg  wake (C_FIN(t) -> C_QK(t+1)), image (snapshot), sig_u1 (-> MMA1-U issue), u1_exec (MMA1-U), u2r (U2->R), m4a_is (-> MMA4a issue),
       m4a_fin (MMA4a -> FIN);  means over chain CTAs x chunks [T0, N - T1)  (the hy1 / tr1 rules)
  htr  every chain stamp relative to C_QK(c), median over steady chunks (16 skipped at both ends), then the chain WG's loop in order
Classes: cuda (CUDA-core work on the chain WG), tc (tensor pipe), issue (MMA warp: signal -> MMA issued), wait (nothing on the chain path).
Cycles -> ns with the in-kernel clock: clg = median over chain CTAs of (clock64 / globaltimer) over each CTA's life (SLOG); htr = median
over CTAs of the trace header's (end - start) clock64 / globaltimer.

Buffer offsets come from the generator's kernel module (read from its source: no cutlass import needed); the event-name tables are the
measurement rounds' (they are only comments in the kernel; tests/test_profiling.py checks them against those comments)."""
import csv
import json
import pathlib
import re
import statistics

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLASSES = ("cuda", "tc", "issue", "wait")

# ------------------------------------------------------------------------------------------------ constants from the kernel modules
_KC = {}
KNAMES = ("TR_NP", "TR_HDR", "TR_NCTA", "TR_MAXC", "TR_SLOTS", "CLG0", "CLG_NCTA", "CLG_MAXC", "CLG_K", "R65_SL", "R65_SLW", "R64_LOG",
          "R64_LR")


def kconst(generator="persistent"):
    """{name: int} of the trace-buffer constants of generator `generator` (kda_b200/<generator>/kernel.py top-level `NAME = <int>`);
    names the generator lacks are absent (persistent_cph has no CLG / SLOG)"""
    if generator not in _KC:
        src = (ROOT / "kda_b200" / generator / "kernel.py").read_text()
        out = {}
        for n in KNAMES:
            m = re.search(rf"^{n}\s*=\s*(\d+)\b", src, re.M)
            if m:
                out[n] = int(m.group(1))
        if "TR_NP" in out:
            out["TR_EV0"] = out["TR_NP"] + out["TR_NCTA"] * out["TR_HDR"]
        _KC[generator] = out
    return _KC[generator]


# ------------------------------------------------------------------------------------------------ clg: per-chunk chain stamps
CLG_SLOTS = dict(C_FIN=0, C_QK=1, C_SNAP=2, C_U2A=3, C_U2=4, M_TT=5, M_HW=6, M_U1=7, M_4A=8, M_4B=9)
CLG_T0, CLG_T1 = 25, 5            # steady window: chunks [T0, N - T1 - 1)
CLG_LEGS = (("wake", "C_QK", 1, "C_FIN", 0), ("image", "C_SNAP", 1, "C_QK", 1), ("sig_u1", "M_U1", 1, "C_SNAP", 1),
            ("u1_exec", "C_U2A", 1, "M_U1", 1), ("u2r", "C_U2", 1, "C_U2A", 1), ("m4a_is", "M_4A", 1, "C_U2", 1),
            ("m4a_fin", "C_FIN", 1, "M_4A", 1), ("period", "C_FIN", 1, "C_FIN", 0), ("mma_free", "M_HW", 1, "M_4B", 0),
            ("hw_late", "M_HW", 1, "C_SNAP", 1), ("tt", "M_TT", 1, "M_HW", 1))
CLG_ORDER = ("image", "sig_u1", "u1_exec", "u2r", "m4a_is", "m4a_fin", "wake")
CLG_CLASS = dict(image="cuda", u2r="cuda", u1_exec="tc", m4a_fin="tc", sig_u1="issue", m4a_is="issue", wake="wait")
CLG_LABEL = dict(image="snapshot (bf16 image)", u2r="U2->R", u1_exec="MMA1-U", m4a_fin="MMA4a", sig_u1="-> MMA1-U", m4a_is="-> MMA4a",
                 wake="-> next QK")


def clg_rows(tbuf, k=None):
    """the CLG region of a whole HY['tbuf'] (1-D int64) -> [CLG_NCTA, CLG_MAXC, CLG_K]"""
    k = k or kconst("persistent")
    n = k["CLG0"] + k["CLG_NCTA"] * k["CLG_MAXC"] * k["CLG_K"]
    w = np.asarray(tbuf, dtype=np.int64).reshape(-1)
    if w.size < n:
        raise ValueError(f"timer buffer of {w.size} words < {n}: not a CLG twin's buffer")
    return w[k["CLG0"]:n].reshape(k["CLG_NCTA"], k["CLG_MAXC"], k["CLG_K"])


def clg_summarize(clg, chunks):
    """clg [ncta, rows >= chunks, K] (any subset of CTAs; zeros = not stamped) -> dict(ctas, legs {name: median}, legs_mean, n,
    stamped, hw_late_frac, seven_sum_mean); chain CTAs = rows with any C_FIN among the first `chunks` chunks"""
    clg = _pad(np.asarray(clg, dtype=np.int64), max(CLG_SLOTS.values()) + 1)
    S = CLG_SLOTS
    nc = min(int(chunks), clg.shape[1])
    rows = [b for b in range(clg.shape[0]) if clg[b, :nc, S["C_FIN"]].any()]
    out = dict(ctas=len(rows), chunks=int(chunks), legs={}, legs_mean={}, n={})
    if not rows:
        return out
    out["stamped"] = sorted(nm for nm, s in S.items() if clg[rows, :nc, s].any())
    vals = {nm: [] for nm, *_ in CLG_LEGS}
    for b in rows:
        blk = clg[b]
        for t in range(CLG_T0, nc - CLG_T1 - 1):
            for nm, a, da, c, dc in CLG_LEGS:
                x, y = int(blk[t + da, S[a]]), int(blk[t + dc, S[c]])
                if x and y:
                    vals[nm].append(x - y)
    for nm, xs in vals.items():
        if xs:
            out["legs"][nm] = round(statistics.median(xs), 1)
            out["legs_mean"][nm] = round(sum(xs) / len(xs), 1)
            out["n"][nm] = len(xs)
    hl = vals.get("hw_late") or []
    if hl:
        out["hw_late_frac"] = round(sum(1 for x in hl if x > 0) / len(hl), 3)
        out["hw_late_pos_mean"] = round(sum(max(0, x) for x in hl) / len(hl), 1)
    if all(k in out["legs_mean"] for k in CLG_ORDER) and "period" in out["legs_mean"]:
        out["seven_sum_mean"] = round(sum(out["legs_mean"][k] for k in CLG_ORDER), 1)
    return out


def _pad(x, slots):
    """stamp arrays trimmed to fewer slots (fixtures) -> zero-padded to `slots`"""
    if x.shape[-1] >= slots:
        return x
    return np.concatenate([x, np.zeros(x.shape[:-1] + (slots - x.shape[-1],), x.dtype)], axis=-1)


def clg_legs(s):
    """clg_summarize -> [(label, class, cycles)] in loop order (means)"""
    lm = s.get("legs_mean") or {}
    return [(CLG_LABEL[k], CLG_CLASS[k], float(lm[k])) for k in CLG_ORDER if k in lm]


def clg_per_chunk(clg, chunks):
    """per (chain CTA, chunk t >= 1): the step's legs in cycles -> list of dicts (the raw material of the means above)"""
    clg = _pad(np.asarray(clg, dtype=np.int64), max(CLG_SLOTS.values()) + 1)
    S = CLG_SLOTS
    nc = min(int(chunks), clg.shape[1])
    out = []
    for b in range(clg.shape[0]):
        if not clg[b, :nc, S["C_FIN"]].any():
            continue
        for t in range(0, nc - 1):
            r = dict(row=b, chunk=t + 1)
            for nm, a, da, c, dc in CLG_LEGS:
                x, y = int(clg[b, t + da, S[a]]), int(clg[b, t + dc, S[c]])
                r[nm] = (x - y) if (x and y) else None
            out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ slog: per-CTA start / exit stamps
SLOG_K = dict(entry=0, prologue=1, cmp_exit=2, epi_exit=3, mma_exit=4, mma_entry=5, ld_entry=6, ld_exit=7, barrier=8, exit=9)


def slog_rows(tbuf, k=None):
    """the SLOG region of a whole HY['tbuf'] -> [NCTA, R65_SLW]"""
    k = k or kconst("persistent")
    ncta = k["CLG_NCTA"]
    w = np.asarray(tbuf, dtype=np.int64).reshape(-1)
    n = k["R65_SL"] + ncta * k["R65_SLW"]
    if w.size < n:
        raise ValueError(f"timer buffer of {w.size} words < {n}: not a SLOG twin's buffer")
    return w[k["R65_SL"]:n].reshape(ncta, k["R65_SLW"])


def _med(x):
    x = sorted(v for v in x if v is not None)
    if not x:
        return None
    n = len(x)
    return float(x[n // 2]) if n % 2 else 0.5 * (x[n // 2 - 1] + x[n // 2])


def _d(a, b):
    return (b - a) if (a is not None and b is not None) else None


def slog_ctas(sl):
    """sl [NCTA, SLW] -> per written CTA: dict(cta, smid, role, pieces, entry_ns / prologue_ns / mma_exit_ns / exit_ns relative to the
    earliest entry, life_ns, life_cyc, clk_ghz = its clock64 / globaltimer over its life (k0 -> k8, or k9 without k8))"""
    sl = np.asarray(sl, dtype=np.int64)
    W = sl.shape[1]

    def gt(b, k):
        v = int(sl[b, 2 * k])
        return v or None

    def ck(b, k):
        v = int(sl[b, 2 * k + 1])
        return v or None
    ctas = [b for b in range(sl.shape[0]) if W > 122 and sl[b, 122] == 1 and sl[b, 0]]
    if not ctas:
        return []
    t0 = min(gt(b, 0) for b in ctas)
    out = []
    for b in ctas:
        e = 8 if gt(b, 8) else 9
        dc, dn = _d(ck(b, 0), ck(b, e)), _d(gt(b, 0), gt(b, e))
        out.append(dict(cta=b, smid=int(sl[b, 120]), role="chain" if sl[b, 121] > 0 else "server", pieces=int(sl[b, 121]),
                        entry_ns=_d(t0, gt(b, 0)), prologue_ns=_d(t0, gt(b, 1)), mma_exit_ns=_d(t0, gt(b, 4)), exit_ns=_d(t0, gt(b, 9)),
                        life_ns=_d(gt(b, 0), gt(b, 9)), life_cyc=_d(ck(b, 0), ck(b, 9)),
                        clk_ghz=(dc / dn) if (dc and dn and dn > 0) else None))
    return out


def slog_summarize(sl):
    """per-CTA rows -> dict(ctas, chain_ctas, srv_ctas, span_ns, entry_skew_ns, chain / srv medians, chain.cta_clk_med = the in-kernel
    clock the legs are converted with)"""
    rows = slog_ctas(sl)
    if not rows:
        return dict(ctas=0, why="no SLOG stamps")
    ch = [r for r in rows if r["role"] == "chain"]
    sv = [r for r in rows if r["role"] == "server"]

    def stats(xs, nd=4):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None, None, None
        return round(_med(xs), nd), round(min(xs), nd), round(max(xs), nd)
    out = dict(ctas=len(rows), chain_ctas=len(ch), srv_ctas=len(sv), span_ns=max((r["exit_ns"] or 0) for r in rows),
               entry_skew_ns=max((r["entry_ns"] or 0) for r in rows))
    for nm, grp in (("chain", ch), ("srv", sv)):
        if not grp:
            continue
        d = {k: _med([r[k] for r in grp]) for k in ("entry_ns", "prologue_ns", "mma_exit_ns", "exit_ns", "life_ns")}
        d["cta_clk_med"], d["cta_clk_min"], d["cta_clk_max"] = stats([r["clk_ghz"] for r in grp])
        out[nm] = d
    return out


# ------------------------------------------------------------------------------------------------ htr: the TRACE_ build's event slots
HTR_EVENTS = {0: "C_QK", 1: "C_OF0", 2: "C_OF1", 3: "C_SNAP", 4: "C_VF", 5: "C_OO", 6: "C_DV", 7: "C_U2A", 8: "C_U2LO", 9: "C_U2",
              10: "C_FIN", 11: "E_OFT", 12: "E_FIN", 13: "E_QK", 14: "E_DEC", 15: "E_OF", 16: "E_OLD", 17: "E_OST", 18: "M_U1", 19: "M_OE",
              20: "M_O1", 21: "M_3", 22: "M_4L", 23: "M_4A", 24: "M_4B", 25: "L_VF", 26: "L_V", 27: "P_RF", 28: "P_GE", 29: "P_SF",
              30: "P_GR", 31: "P_GS", 32: "P_QR", 33: "P_DEC", 34: "P_GM", 35: "P_GST", 36: "P_SOL", 37: "P_CMB", 38: "P_QKA", 39: "P_RST",
              40: "P_GI", 41: "M_SI", 42: "M_UI", 43: "M_QW", 44: "M_VP", 46: "C_TW", 47: "E_TW", 59: "M_VF", 62: "L_PF", 63: "C_VR",
              64: "R_BEG", 65: "R_RDY", 66: "R_FR", 67: "R_LI", 68: "R_LD", 69: "R_CN",
              70: "D_CON", 71: "D_TAB", 72: "D_RF", 73: "D_QK", 74: "D_SF", 75: "D_REL"}
HTR_IX = {v: k for k, v in HTR_EVENTS.items()}
HTR_SKIP = 16                     # steady window: chunks [16, last - 16)
C32 = 32


def htr_arrays(buf, G, k=None):
    """raw TRACE['buf'] -> (ev [G, rows, SLOTS] relative to each CTA's clock64 start (0 = missing), hdr [G, 5] raw, bases [TR_NP])"""
    k = k or kconst("persistent_cph")
    buf = np.asarray(buf, dtype=np.int64).reshape(-1)
    G = int(min(G, k["TR_NCTA"]))
    hdr = buf[k["TR_NP"]:k["TR_EV0"]].reshape(k["TR_NCTA"], k["TR_HDR"])[:G, :5].copy()
    n = k["TR_NCTA"] * k["TR_MAXC"] * k["TR_SLOTS"]
    ev = buf[k["TR_EV0"]:k["TR_EV0"] + n].reshape(k["TR_NCTA"], k["TR_MAXC"], k["TR_SLOTS"])[:G]
    used = np.nonzero(ev.any(axis=(0, 2)))[0]
    rows = int(used.max()) + 1 if used.size else 1
    ev = ev[:, :rows, :].copy()
    c0 = hdr[:, 2][:, None, None]
    rel = np.where(ev != 0, ev - c0, 0)
    return rel, hdr, buf[:k["TR_NP"]].copy()


def htr_clock_ghz(hdr):
    """clock64 cycles per globaltimer ns, median over CTAs (the SM clock during the launch)"""
    hdr = np.asarray(hdr, dtype=np.int64)
    dg = (hdr[:, 3] - hdr[:, 1]).astype(np.float64)
    dc = (hdr[:, 4] - hdr[:, 2]).astype(np.float64)
    ok = (dg > 1000) & (dc > 0)
    return float(np.median(dc[ok] / dg[ok])) if ok.any() else None


def htr_chain_ctas(T):
    hy = T["meta"].get("hy")
    return list(range(int(hy["nch"]) if hy else int(T["meta"]["G"])))


def htr_steady(T, skip=HTR_SKIP):
    """median of every chain-CTA stamp relative to C_QK(c) over steady chunks, and the step C_QK(c+1) - C_QK(c)"""
    ev = T["ev"]
    acc, step = {}, []
    for r in htr_chain_ctas(T):
        if r >= ev.shape[0]:
            continue
        qk = ev[r, :, HTR_IX["C_QK"]]
        ch = np.nonzero(qk)[0]
        if len(ch) < 2 * skip + 8:
            continue
        ch = ch[(ch >= skip) & (ch < ch.max() - skip)]
        for c in ch:
            if qk[c + 1] == 0:
                continue
            step.append(qk[c + 1] - qk[c])
            for s, nm in HTR_EVENTS.items():
                if s >= ev.shape[2]:
                    continue
                v = ev[r, c, s]
                if v != 0 and abs(v - qk[c]) < 60000:
                    acc.setdefault(nm, []).append(v - qk[c])
    n = len(step)
    rel = {k: float(np.median(v)) for k, v in acc.items() if len(v) > 0.5 * n}
    return dict(rel=rel, T=float(np.median(step)) if step else None, n=n,
                T_p10=float(np.percentile(step, 10)) if step else None, T_p90=float(np.percentile(step, 90)) if step else None)


def htr_legs(rel, T):
    """the chain WG's loop of one step in order: [(label, class, start, end)], sums to T"""
    g = rel.get
    L, t = [], 0.0

    def add(lb, fam, end):
        nonlocal t
        if end is not None and end > t:
            L.append((lb, fam, t, end))
            t = end
    if g("C_SNAP") is not None:
        add("snapshot", "cuda", g("C_OF0"))
        add("OFIN wait", "wait", g("C_OF1"))
        add("snapshot", "cuda", g("C_SNAP"))
    if g("M_U1") is not None and g("C_OO") is not None and g("M_U1") < g("C_OO"):
        add("-> MMA1-U" if g("C_SNAP") is not None else "QK -> MMA1-U", "issue", g("M_U1"))
        add("MMA1-U", "tc", g("C_OO"))
    else:
        add("OOUT wait", "wait", g("C_OO"))
    if g("C_VF") is not None and g("C_VF") > t:
        add("V wait", "wait", g("C_VF"))
    add("dv", "cuda", g("C_DV"))
    if g("M_3") is not None and g("C_U2A") is not None and g("M_3") < g("C_U2A"):
        add("-> MMA3", "issue", g("M_3"))
        add("MMA3", "tc", g("C_U2A"))
    else:
        add("MMA3 wait", "wait", g("C_U2A"))
    add("U2->R", "cuda", g("C_U2"))
    if g("M_4A") is not None and g("C_FIN") is not None and t < g("M_4A") < g("C_FIN"):
        add("-> MMA4a", "issue", g("M_4A"))
        add("MMA4a", "tc", g("C_FIN"))
    else:
        add("FIN wait", "wait", g("C_FIN"))
    add("-> next QK", "wait", T)
    return L


def htr_ring(T, skip=HTR_SKIP):
    """hybrid / REPLAY: per steady chunk the record's landing lead C_QK(c) - R_LD(c) and ready lead C_QK(c) - R_RDY(c)"""
    ev = T["ev"]
    if ev.shape[2] <= HTR_IX["R_LD"]:
        return None
    lds, rds, late = [], [], 0
    for r in htr_chain_ctas(T):
        if r >= ev.shape[0]:
            continue
        qk, ld, rd = ev[r, :, HTR_IX["C_QK"]], ev[r, :, HTR_IX["R_LD"]], ev[r, :, HTR_IX["R_RDY"]]
        ch = np.nonzero(qk & ld)[0] if ld.any() else []
        for c in ch:
            if c < skip:
                continue
            lds.append(qk[c] - ld[c])
            if rd[c]:
                rds.append(qk[c] - rd[c])
            late += (qk[c] - ld[c]) < 300
    if not lds:
        return None
    return dict(land_lead_med=float(np.median(lds)), land_lead_p10=float(np.percentile(lds, 10)),
                ready_lead_med=float(np.median(rds)) if rds else None, late_share=late / len(lds), n=len(lds))


def htr_ctas(T):
    """per CTA of the launch: smid, role, entry / exit ns relative to the earliest start (globaltimer), clock64 / globaltimer"""
    hdr = np.asarray(T["hdr"], dtype=np.int64)
    if not hdr.size:
        return []
    nch = len(htr_chain_ctas(T))
    ok = hdr[:, 1] != 0
    if not ok.any():
        return []
    g0 = int(hdr[ok, 1].min())
    out = []
    for b in range(hdr.shape[0]):
        if not hdr[b, 1]:
            continue
        dg, dc = int(hdr[b, 3] - hdr[b, 1]), int(hdr[b, 4] - hdr[b, 2])
        out.append(dict(cta=b, smid=int(hdr[b, 0]), role="chain" if b < nch else "server", entry_ns=int(hdr[b, 1]) - g0,
                        exit_ns=(int(hdr[b, 3]) - g0) if hdr[b, 3] else None, life_ns=dg if hdr[b, 3] else None,
                        life_cyc=dc if hdr[b, 4] else None, clk_ghz=(dc / dg) if (dg > 1000 and dc > 0) else None))
    return out


def htr_summarize(T):
    """T = dict(ev, hdr, meta(G, hy)) -> period, legs, by_class, ring slack, f_ghz"""
    s = htr_steady(T)
    out = dict(period=s["T"], period_p10=s["T_p10"], period_p90=s["T_p90"], n=s["n"], f_ghz=htr_clock_ghz(T["hdr"]))
    if s["T"]:
        out["legs"] = [(lb, fam, round(b - a, 1)) for lb, fam, a, b in htr_legs(s["rel"], s["T"])]
        out["rel"] = {k: round(v, 1) for k, v in s["rel"].items()}
    out["ring"] = htr_ring(T)
    return out


# ------------------------------------------------------------------------------------------------ npz round trip
def save_npz(path, kind, meta, **arrays):
    """one traced arm: kind 'clg' (arrays clg [ctas, chunks + 1, K] of the chain rows, clg_ctas, slog [NCTA, SLW], rlog (optional)) or
    'htr' (arrays ev / hdr / bases of htr_arrays); meta: arm, spec, shape, G, nch, chunks, hy, generator, knobs ..."""
    np.savez_compressed(path, kind=np.array(kind), meta_json=np.array(json.dumps(meta, default=str)), **arrays)


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["kind"] = str(d.get("kind", "clg" if "clg" in d else "htr"))
    d["meta"] = json.loads(str(d.pop("meta_json"))) if "meta_json" in d else {}
    return d


def summarize_npz(d):
    """a load_npz dict -> dict(kind, period_cyc, f_ghz, ns_per_chunk, legs, by_class, ctas (per-CTA rows), detail)"""
    kind = d["kind"]
    if kind == "clg":
        chunks = int(d.get("chunks", d["meta"].get("chunks", 0)))
        cs = clg_summarize(d["clg"], chunks)
        legs = clg_legs(cs)
        sl = d.get("slog")
        ss = slog_summarize(sl) if sl is not None else dict(ctas=0)
        f = (ss.get("chain") or {}).get("cta_clk_med")
        P = (cs.get("legs_mean") or {}).get("period")
        rows = slog_ctas(sl) if sl is not None else []
        detail = dict(clg=cs, slog=ss)
    else:
        T = dict(ev=d["ev"].astype(np.int64), hdr=d["hdr"].astype(np.int64), meta=d["meta"])
        hs = htr_summarize(T)
        legs = [(lb, fam, float(v)) for lb, fam, v in (hs.get("legs") or [])]
        f, P = hs.get("f_ghz"), hs.get("period")
        rows = htr_ctas(T)
        detail = dict(htr={k: v for k, v in hs.items() if k != "legs"})
    return dict(kind=kind, period_cyc=P, f_ghz=f, ns_per_chunk=(P / f) if (P and f) else None, legs=legs, by_class=by_class(legs),
                ctas=rows, detail=detail)


def by_class(legs):
    out = {c: 0.0 for c in CLASSES}
    for _, c, v in legs:
        out[c] += v
    return out


# ------------------------------------------------------------------------------------------------ tables
LEG_COLS = ["arm", "stamps", "period (cyc)", "ns / chunk", "cuda", "tc", "issue", "wait", "call T (µs)", "twin bitwise", "FP64 o_max"]


def leg_row(label, kind, s, call_us=None, bitwise=None, o_max=None):
    """one row of the chain-leg table (profiles/chain_legs_tr1.csv columns; cycles and ns rounded as there)"""
    b = s["by_class"]
    P, ns = s.get("period_cyc"), s.get("ns_per_chunk")
    return [label, kind, f"{P or 0:.0f}", f"{ns or 0:.0f}"] + [f"{b.get(c, 0):.0f}" for c in CLASSES] + \
        ["" if call_us is None else call_us, "" if bitwise is None else bitwise, "" if o_max is None else o_max]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
