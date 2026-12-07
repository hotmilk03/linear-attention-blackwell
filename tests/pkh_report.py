"""PKH round report: gates, timing vs the frozen predictions, and the PREREG decision rules (pkh1: results/pkh1/PREREG_PKH1.md §5;
pkh2: results/pkh2/PREREG_PKH2.md §6; pkh3: results/pkh3/PREREG_PKH3.md §6; pkh4a: results/pkh4/PREREG_PKH4A.md §6; chosen by the
prediction file's "round" field, tests/pkh_pred.py).
  python tests/pkh_report.py pkh1.jsonl results/pkh1/pkh1_pred.json"""
import collections
import json
import statistics
import sys


def main(jl, predf):
    D = json.load(open(predf))
    P, rnd = D["rows"], D.get("round", "pkh1")
    R = [json.loads(x) for x in open(jl) if x.startswith("{")]
    gates = collections.defaultdict(list)
    times = collections.defaultdict(lambda: collections.defaultdict(list))
    meta, errs, hangs = {}, [], [r for r in R if r.get("kind") == "hang"]
    for r in R:
        k = r.get("kind")
        if k == "gate":
            gates[r["row"]].append(r)
        elif k == "time":
            times[r["row"]][r["spec"]].append((r["phase"], r["us"], r.get("ghz")))
        elif k == "arm":
            meta[(r["row"], r["spec"])] = r
            if r.get("error"):
                errs.append(r)
    print("## Gates")
    bad = [g for v in gates.values() for g in v if g.get("ok") is False]
    for row, gs in gates.items():
        for g in gs:
            if g.get("ok") is False or g["gate"] in ("stress", "fp64_vs_k8", "bitwise_vs_ra") or g.get("expect"):
                print(f"  {row:12s} {g['gate']:16s} {g.get('spec', ''):34s} ok={g.get('ok')} "
                      + " ".join(f"{k}={g[k]}" for k in ("ratios", "bad", "n", "o", "s", "o_maxdiff", "o_nbad", "s_maxdiff", "error", "expect")
                                 if k in g and (k not in ("o", "s") or g.get("expect"))))
    print(f"  gate records {sum(len(v) for v in gates.values())}, failed {len(bad)}, arm errors {len(errs)}, hangs {len(hangs)}")
    for e in errs:
        print(f"  ERROR {e['row']} {e['spec']}: {e['error']}")
    for h in hangs:
        print(f"  HANG {h}")
    xn = "route" if rnd == "pkh1" else "base"
    print(f"\n## Timing (us: median of rounds; full = the G+T+S process, rep = the replicate process{'' if rnd == 'pkh1' else '(es)'}; "
          f"ratio vs the row's {xn})")
    print(f"| row | arm | full | rep | mean | x {xn} | pred | meas / pred | plan (m, span, servers) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    summ = {}
    for row, sp in times.items():
        pr = P.get(row, {})
        route = pr.get("route")
        base = pr.get("base") or route
        mean = {s: statistics.mean(x[1] for x in v) for s, v in sp.items()}
        for s, v in sp.items():
            full = next((x[1] for x in v if x[0] == "full"), None)
            rep = " / ".join(str(x[1]) for x in v if x[0] == "time")
            pu = pr.get("pred_us", {}).get(s)
            xr = mean[s] / mean[base] if base in mean else None
            md = (meta.get((row, s)) or {}).get("meta") or {}
            plan = f"m {md.get('pkh_m')} span {md.get('makespan')} S {md.get('nsrv')}" if md.get("mode") == "pkh" else md.get("mode", "")
            print(f"| {row} | {s.split(':', 1)[1]} | {full or ''} | {rep or ''} | {mean[s]:.1f} | {'' if xr is None else f'{xr:.3f}'} | "
                  f"{pu or ''} | {'' if not pu else f'{mean[s] / pu:.3f}'} | {plan} |")
        summ[row] = dict(mean=mean, route=route, base=base, pick=pr.get("router_pkh_pick"), role=pr.get("role"), pred=pr.get("pred_us", {}))
    print(f"\n## Decision rules (PREREG §{5 if rnd == 'pkh1' else 6})")
    g_ok = not bad and not errs and not hangs
    print(f"  G  every gate (bitwise vs k8, FP64, graph == eager, stress, no hang / error): {'PASS' if g_ok else 'FAIL -> PKH NO-GO'}")
    if rnd == "pkh2":
        return rules_pkh2(summ, P, g_ok, [r for r in P if r not in summ])
    if rnd.startswith("pkh4a") or rnd == "pkh4b":     # pkh4a and its vast split pkh4a1 / pkh4a2 (ADOPT rows in pkh4a1); pkh4b: ADOPT per H
        # PREREG_PKH4A §6 G: a failed gate / error of a PKH-RAH arm or a hang -> NO-GO; a missing RA reference or any other failure voids
        # its row (counted as missing)
        isr = lambda sp: "pkh" in (sp or "") and "_rahWTME_" in (sp or "")     # noqa: E731
        void_g = [g for g in bad if isr(g.get("spec")) and "reference" in str(g.get("error", ""))]
        pk_bad = [g for g in bad if isr(g.get("spec")) and g not in void_g] + [e for e in errs if isr(e["spec"])]
        void = sorted({g["row"] for g in bad if g not in pk_bad} | {e["row"] for e in errs if e not in pk_bad})
        g4 = not pk_bad and not hangs
        nbw = [g for v in gates.values() for g in v if g["gate"] == "bitwise_vs_ra"]
        print(f"  G  (pkh4a) PKH-RAH gates / errors: {len(pk_bad)} failed, hangs {len(hangs)} -> {'PASS' if g4 else 'FAIL -> PKH-RAH NO-GO'}; "
              f"bitwise_vs_ra {sum(1 for g in nbw if g.get('ok'))}/{len(nbw)}; rows voided by a non-PKH-RAH failure: {void or 'none'}")
        for r in void:
            summ.pop(r, None)
        return rules_pkh4a(summ, P, g4, [r for r in P if r not in summ], rnd)
    if rnd == "pkh3":
        # PREREG_PKH3 §6 G: a failed gate / error of a PKH arm or a hang -> NO-GO; any other failure voids its row (counted as missing)
        pk_bad = [g for g in bad if "pkh" in (g.get("spec") or "")] + [e for e in errs if "pkh" in e["spec"]]
        void = sorted({g["row"] for g in bad if g not in pk_bad} | {e["row"] for e in errs if e not in pk_bad})
        g3 = not pk_bad and not hangs
        print(f"  G  (pkh3) PKH-arm gates / errors: {len(pk_bad)} failed, hangs {len(hangs)} -> {'PASS' if g3 else 'FAIL -> PKH-HYB NO-GO'}; "
              f"rows voided by a non-PKH failure: {void or 'none'}")
        for r in void:
            summ.pop(r, None)
        return rules_pkh3(summ, P, g3, [r for r in P if r not in summ])

    def ratio(row, spec):
        s = summ.get(row)
        if not s or spec not in s["mean"] or s["route"] not in s["mean"]:
            return None
        return s["mean"][spec] / s["mean"][s["route"]]

    pk16, pk24 = ratio("mix8k:16", "route:pkh48_x5mnq1_w2"), ratio("mix8k:24", "route:pkh56_x5mnq1_w2")
    f = lambda x: "n/a" if x is None else f"{x:.3f}"     # noqa: E731
    print(f"  ADOPT mix8k:16 router pick pkh48 / k8dhs = {f(pk16)} (<= 0.85 with G clean: ADOPT-candidate; <= 0.95: refit; else NO-GO)")
    print(f"  H24   mix8k:24 router pick pkh56 / k8dhs = {f(pk24)} (<= 0.90 PASS)")
    for row, spec, lo in (("mix8k:32", "route:pkh56_x5mnq1_w2", 0.95), ("16x1024:8", "route:pkh64_x5mnq1_w2", 1.10),
                          ("16x1024:16", "route:pkh64_x5mnq1_w2", 1.10)):
        x = ratio(row, spec)
        print(f"  NO-GAIN {row} {spec.split(':')[1]} / k8dhs = {f(x)} (>= {lo} PASS; <= 0.90: the router's keep is wrong)")
    for row, ax in (("mix8k:16", 133.2), ("mix8k:32", 137.5)):
        s_ = summ.get(row)
        if s_ and "route:k8dhs" in s_["mean"]:
            print(f"  BOX   {row} k8dhs {s_['mean']['route:k8dhs']:.1f} vs axes1 {ax}: {s_['mean']['route:k8dhs'] / ax:.3f} (0.95-1.05)")
    for row in ("mix8k:16", "mix8k:24"):
        s = summ.get(row)
        if s:
            pk = {k: v for k, v in s["mean"].items() if "pkh" in k}
            if pk and s["pick"]:
                b = min(pk, key=pk.get)
                pick = "route:" + s["pick"]
                if pick in pk:
                    print(f"  M  {row}: router m {pick} = {pk[pick] / pk[b]:.3f} x best measured {b} (<= 1.05 PASS)")
    c = summ.get("ctrlB:16")
    if c and "route:x5mnq1_w2" in c["mean"]:
        x = c["mean"]["route:x5mnq1_w2"]
        print(f"  C1 ctrlB x5mnq1_w2 {x:.1f} vs 11-22 113.61: {x / 113.61:.3f} (within 0.95-1.05: box comparable)")
        if "route:pkh48_x5mnq1_w2" in c["mean"]:
            print(f"  C2 ctrlB pkh48 (m = chains) / x5mnq1_w2 = {c['mean']['route:pkh48_x5mnq1_w2'] / x:.3f} (within 0.97-1.03 PASS)")
    c = summ.get("ctrl1:16")
    if c:
        for s_, v in c["mean"].items():
            print(f"  C3 ctrl1 {s_} {v:.1f} vs routes.json 53.2: {v / 53.2:.3f} (within 0.95-1.05)")
    return 0 if g_ok else 1


PKH1 = {"mix8k:16": (0.698, 133.4), "mix8k:24": (0.936, 136.4), "mix8k:32": (None, 137.8), "16x1024:16": (None, 101.7)}


def rules_pkh2(summ, P, g_ok, missing):
    """results/pkh2/PREREG_PKH2.md §6 (denominator: the same session's measured k8dhs; the hybrid route on probe / ctrl rows)"""
    f = lambda x: "n/a" if x is None else f"{x:.3f}"     # noqa: E731

    def x(row, spec, den=None):
        s = summ.get(row)
        den = den or (s or {}).get("base")
        if not s or spec not in s["mean"] or den not in s["mean"]:
            return None
        return s["mean"][spec] / s["mean"][den]

    for r in missing:
        print(f"  MISSING row {r} (no timing: hang / deadline / error) -> its rules are not evaluated")
    # R1: second-box replicate
    r1 = []
    for row, lim in (("mix8k:16", 0.85), ("mix8k:24", 0.96)):
        pick = "route:" + (P[row].get("router_pkh_pick") or "")
        v = x(row, pick)
        ok = v is not None and v <= lim
        r1.append(ok)
        rep = None if v is None else v / PKH1[row][0]
        print(f"  R1 {row}: router pick {pick.split(':')[1]} / k8dhs = {f(v)} (<= {lim}: {'PASS' if ok else 'FAIL'}); vs pkh1 "
              f"{PKH1[row][0]}: {f(rep)} ({'replicates' if rep is not None and abs(rep - 1) <= 0.03 else 'differs by > 3 %: report'})")
    # BOX: box comparability vs pkh1 (same harness) and the 11-22 / routes.json anchors
    for row, spec, ref, src in (("mix8k:16", "route:k8dhs", 133.4, "pkh1"), ("mix8k:32", "route:k8dhs", 137.8, "pkh1"),
                                ("16x1024:16", "route:k8dhs", 101.7, "pkh1"), ("ctrlB:16", "route:x5mnq1_w2", 116.2, "pkh1"),
                                ("ctrlB:16", "route:x5mnq1_w2", 113.61, "11-22"),
                                ("ctrl1:16", "route:lzf5dx_rahWTME_x5rnq1_w4", 53.4, "pkh1")):
        s = summ.get(row)
        if s and spec in s["mean"]:
            v = s["mean"][spec] / ref
            print(f"  BOX {row} {spec.split(':')[1]} {s['mean'][spec]:.1f} vs {src} {ref}: {v:.3f} "
                  f"({'within' if 0.95 <= v <= 1.05 else 'OUTSIDE'} 0.95-1.05)")
    c = x("ctrlB:16", "route:pkh48_x5mnq1_w2", "route:x5mnq1_w2")
    print(f"  C2 ctrlB pkh48 (m = chains) / x5mnq1_w2 = {f(c)} (0.97-1.03 {'PASS' if c is not None and 0.97 <= c <= 1.03 else 'FAIL'})")
    # FLIP / KEEP / M / PROBE
    wrong_flip, wrong_keep, mfail = [], [], []
    for row, s in summ.items():
        role = s["role"]
        pk = {k: v for k, v in s["mean"].items() if "pkh" in k}
        if role in ("flip", "replicate") and s["pick"]:
            pick = "route:" + s["pick"]
            v = x(row, pick)
            verdict = "n/a" if v is None else "GAIN CONFIRMED (<= 0.96)" if v <= 0.96 else "NOT HARMFUL (<= 1.00)" if v <= 1.0 \
                else "WRONG FLIP (> 1.00)"
            if v is not None and v > 1.0:
                wrong_flip.append(row)
            pp = s["pred"].get(pick) / s["pred"].get(s["base"]) if s["pred"].get(pick) and s["pred"].get(s["base"]) else None
            print(f"  FLIP {row}: pick {pick.split(':')[1]} / k8dhs = {f(v)} (pred {f(pp)}): {verdict}")
            if len(pk) > 1 and pick in pk:
                b = min(pk, key=pk.get)
                mm = pk[pick] / pk[b]
                if mm > 1.05:
                    mfail.append(row)
                print(f"  M    {row}: router m {pick.split(':')[1]} = {mm:.3f} x best measured {b.split(':')[1]} (<= 1.05 "
                      f"{'PASS' if mm <= 1.05 else 'FAIL'})")
        elif role == "keep" and pk:
            b = min(pk, key=pk.get)
            v = x(row, b)
            verdict = "n/a" if v is None else "KEEP RIGHT (>= 0.96)" if v >= 0.96 else "KEEP MARGINAL (0.90-0.96)" if v > 0.90 \
                else "KEEP WRONG (<= 0.90: missed gain)"
            if v is not None and v <= 0.90:
                wrong_keep.append(row)
            print(f"  KEEP {row}: best PKH arm {b.split(':')[1]} / k8dhs = {f(v)}: {verdict}")
        elif role == "probe" and pk:
            for k in pk:
                v, w = x(row, k, s["route"]), x(row, k)
                print(f"  PROBE {row}: {k.split(':')[1]} / route {s['route'].split(':')[1]} = {f(v)}, / k8dhs = {f(w)} "
                      f"({'candidate: PKH beats the hybrid (<= 0.90)' if v is not None and v <= 0.90 else 'information only'})")
    # MODEL
    mp = sorted((s["mean"][k] / s["pred"][k], row, k) for row, s in summ.items() for k in s["mean"] if "pkh" in k and s["pred"].get(k))
    if mp:
        vals = [v for v, _, _ in mp]
        out = [f"{row} {k.split(':')[1].split('_')[0]} {v:.3f}" for v, row, k in mp if abs(v - 1) > 0.10]
        print(f"  MODEL PKH arms meas / pred: median {statistics.median(vals):.3f}, range {vals[0]:.3f} .. {vals[-1]:.3f} "
              f"({len(vals)} arms); outside +-10 %: {out or 'none'}")
    mk = sorted((s["mean"][s["base"]] / s["pred"][s["base"]], row) for row, s in summ.items()
                if s["base"] == "route:k8dhs" and s["base"] in s["mean"] and s["pred"].get(s["base"]))
    if mk:
        print(f"  MODEL k8dhs meas / pred: " + ", ".join(f"{row} {v:.3f}" for v, row in mk))
    ok = g_ok and all(r1) and not wrong_flip and not wrong_keep and not missing
    print(f"  DEFAULT-ON: {'PROPOSE PKH_DEFAULT_ON = True' if ok else 'NOT YET'} (G {'PASS' if g_ok else 'FAIL'}, R1 "
          f"{'PASS' if all(r1) else 'FAIL'}, wrong flips {wrong_flip or 'none'}, wrong keeps {wrong_keep or 'none'}, m misses "
          f"{mfail or 'none'} (refit only), missing rows {missing or 'none'})")
    return 0 if g_ok else 1


# pkh2 same-harness means (results/pkh2/pkh2_report.txt, Verda spot FIN-03 12-05): the BOX / PROBE anchors of pkh3
PKH2 = {("mix8k:16", "route:k8dhs"): 133.3, ("mix8k:16", "route:pkh48_x5mnq1_w2"): 92.7, ("ctrlB:16", "route:x5mnq1_w2"): 115.0,
        ("ctrlB:16", "route:pkh48_x5mnq1_w2"): 115.0, ("ctrl1:16", "route:lzf5dx_rahWTME_x5rnq1_w4"): 53.3,
        ("cp8a:16", "route:x5mnq1_w2"): 165.5, ("cp8a:16", "route:pkh32_x5mnq1_w2"): 159.8, ("cp8b:16", "route:x4mq1_w2"): 135.7,
        ("cp8b:16", "route:pkh40_x5mnq1_w2"): 114.6, ("cp16:16", "route:x4mq1_w2"): 254.9, ("cp16:16", "route:pkh40_x5mnq1_w2"): 210.3}
PKH2_PROBE = {"cp8a:16": ("route:pkh32_x5mnq1_w2", 0.966), "cp8b:16": ("route:pkh40_x5mnq1_w2", 0.845),
              "cp16:16": ("route:pkh40_x5mnq1_w2", 0.825)}
# rtb1 (Verda spot FIN-03, 11-30, before the RAH u-scale fix fcc76ba, which left timing unchanged (-0.4 %)): information only
RTB1 = {("cp8b:8", "route:rahWTME_x5mnq1_w3"): 100.4, ("a2:16", "route:rahWTME_x5mnq1_w2"): 303.4}


def rules_pkh3(summ, P, g_ok, missing):
    """results/pkh3/PREREG_PKH3.md §6 (the hybrid-domain extension; denominator: the same session's measured route = the pkh2 router's
    pick; mix8k:16 box control: k8dhs)"""
    f = lambda x: "n/a" if x is None else f"{x:.3f}"     # noqa: E731

    def x(row, spec, den=None):
        s = summ.get(row)
        den = den or (s or {}).get("route")
        if not s or spec not in s["mean"] or den not in s["mean"]:
            return None
        return s["mean"][spec] / s["mean"][den]

    for r in missing:
        print(f"  MISSING row {r} (no timing: hang / deadline / error) -> its rules are not evaluated")
    # BOX: comparability with pkh2 (same harness), each arm within +-5 %; PROBE replicate within +-3 %
    box_out = []
    for (row, spec), ref in PKH2.items():
        s = summ.get(row)
        if s and spec in s["mean"]:
            v = s["mean"][spec] / ref
            box_out += [] if 0.95 <= v <= 1.05 else [f"{row} {spec.split(':')[1]}"]
            print(f"  BOX {row} {spec.split(':')[1]} {s['mean'][spec]:.1f} vs pkh2 {ref}: {v:.3f} "
                  f"({'within' if 0.95 <= v <= 1.05 else 'OUTSIDE'} 0.95-1.05)")
    v = x("mix8k:16", "route:pkh48_x5mnq1_w2", "route:k8dhs")
    print(f"  BOX mix8k:16 pkh48 / k8dhs = {f(v)} vs pkh2 0.696 / pkh1 0.698: "
          f"{'replicates' if v is not None and abs(v / 0.696 - 1) <= 0.03 else 'differs by > 3 %: report'}")
    c = x("ctrlB:16", "route:pkh48_x5mnq1_w2", "route:x5mnq1_w2")
    print(f"  C2 ctrlB pkh48 (m = chains) / x5mnq1_w2 = {f(c)} (0.97-1.03 {'PASS' if c is not None and 0.97 <= c <= 1.03 else 'FAIL'})")
    for row, (spec, ref) in PKH2_PROBE.items():
        v = x(row, spec)
        print(f"  PROBE-R {row} {spec.split(':')[1]} / route = {f(v)} vs pkh2 {ref}: "
              f"{'replicates' if v is not None and abs(v / ref - 1) <= 0.03 else 'differs by > 3 %: report'}")
    for (row, spec), ref in RTB1.items():
        s = summ.get(row)
        if s and spec in s["mean"]:
            print(f"  INFO {row} {spec.split(':')[1]} {s['mean'][spec]:.1f} vs rtb1 (11-30) {ref}: {s['mean'][spec] / ref:.3f}")
    # FLIP / KEEP / M
    wrong_flip, wrong_keep, mfail, conf, harmless, pr = [], [], [], [], [], []
    for row, s in summ.items():
        role = s["role"]
        pk = {k: v for k, v in s["mean"].items() if "pkh" in k}
        pp = lambda k: s["pred"][k] / s["pred"][s["route"]] if s["pred"].get(k) and s["pred"].get(s["route"]) else None  # noqa: E731
        if role == "flip" and s["pick"]:
            pick = "route:" + s["pick"]
            v = x(row, pick)
            verdict = "n/a" if v is None else "GAIN CONFIRMED (<= 0.96)" if v <= 0.96 else "NOT HARMFUL (<= 1.00)" if v <= 1.0 \
                else "WRONG FLIP (> 1.00)"
            if v is not None:
                (conf if v <= 0.96 else harmless if v <= 1.0 else wrong_flip).append(row)
                pr.append((row, pp(pick), v))
            print(f"  FLIP {row}: pick {pick.split(':')[1]} / route {s['route'].split(':')[1]} = {f(v)} (pred {f(pp(pick))}): {verdict}")
            if len(pk) > 1 and pick in pk:
                b = min(pk, key=pk.get)
                mm = pk[pick] / pk[b]
                if mm > 1.05:
                    mfail.append(row)
                print(f"  M    {row}: router m {pick.split(':')[1]} = {mm:.3f} x best measured {b.split(':')[1]} (<= 1.05 "
                      f"{'PASS' if mm <= 1.05 else 'FAIL'})")
        elif role == "keep" and pk:
            b = min(pk, key=pk.get)
            v = x(row, b)
            verdict = "n/a" if v is None else "KEEP RIGHT (>= 0.96)" if v >= 0.96 else "KEEP MARGINAL (0.90-0.96)" if v > 0.90 \
                else "KEEP WRONG (<= 0.90: missed gain)"
            if v is not None and v <= 0.90:
                wrong_keep.append(row)
            if v is not None:
                pr.append((row, pp(b), v))
            print(f"  KEEP {row}: best PKH arm {b.split(':')[1]} / route {s['route'].split(':')[1]} = {f(v)} (pred {f(pp(b))}): {verdict}")
    # MODEL: PKH arms and hybrid routes meas / pred; predicted vs measured PKH : route ratio
    mp = sorted((s["mean"][k] / s["pred"][k], row, k) for row, s in summ.items() for k in s["mean"] if "pkh" in k and s["pred"].get(k))
    if mp:
        vals = [v for v, _, _ in mp]
        out = [f"{row} {k.split(':')[1].split('_')[0]} {v:.3f}" for v, row, k in mp if abs(v - 1) > 0.10]
        print(f"  MODEL PKH arms meas / pred: median {statistics.median(vals):.3f}, range {vals[0]:.3f} .. {vals[-1]:.3f} "
              f"({len(vals)} arms); outside +-10 %: {out or 'none'}")
    hr = sorted((s["mean"][s["route"]] / s["pred"][s["route"]], row, s["route"]) for row, s in summ.items()
                if s["role"] in ("flip", "keep") and s["route"] in s["mean"] and s["pred"].get(s["route"]))
    if hr:
        print("  MODEL hybrid route meas / pred (tail-rule price): " + ", ".join(f"{row} {r.split(':')[1].split('_')[0]} {v:.3f}"
                                                                                   for v, row, r in hr))
    big = [f"{row} pred {a:.3f} meas {b:.3f}" for row, a, b in pr if a is not None and abs(b - a) > 0.05]
    if pr:
        d = [b - a for _, a, b in pr if a is not None]
        print(f"  MODEL PKH : route ratio meas - pred over {len(d)} rows: median {statistics.median(d):+.3f}, range {min(d):+.3f} .. "
              f"{max(d):+.3f}; |.| > 0.05: {big or 'none'}")
    ok = g_ok and not wrong_flip and not wrong_keep and not missing
    print(f"  FLIPS: {len(conf)} gain confirmed, {len(harmless)} not harmful, {len(wrong_flip)} wrong ({wrong_flip or 'none'}); KEEPS wrong: "
          f"{wrong_keep or 'none'}; BOX outside: {box_out or 'none'}")
    print(f"  ADOPT-HYB: {'PROPOSE PKH_HYB_ON = True' if ok else 'NOT YET'} (G {'PASS' if g_ok else 'FAIL'}, wrong flips "
          f"{wrong_flip or 'none'}, wrong keeps {wrong_keep or 'none'}, m misses {mfail or 'none'} (refit only), not-harmful flips "
          f"{harmless or 'none'} (margin refit only), missing rows {missing or 'none'})")
    return 0 if g_ok else 1


# pkh3b same-harness means (results/pkh3b/pkh3_report.txt, Verda spot 12-05): the BOX anchors of pkh4a
PKH3B = {("ctrl1:16", "route:lzf5dx_rahWTME_x5rnq1_w4"): 53.2, ("mix8k:16", "route:pkh48_x5mnq1_w2"): 92.6,
         ("a2:16", "route:rahWTME_x5mnq1_w2"): 307.5, ("cp16b:16", "route:pkh32_x5mnq1_w2"): 300.6, ("cp8a:16", "route:x5mnq1_w2"): 165.3,
         ("cp8f:16", "route:pkh32_x5mnq1_w2"): 135.1, ("cp16:16", "route:pkh40_x5mnq1_w2"): 209.5, ("cp16h:16", "route:x5mnq1_w2"): 209.7,
         ("cp8b:8", "route:rahWTME_x5mnq1_w3"): 102.0}
PKH4A_ADOPT = ("a2:16", "cp16b:16", "cp8a:16", "cp8f:16")
PKH3B[("ctrl1:16", "route:lzf5dx_rahWTME_x5rnq1_w4")] = 53.2     # (pkh4a1 52.7, pkh4a2 53.0)


def rules_pkh4a(summ, P, g_ok, missing, rnd="pkh4a"):
    """results/pkh4/PREREG_PKH4A.md §6 (PKH on the RAH arm; denominator: the same session's measured route = the pkh4 router's pick
    with KDA_PKH_RA off)"""
    f = lambda x: "n/a" if x is None else f"{x:.3f}"     # noqa: E731
    isr = lambda k: k.startswith("route:pkh") and "_rahWTME_" in k     # noqa: E731

    def x(row, spec, den=None):
        s = summ.get(row)
        den = den or (s or {}).get("route")
        if not s or spec not in s["mean"] or den not in s["mean"]:
            return None
        return s["mean"][spec] / s["mean"][den]

    for r in missing:
        print(f"  MISSING row {r} (no timing: hang / deadline / error / voided) -> its rules are not evaluated")
    box_out = []
    for (row, spec), ref in PKH3B.items():
        s = summ.get(row)
        if s and spec in s["mean"]:
            v = s["mean"][spec] / ref
            box_out += [] if 0.95 <= v <= 1.05 else [f"{row} {spec.split(':')[1]}"]
            print(f"  BOX {row} {spec.split(':')[1]} {s['mean'][spec]:.1f} vs pkh3b {ref}: {v:.3f} "
                  f"({'within' if 0.95 <= v <= 1.05 else 'OUTSIDE'} 0.95-1.05)")
    adopt, wrong_flip, wrong_keep, mfail, pr = [], [], [], [], []
    for row, s in summ.items():
        role = s["role"]
        pk = {k: v for k, v in s["mean"].items() if isr(k)}
        pp = lambda k: s["pred"][k] / s["pred"][s["route"]] if s["pred"].get(k) and s["pred"].get(s["route"]) else None  # noqa: E731
        ra = x(row, "route:rahWTME_x5mnq1_w3")
        if pk:
            b = min(pk, key=pk.get)
            print(f"  ROW {row} ({role}): best PKH-RAH {b.split(':')[1]} / route {s['route'].split(':')[1]} = {f(x(row, b))}; "
                  f"unpacked rahWTME_w3 / route = {f(ra)}; PKH-RAH m sweep / route: "
                  + ", ".join(f"m{k.split('pkh')[1].split('_')[0]} {f(x(row, k))}" for k in sorted(pk, key=lambda k: int(k.split('pkh')[1].split('_')[0]))))
        if role in ("decide", "probe") and s["pick"]:
            pick = "route:" + s["pick"]
            v = x(row, pick)
            if v is not None:
                pr.append((row, pp(pick), v))
                if v > 1.0:
                    wrong_flip.append(row)
                if role == "decide" and v <= 0.97:
                    adopt.append(row)
            verdict = "n/a" if v is None else "GAIN (<= 0.97)" if v <= 0.97 else "NOT HARMFUL (<= 1.00)" if v <= 1.0 else "WRONG FLIP (> 1.00)"
            print(f"  {'DECIDE' if role == 'decide' else 'PROBE '} {row}: pick {pick.split(':')[1]} / route {s['route'].split(':')[1]} = "
                  f"{f(v)} (pred {f(pp(pick))}): {verdict}")
            if len(pk) > 1 and pick in pk:
                b = min(pk, key=pk.get)
                mm = pk[pick] / pk[b]
                if mm > 1.03:
                    mfail.append(row)
                print(f"  M      {row}: router m {pick.split(':')[1]} = {mm:.3f} x best measured {b.split(':')[1]} (<= 1.03 "
                      f"{'PASS' if mm <= 1.03 else 'FAIL'})")
        elif role == "keep" and pk:
            b = min(pk, key=pk.get)
            v = x(row, b)
            if v is not None:
                pr.append((row, pp(b), v))
                if v < 0.97:
                    wrong_keep.append(row)
            print(f"  KEEP   {row}: best PKH-RAH {b.split(':')[1]} / route = {f(v)} (pred {f(pp(b))}): "
                  f"{'n/a' if v is None else 'KEEP RIGHT (>= 0.97)' if v >= 0.97 else 'KEEP WRONG (< 0.97: missed gain)'}")
    mp = sorted((s["mean"][k] / s["pred"][k], row, k) for row, s in summ.items() for k in s["mean"] if isr(k) and s["pred"].get(k))
    if mp:
        vals = [v for v, _, _ in mp]
        out = [f"{row} {k.split(':')[1].split('_')[0]} {v:.3f}" for v, row, k in mp if abs(v - 1) > 0.10]
        print(f"  MODEL PKH-RAH arms meas / pred: median {statistics.median(vals):.3f}, range {vals[0]:.3f} .. {vals[-1]:.3f} "
              f"({len(vals)} arms); outside +-10 %: {out or 'none'}")
    if pr:
        d = [b - a for _, a, b in pr if a is not None]
        print(f"  MODEL PKH-RAH : route ratio meas - pred over {len(d)} rows: median {statistics.median(d):+.3f}, range {min(d):+.3f} .. "
              f"{max(d):+.3f}")
    ok = g_ok and len(adopt) >= 2
    if rnd == "pkh4b":
        # PREREG_PKH4A §12: ADOPT per H -- >= 2 decide rows of that H <= 0.97 x route with G clean -> PKH_RA_H += H
        print(f"  wrong flips {wrong_flip or 'none'}; m misses {mfail or 'none'} (refit only); BOX outside {box_out or 'none'}")
        for H in sorted({P[r]["H"] for r in P if P[r].get("role") == "decide"}, reverse=True):
            rows_h = [r for r in P if P[r].get("role") == "decide" and P[r]["H"] == H]
            ad = [r for r in adopt if P[r]["H"] == H]
            miss = [r for r in rows_h if r in missing]
            okh = g_ok and len(ad) >= 2
            print(f"  ADOPT-RA H{H}: {'PROPOSE PKH_RA_H += (' + str(H) + ',)' if okh else 'NOT YET'} (G {'PASS' if g_ok else 'FAIL'}, "
                  f"{len(ad)} of >= 2 H{H} rows <= 0.97: {ad or 'none'} of {rows_h}; missing {miss or 'none'})")
        return 0 if g_ok else 1
    if not any(r in P for r in PKH4A_ADOPT):          # pkh4a2: no ADOPT row on this box (pkh4a1 decides)
        print(f"  wrong flips {wrong_flip or 'none'}; wrong keeps {wrong_keep or 'none'}; m misses {mfail or 'none'}; BOX outside {box_out or 'none'}")
        print(f"  ADOPT-RA: n/a on this box (no ADOPT row; pkh4a1 decides). G {'PASS' if g_ok else 'FAIL -> PKH-RAH NO-GO'}, missing rows "
              f"{missing or 'none'}")
        return 0 if g_ok else 1
    print(f"  ADOPT rows (<= 0.97 x route): {adopt or 'none'} of {[r for r in PKH4A_ADOPT if r in summ]}; wrong flips {wrong_flip or 'none'}; "
          f"wrong keeps {wrong_keep or 'none'}; m misses {mfail or 'none'} (refit only); BOX outside {box_out or 'none'}")
    print(f"  ADOPT-RA: {'PROPOSE PKH_RA_ON = True' if ok else 'NOT YET'} (G {'PASS' if g_ok else 'FAIL'}, {len(adopt)} of >= 2 decide rows "
          f"<= 0.97{', wrong flips ' + str(wrong_flip) + ': margin / m refit before default-on' if wrong_flip and ok else ''}, missing rows "
          f"{missing or 'none'})")
    return 0 if g_ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
