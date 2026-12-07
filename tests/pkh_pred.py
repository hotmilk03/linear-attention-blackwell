"""Frozen predictions of a PKH B200 round (no GPU, no torch): every row x arm of tests/pkh_rows.py priced with kda_b200/batch.py as it
stands (predict_pkh / predict_k8 / the tail rule's predict), the row's role, today's route (lever off) and the router's PKH pick (lever on).
  python tests/pkh_pred.py pkh2 OUT.json [--md OUT.md] [--pkh1 results/pkh1/pkh1.jsonl] [--prev results/pkh2/pkh2.jsonl]
pkh1 / pkh2: lever = PKH (route = pkh=False, pick = pkh=True).  pkh3: lever = the hybrid-domain extension (route = the pkh2 router:
pkh=True, pkh_hyb=False; pick = pkh_hyb=True); the decision denominator ('base') is the route, k8dhs on rows that carry it.
Roles: replicate / ctrl (fixed by the round), flip (route k8dhs, the router picks a PKH arm), keep (route k8dhs, the router keeps it),
probe (route = a WS hybrid: the PKH branch does not apply; the PKH arm is information only); pkh3: flip / keep against the hybrid route.
Arm prices: k8dhs = predict_k8; k8 = K8_OVER_DHS x predict_k8 (pkh1: k8 / k8dhs 1.009 .. 1.026 on 5 rows, mean 1.014); pkh<m> =
predict_pkh; a WS hybrid route = the tail rule's predict (FIT); the B = 1 route = routes.json (0.8045 x 66.117).
pkh4a: lever = PKH-RAH (route = the pkh4 router with KDA_PKH_RA off: pkh=True; pick = pkh_ra=True); roles from bench/pkh4a.json
(decide / probe / keep / ctrl); pkh<m>_rahWTME_* = batch.predict_pkh_ra; the decision denominator ('base') is the route."""
import collections
import importlib.util
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from pkh_rows import rows  # noqa: E402


def _load(rel, name):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


B = _load("kda_b200/batch.py", "batch_pkhpred")
HP = _load("kda_b200/persistent/hyplan32.py", "hyplan32_pkhpred")
K8_OVER_DHS = 1.014
B1_ROUTE_US = 53.2
FIXED_ROLES = {"pkh2": {"mix8k:16": "replicate", "mix8k:24": "replicate", "ctrlB:16": "ctrl", "ctrl1:16": "ctrl"},
               "pkh3": {"mix8k:16": "ctrl", "ctrlB:16": "ctrl", "ctrl1:16": "ctrl"}}
LEVER = {"pkh3": (dict(pkh=True, pkh_hyb=False, pkh_ra=False), dict(pkh=True, pkh_hyb=True, pkh_ra=False)),       # (route, pick) router calls
         "pkh4a": (dict(pkh=True, pkh_ra=False), dict(pkh=True, pkh_ra=True))}
FIXED_ROLES["pkh4a"] = {r["row"]: r["role"] for r in json.loads((ROOT / "bench" / "pkh4a.json").read_text())["rows"]}
for _b in ("pkh4a1", "pkh4a2"):            # 12-06 vast split of pkh4a: same rows / roles / router calls
    LEVER[_b], FIXED_ROLES[_b] = LEVER["pkh4a"], FIXED_ROLES["pkh4a"]
LEVER["pkh4b"] = LEVER["pkh4a"]             # pkh4b (H24 / H8): route = PKH-RAH off, pick = pkh_ra=True
FIXED_ROLES["pkh4b"] = {r["row"]: r["role"] for r in json.loads((ROOT / "bench" / "pkh4b.json").read_text())["rows"]}


def pkh1_means(path):
    """{(row, spec): mean of the full / replicate medians} of a pkh1 jsonl"""
    v = collections.defaultdict(list)
    for x in open(path):
        if x.startswith("{"):
            r = json.loads(x)
            if r.get("kind") == "time":
                v[(r["row"], r["spec"])].append(r["us"])
    return {k: round(statistics.mean(x), 1) for k, x in v.items()}


def price(lens, H, spec):
    a = spec.split(":", 1)[1]
    if a == "k8dhs":
        return B.predict_k8(lens, H), "predict_k8 (refit)"
    if a == "k8":
        return K8_OVER_DHS * B.predict_k8(lens, H), f"{K8_OVER_DHS} x predict_k8"
    if a.startswith("pkh") and "_rahWTME_" in a:
        return B.predict_pkh_ra(lens, H, int(a[3:].split("_")[0]), int(a.split("_w")[-1])), "predict_pkh_ra (pkh4)"
    if a.startswith("pkh"):
        return B.predict_pkh(lens, H, int(a[3:].split("_")[0])), "predict_pkh (refit)"
    if len(lens) == 1:
        return B1_ROUTE_US, "routes.json (0.8045 x 66.117)"
    p = B.parse(a)
    return B.price(lens, H, p, B.FIT), "tail-rule price (FIT)" + (" (RA)" if p[0] != "off" else "")


def main(rnd, out, md=None, pkh1=None, prev=None):
    M = pkh1_means(pkh1) if pkh1 else {}
    MP = pkh1_means(prev) if prev else {}
    k0, k1 = LEVER.get(rnd, (dict(pkh=False, pkh_ra=False), dict(pkh=True, pkh_ra=False)))     # pkh1 / pkh2 (pkh4: without PKH-RAH)
    res = {}
    for rid, (_, lens, H, h0, arms) in rows(rnd).items():
        hb = h0 != "absent"
        r0 = B.route(lens, H, hb, **k0) if len(lens) > 1 else None
        r1 = B.route(lens, H, hb, **k1) if len(lens) > 1 else None
        route = arms[0] if len(lens) == 1 else "route:" + r0["arm"]
        pick = "route:" + r1["arm"] if r1 and r1["arm"] != r0["arm"] else None
        if rnd in LEVER:
            role = FIXED_ROLES.get(rnd, {}).get(rid) or ("flip" if pick else "keep")
        else:
            role = FIXED_ROLES.get(rnd, {}).get(rid) or ("probe" if r0 and r0["arm"] != "k8dhs" else "flip" if pick else "keep")
        assert route in arms, (rid, route)
        assert pick is None or pick in arms, (rid, pick)
        pred, src, plan = {}, {}, {}
        for s in arms:
            t, why = price(lens, H, s)
            pred[s], src[s] = round(t, 1), why
            if "pkh" in s:
                m = min(int(s.split("pkh")[1].split("_")[0]), len(lens) * H)
                S = B.N_SM - m
                ra_ = "_rahWTME_" in s
                rho = (m / S * B.FIT["c_on" if ra_ else "c_off"]) / ((B.FIT["b_on"] * B.FIT["we"] if ra_ else B.FIT["b_off"]) * B.cm(m) / B.cm(32))
                plan[s] = dict(span=HP.pkh_span([x // 32 for x in lens for _ in range(H)], m)[0], S=S, rho=round(rho, 2))
        base = "route:k8dhs" if "route:k8dhs" in arms else route
        pk = (r1 or {}).get("pkh_ra" if rnd.startswith("pkh4a") else "pkh") or {}
        res[rid] = dict(role=role, lens=lens, H=H, h0=h0, chains=len(lens) * H, route=route, base=base, pick=pick,
                        router_pkh_pick=(pick or "").replace("route:", "") or None, pred_us=pred, src=src, plan=plan,
                        x_base={s: round(v / pred[base], 3) for s, v in pred.items()},
                        router=dict(k8_pred=pk.get("k8_pred"), base_arm=pk.get("base_arm"), base_pred=pk.get("base_pred"),
                                    preds=pk.get("preds"), m=pk.get("m"),
                                    margin=B.PKH_RA_MARGIN if rnd.startswith("pkh4a") else B.PKH_HYB_MARGIN if pk.get("hyb") else B.PKH_MARGIN),
                        meas_pkh1={s: M[(rid, s)] for s in arms if (rid, s) in M},
                        meas_prev={s: MP[(rid, s)] for s in arms if (rid, s) in MP})
    doc = dict(note=f"{rnd} frozen predictions (tests/pkh_pred.py on batch.py PKH_PIECE {B.PKH_PIECE}, PKH_Q {B.PKH_Q}, K8FIT "
               f"{B.K8FIT}, PKH_MARGIN {B.PKH_MARGIN}, PKH_HYB_MARGIN {B.PKH_HYB_MARGIN}, router calls route {k0} / pick {k1}); "
               f"'base' = the decision denominator (same-session measured value replaces it)",
               round=rnd, rows=res)
    pathlib.Path(out).write_text(json.dumps(doc, indent=1))
    if md:
        mcol = "pkh2 meas" if prev else "pkh1 meas"
        L = [f"| row | role | lens (padded) | H | chains | h0 | arm | predicted us | x base | plan (span, S, rho) | {mcol} |",
             "|---|---|---|---:|---:|---|---|---:|---:|---|---:|"]
        for rid, r in res.items():
            for i, s in enumerate(r["pred_us"]):
                a = s.split(":", 1)[1]
                tag = " **(pick)**" if s == r["pick"] else " (route)" if s == r["route"] else " (probe)" if r["role"] == "probe" and "pkh" in s \
                    else ""
                p = r["plan"].get(s)
                pl = "" if not p else f"{p['span']}, {p['S']}, {p['rho']}"
                L.append(f"| {rid if i == 0 else ''} | {r['role'] if i == 0 else ''} | {r['lens'] if i == 0 else ''} | "
                         f"{r['H'] if i == 0 else ''} | {r['chains'] if i == 0 else ''} | {r['h0'] if i == 0 else ''} | {a}{tag} | "
                         f"{r['pred_us'][s]} | {r['x_base'][s]} | {pl} | "
                         f"{(r['meas_prev'] if prev else r['meas_pkh1']).get(s, '')} |")
        pathlib.Path(md).write_text("\n".join(L) + "\n")
    for rid, r in res.items():
        print(f"{rid:11s} {r['role']:9s} route {r['route']:34s} pick {str(r['pick']):30s} "
              + " ".join(f"{s.split(':')[1].split('_')[0]} {r['x_base'][s]}" for s in r["pred_us"]))
    return 0


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    o = {x.split("=")[0]: x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--") and "=" in x}
    for k in ("--md", "--pkh1", "--prev"):
        if k in sys.argv:
            o[k] = sys.argv[sys.argv.index(k) + 1]
            a.remove(o[k])
    sys.exit(main(a[0], a[1], o.get("--md"), o.get("--pkh1"), o.get("--prev")))
