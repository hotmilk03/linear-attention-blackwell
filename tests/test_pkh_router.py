"""PKH router gate (no GPU): with the PKH lever off, kda_b200.batch.route (the full returned dict) and arms.route_batch are identical to
the base commit's on every recorded row -- the rtb2 census (srv/rtb2/rtb2_rows.py: F35 / F42 / F47 / D33 / bnd1 / rtb1 / routes_1128,
B = 1 and B > 1) plus every row of tests/ref/batch.json.gz -- under KDA_BRULE unset / t0 / tail; then, with the lever on (pkh=True),
lists the picks.  pkh3 (hybrid-domain extension, KDA_PKH_HYB / pkh_hyb=): with it off, route() equals the pkh2 router (PKH2_BASE, PKH
default-on) dict for dict on every row; KDA_PKH=0 turns it off too (== BASE); off the default knobs it does nothing; with it on, lists
the flips by base family and checks the pkh2 probe rows' picks.
pkh4 (PKH-RAH, KDA_PKH_RA / pkh_ra=; default-on since pkh4a1 / pkh4a2): with it off (env KDA_PKH_RA=0 / pkh_ra=False), route() equals
the fc2c9e7 router (PKH4_BASE) dict for dict on every row x knob set; with the env unset route() == route(pkh_ra=H in PKH_RA_H)
(default-on for the box-measured H = 8 / 16 / 24 (pkh4a1 / pkh4a2 / pkh4b); env KDA_PKH_RA_H sets it, KDA_PKH_RA=1 forces every H);
KDA_PKH=0 turns it off too (== BASE); off the default knobs it does nothing; on, every flip is a
route:pkh<m>_rahWTME_x5mnq1_w3 arms.json key whose m passes the planner's first-piece guard (== hyplan32.build_packed's first_min) at
H % 8 == 0, the flips are compared with the PKH2 census list (ksc/plan/mixed/pkh2/gain.json), and the PKH2 rows' picks are checked.
  python tests/test_pkh_router.py [BASE_COMMIT] [--pkh2-base REV] [--pkh4-base REV] [--picks OUT.txt] [--hyb-picks OUT.txt]
                                  [--ra-picks OUT.txt]"""
import gzip
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PICKS = sys.argv[sys.argv.index("--picks") + 1] if "--picks" in sys.argv else None
PKH2_BASE = sys.argv[sys.argv.index("--pkh2-base") + 1] if "--pkh2-base" in sys.argv else "9aa9ff6"   # pkh2 router, PKH default-on
HYB_PICKS = sys.argv[sys.argv.index("--hyb-picks") + 1] if "--hyb-picks" in sys.argv else None
PKH4_BASE = sys.argv[sys.argv.index("--pkh4-base") + 1] if "--pkh4-base" in sys.argv else "fc2c9e7"   # the router before PKH-RAH
RA_PICKS = sys.argv[sys.argv.index("--ra-picks") + 1] if "--ra-picks" in sys.argv else None
BASE = next((a for a in sys.argv[1:] if not a.startswith("--") and "/" not in a and a not in (PKH2_BASE, PKH4_BASE)), "43bdf44")
_RR = os.environ.get("KDA_RESEARCH_ROOT", "")   # the research tree (optional cross-checks; unset -> skipped)
RTB2 = pathlib.Path(_RR, "exp/_tmp/kf/ksc/srv/rtb2") if _RR else pathlib.Path("/nonexistent")
for k in ("KDA_BRULE", "KDA_BRULE_MR", "KDA_PKH", "KDA_PKH_HYB", "KDA_PKH_RA", "KDA_PKH_RA_H"):
    os.environ.pop(k, None)
os.environ["KDA_PKH"] = "0"   # base-equality checks: PKH is default-on since pkh2, so force it off here (pkh=True still wins)
os.environ["KDA_PKH_RA"] = "0"   # ... and PKH-RAH (default-on since pkh4a1 / pkh4a2): the pkh1-pkh3 sections measure the router without it


def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def base_module(rel, name, td, rev=None):
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev or BASE}:{rel}"], check=True, capture_output=True, text=True).stdout
    p = pathlib.Path(td) / f"{name}.py"
    p.write_text(src)
    return load(p, name)


def u3_moved(AR, s, base_arms):
    """U3 module switch: arm s moved to persistent -- its '@cph' alias is the base entry and s is that entry's persistent remap
    (tests/xmod.remap: module persistent, p42 0, "sg": false, hy ramp 0 / srv_cap 0 / si False)"""
    if (s + "@cph") not in AR.ARMS or AR.ARMS[s + "@cph"] != base_arms[s]:
        return False
    sys.path.insert(0, str(ROOT / "tests"))
    import xmod
    return AR.ARMS[s] == xmod.remap(base_arms[s])


def back_flipped(AR, s, base_arms):
    """int (12-06, corr2 defaults): arm s differs from the base entry only in its back end -- cp2SJ back cp2x2 / cp2x (corr.CP2X) or an sf
    arm's back dict + cpx s1x1 / s2x1 (kda_b200/sf_cpx.py) -- the same persistent pass, the correction on cpx (bitwise == shipped)"""
    a, b = AR.ARMS.get(s), base_arms.get(s)
    if a is None or b is None or a == b:
        return False
    a2, b2 = dict(a), dict(b)
    na, nb = a2.pop("back", None), b2.pop("back", None)
    if a2 != b2:
        return False
    if isinstance(na, str):
        return nb is None and na in ("cp2x", "cp2x2")
    return isinstance(na, dict) and isinstance(nb, dict) and {k: v for k, v in na.items() if k != "cpx"} == nb and na.get("cpx") in ("s1x1", "s2x1")


def int_flipped(AR, lens, H, s, base_arms, base_routes):
    """int (12-06): a B = 1 routes.json cell whose route changed on purpose -- the cell records the old arm as spec_cph, the base commit
    routed the cell to that arm, the old arm's entry is unchanged and s is the cell's new spec (H4 2K / 4K: CP-H -> PH + cpx)"""
    if len(lens) != 1:
        return False
    c = next((c for c in AR.ROUTES if c["H"] == H and c["T"] == int(lens[0])), None)
    b = next((c for c in base_routes if c["H"] == H and c["T"] == int(lens[0])), None)
    return bool(c and b and c.get("spec_cph") and s == c["spec"] and b["spec"] == c["spec_cph"] and s in AR.ARMS
                and AR.ARMS[c["spec_cph"]] == base_arms.get(c["spec_cph"]))


def rows():
    out = []
    if (RTB2 / "rtb2_rows.py").exists():
        sys.path.insert(0, str(RTB2))
        import rtb2_rows
        out += [(list(r["key"][0]), r["key"][1], r["key"][2], "rtb2:" + ",".join(r["srcs"])[:40]) for r in rtb2_rows.rows()]
    for r in json.load(gzip.open(ROOT / "tests" / "ref" / "batch.json.gz", "rt"))["rows"]:
        out.append((list(r["lens"]), r["H"], r["h0"] != "absent", "batchref:" + r["src"]))
    pad = lambda L: [-(-x // 64) * 64 for x in L]                                    # noqa: E731
    mix = pad([3000, 2048, 1200, 900, 600, 300, 100, 44])
    out += [(mix, H, True, "pkh1") for H in (12, 16, 20, 24, 32)] + [([1024] * 16, H, True, "pkh1") for H in (8, 16)]
    return out


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        B0 = base_module("kda_b200/batch.py", "batch_base", td)
        B1 = load(ROOT / "kda_b200" / "batch.py", "batch_new")
        R = rows()
        n = 0
        for env in (None, "t0", "tail"):
            if env:
                os.environ["KDA_BRULE"] = env
            else:
                os.environ.pop("KDA_BRULE", None)
            for lens, H, h0, src in R:
                for kw in ({}, {"table": False}, {"brule": "t0"}):
                    a, b = B0.route(lens, H, h0, **kw), B1.route(lens, H, h0, **kw)
                    n += 1
                    if a != b:
                        bad += 1
                        if bad <= 10:
                            print("DIFF", src, lens[:6], H, h0, env, kw, a, b)
        os.environ.pop("KDA_BRULE", None)
        print(f"ROUTER batch.route: {n - bad}/{n} dicts identical to {BASE} (lever off; {len(R)} rows x KDA_BRULE unset / t0 / tail x 3 calls)")
        # arms.route_batch (the package's entry point) on the B > 1 rows and the B = 1 rows
        sys.path.insert(0, str(ROOT))
        from kda_b200 import arms as AR
        bad2 = 0
        base_arms = json.loads(subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:kda_b200/arms.json"], check=True,
                                              capture_output=True, text=True).stdout)
        base_routes = json.loads(subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:kda_b200/routes.json"], check=True,
                                                capture_output=True, text=True).stdout)["cells"]
        nflip = 0
        for lens, H, h0, src in R:
            s = AR.route_batch(lens, H, h0)
            if AR.old_spec(lens, H, h0) is None and int_flipped(AR, lens, H, s, base_arms, base_routes):
                nflip += 1
                continue
            old = AR.old_spec(lens, H, h0)
            if old is None and not any(int(x) % 64 for x in lens) and len(lens) > 1:
                want = "route:" + B0.route(lens, H, h0)["arm"]
                want = want if want in base_arms else None
            else:
                want = s if s is None or s in base_arms else "NOT-IN-BASE"
            if s != want or (s is not None and AR.ARMS[s] != base_arms[s] and not u3_moved(AR, s, base_arms)
                             and not back_flipped(AR, s, base_arms)):
                bad2 += 1
                if bad2 <= 10:
                    print("DIFF route_batch", src, lens[:6], H, h0, s, want)
        print(f"ROUTER arms.route_batch: {len(R) - bad2}/{len(R)} specs identical to {BASE} and their arms.json entries unchanged "
              f"(or moved by U3: '<key>@cph' == the base entry, '<key>' == its persistent remap; {nflip} B = 1 rows on a routes.json cell "
              f"re-routed on purpose: the cell's spec_cph == the base route, unchanged; arms whose only change is a corr2 back end "
              f"(cp2SJ cp2x2 / sf cpx) accepted: {sorted(s_ for s_ in AR.ARMS if back_flipped(AR, s_, base_arms))})")
        bad += bad2
        # with the lever on: the picks
        lines, flips = [], 0
        seen = set()
        for lens, H, h0, src in R:
            key = (tuple(lens), H, h0)
            if key in seen or len(lens) < 2:
                continue
            seen.add(key)
            r0, r1 = B1.route(lens, H, h0), B1.route(lens, H, h0, pkh=True)
            if r0["arm"] != r1["arm"] or src.startswith(("rtb2", "pkh1")):
                p = r1.get("pkh") or {}
                flips += r0["arm"] != r1["arm"]
                lines.append(f"{src[:34]:34s} B{len(lens):<3d} H{H:<3d} T{sum(lens):<7d} {r0['arm']:>22s} -> {r1['arm']:<22s} "
                             f"k8 {p.get('k8_pred', '')} preds {p.get('preds', '')}")
        lines.append(f"PKH on: {flips} of {len(seen)} distinct B > 1 rows flip (k8dhs -> pkh<m>); every other row unchanged")
        print("\n".join(lines[-12:]))
        if PICKS:
            pathlib.Path(PICKS).write_text("\n".join(lines) + "\n")
    # default-on (pkh2): with KDA_PKH unset, route() must equal route(pkh=True) on every B > 1 row
    os.environ.pop("KDA_PKH", None)
    dflt = sum(1 for lens, H, h0, _ in R if len(lens) > 1 and B1.route(lens, H, h0)["arm"] != B1.route(lens, H, h0, pkh=True)["arm"])
    print(f"PKH default-on: {dflt} B > 1 rows where route() != route(pkh=True) (must be 0)")
    bad += dflt
    bad += hyb_checks(B1, R)
    bad += ra_checks(B1, R)
    os.environ["KDA_PKH"] = "0"
    print(f"PKH ROUTER {'PASS' if not bad else 'FAIL'}")
    return 1 if bad else 0


KNOBS = ({}, {"table": False}, {"brule": "t0"}, {"ws": 0}, {"c_base": "k8"}, {"rah": False})


def hyb_checks(B1, R):
    """pkh3: the hybrid-domain extension's switch (KDA_PKH_HYB / pkh_hyb= / PKH_HYB_ON) on every row"""
    bad = 0
    for k in ("KDA_PKH", "KDA_PKH_HYB", "KDA_BRULE"):
        os.environ.pop(k, None)
    os.environ["KDA_PKH_RA"] = "0"           # pkh4: the extension alone (PKH-RAH is checked in ra_checks)
    with tempfile.TemporaryDirectory() as td:
        B2 = base_module("kda_b200/batch.py", "batch_pkh2", td, PKH2_BASE)
    # (1) extension off (env KDA_PKH_HYB=0 / pkh_hyb=False) == the pkh2 router (PKH default-on), every dict, every knob set
    n = d = 0
    os.environ["KDA_PKH_HYB"] = "0"
    for lens, H, h0, src in R:
        for kw in KNOBS:
            a, b, c = B2.route(lens, H, h0, **kw), B1.route(lens, H, h0, **kw), B1.route(lens, H, h0, pkh_hyb=False, **kw)
            n += 1
            if not (a == b == c):
                d += 1
                if d <= 10:
                    print("DIFF hyb-off", src, lens[:6], H, h0, kw, a["arm"], b["arm"], c["arm"])
    print(f"PKH-HYB off (KDA_PKH_HYB=0 / pkh_hyb=False): {n - d}/{n} route dicts identical to the pkh2 router {PKH2_BASE} "
          f"({len(R)} rows x {len(KNOBS)} knob sets)")
    bad += d
    # (2) KDA_PKH=0 turns the extension off too: == the pre-PKH router (BASE) with KDA_PKH_HYB=1 / pkh_hyb=True
    os.environ["KDA_PKH"], os.environ["KDA_PKH_HYB"] = "0", "1"
    with tempfile.TemporaryDirectory() as td:
        B0 = base_module("kda_b200/batch.py", "batch_base_h", td)
    d0 = sum(1 for lens, H, h0, _ in R if B0.route(lens, H, h0) != B1.route(lens, H, h0)
             or B0.route(lens, H, h0) != B1.route(lens, H, h0, pkh_hyb=True))
    print(f"PKH-HYB with KDA_PKH=0: {len(R) - d0}/{len(R)} route dicts identical to {BASE} (PKH fully off, must be all)")
    bad += d0
    os.environ.pop("KDA_PKH", None)
    os.environ.pop("KDA_PKH_HYB", None)
    # (3) off the default knobs the extension does nothing
    d1 = sum(1 for lens, H, h0, _ in R if len(lens) > 1 for kw in KNOBS[2:]
             if B1.route(lens, H, h0, pkh_hyb=True, **kw) != B1.route(lens, H, h0, pkh_hyb=False, **kw))
    print(f"PKH-HYB off the default knobs (brule t0 / ws 0 / c_base k8 / rah off): {d1} rows differ (must be 0)")
    bad += d1
    # (4) the default (env unset) follows PKH_HYB_ON; env KDA_PKH_HYB=1 / 0 switches it
    d2 = 0
    for env, want in ((None, B1.PKH_HYB_ON), ("1", True), ("0", False)):
        if env:
            os.environ["KDA_PKH_HYB"] = env
        d2 += sum(1 for lens, H, h0, _ in R if len(lens) > 1 and B1.route(lens, H, h0) != B1.route(lens, H, h0, pkh_hyb=want))
        os.environ.pop("KDA_PKH_HYB", None)
    print(f"PKH-HYB switch: default (PKH_HYB_ON = {B1.PKH_HYB_ON}) / env 1 / env 0 -> {d2} rows off (must be 0)")
    bad += d2
    # (5) on: flips by base family (today's pick = the pkh2 router's), and the pkh2 probe rows
    fam = lambda a: "k8dhs" if a in ("k8", "k8dhs") else "pkh" if a.startswith("pkh") else "rahWTME" if a.startswith("rahWTME") \
        else "rah" if a.startswith("rah_") else a[:4].rstrip("q")                                         # noqa: E731
    seen, flips, nf, lines = set(), {}, {}, []
    for lens, H, h0, src in R:
        if len(lens) < 2 or (tuple(lens), H, h0) in seen:
            continue
        seen.add((tuple(lens), H, h0))
        r0, r1 = B1.route(lens, H, h0, pkh_hyb=False), B1.route(lens, H, h0, pkh_hyb=True)
        f = fam(r0["arm"])
        nf[f] = nf.get(f, 0) + 1
        if r0["arm"] != r1["arm"]:
            flips[f] = flips.get(f, 0) + 1
            p = r1["pkh"]
            if not (p.get("hyb") and r1["arm"].startswith("pkh") and B1.parse(r0["arm"]) is not None):
                bad += 1
                print("BAD hyb flip", src, lens[:6], H, r0["arm"], r1["arm"])
            lines.append(f"{src[:34]:34s} B{len(lens):<3d} H{H:<3d} T{sum(lens):<7d} {r0['arm']:>22s} -> {r1['arm']:<22s} "
                         f"{p['preds'][p['m']] / p['base_pred']:.3f} x {p['base_pred']}")
    tot = sum(flips.values())
    lines.append(f"PKH-HYB on: {tot} of {len(seen)} distinct B > 1 rows flip; by base family " +
                 ", ".join(f"{f} {flips.get(f, 0)}/{n_}" for f, n_ in sorted(nf.items(), key=lambda x: -x[1])))
    print(lines[-1])
    if HYB_PICKS:
        pathlib.Path(HYB_PICKS).write_text("\n".join(lines) + "\n")
    probes = {"cp8a:16": ([6144, 1024, 512, 256, 256], "x5mnq1_w2"), "cp8b:16": ([4096, 2048, 1024, 512, 256, 256], "pkh40_x5mnq1_w2"),
              "cp16:16": ([8192, 4096, 2048, 1024, 512, 512], "pkh40_x5mnq1_w2")}
    for rid, (lens, want) in probes.items():
        got = B1.route(lens, 16, True, pkh_hyb=True)["arm"]
        ok = got == want
        bad += not ok
        print(f"PKH-HYB pkh2 probe {rid}: {got} ({'ok' if ok else 'want ' + want}; measured pkh2: cp8a keep 0.966, cp8b 0.845, cp16 0.825)")
    return bad


def ra_checks(B1, R):
    """pkh4: PKH-RAH's switch (KDA_PKH_RA / pkh_ra= / PKH_RA_ON) on every row, its flips and the PKH2 rows' picks"""
    bad = 0
    for k in ("KDA_PKH", "KDA_PKH_HYB", "KDA_PKH_RA", "KDA_PKH_RA_H", "KDA_BRULE"):
        os.environ.pop(k, None)
    with tempfile.TemporaryDirectory() as td:
        B4 = base_module("kda_b200/batch.py", "batch_pkh4base", td, PKH4_BASE)
        B0 = base_module("kda_b200/batch.py", "batch_base_r", td)
    # (1) off (KDA_PKH_RA=0 / pkh_ra=False; default-on since pkh4a1 / pkh4a2) == the fc2c9e7 router, every dict, every knob set,
    # KDA_PKH_HYB unset / 0
    n = d = 0
    for hyb in (None, "0"):
        for env in ("0",):
            for k, v in (("KDA_PKH_HYB", hyb), ("KDA_PKH_RA", env)):
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            for lens, H, h0, src in R:
                for kw in KNOBS:
                    a, b = B4.route(lens, H, h0, **kw), B1.route(lens, H, h0, **kw)
                    c = B1.route(lens, H, h0, pkh_ra=False, **kw)
                    if env == "0":                  # pkh_ra=False must give the same with the env unset too
                        os.environ.pop("KDA_PKH_RA", None)
                        c2 = B1.route(lens, H, h0, pkh_ra=False, **kw)
                        os.environ["KDA_PKH_RA"] = env
                        c = c if c == c2 else None
                    n += 1
                    if not (a == b == c):
                        d += 1
                        if d <= 10:
                            print("DIFF ra-off", src, lens[:6], H, h0, hyb, env, kw, a["arm"], b["arm"], c["arm"])
    for k in ("KDA_PKH_HYB", "KDA_PKH_RA"):
        os.environ.pop(k, None)
    print(f"PKH-RAH off (KDA_PKH_RA=0 / pkh_ra=False with the env unset or 0; KDA_PKH_HYB unset / 0): {n - d}/{n} route dicts identical to "
          f"the router {PKH4_BASE} ({len(R)} rows x {len(KNOBS)} knob sets x 2 envs)")
    bad += d
    # (2) KDA_PKH=0 turns it off too: == the pre-PKH router (BASE) with KDA_PKH_RA=1 / pkh_ra=True
    os.environ["KDA_PKH"], os.environ["KDA_PKH_RA"] = "0", "1"
    d0 = sum(1 for lens, H, h0, _ in R if B0.route(lens, H, h0) != B1.route(lens, H, h0)
             or B0.route(lens, H, h0) != B1.route(lens, H, h0, pkh_ra=True))
    print(f"PKH-RAH with KDA_PKH=0: {len(R) - d0}/{len(R)} route dicts identical to {BASE} (PKH fully off, must be all)")
    bad += d0
    for k in ("KDA_PKH", "KDA_PKH_RA"):
        os.environ.pop(k, None)
    # (3) off the default knobs it does nothing
    d1 = sum(1 for lens, H, h0, _ in R if len(lens) > 1 for kw in KNOBS[2:]
             if B1.route(lens, H, h0, pkh_ra=True, **kw) != B1.route(lens, H, h0, pkh_ra=False, **kw))
    print(f"PKH-RAH off the default knobs (brule t0 / ws 0 / c_base k8 / rah off): {d1} rows differ (must be 0)")
    bad += d1
    # (4) the default follows PKH_RA_ON for H in PKH_RA_H; env KDA_PKH_RA=1 (every H) / 0 (off) switches it; KDA_PKH_RA_H widens the H set
    d2 = 0
    hs = set(B1.PKH_RA_H)
    for key, env, want in ((None, None, lambda H: B1.PKH_RA_ON and H in hs), ("KDA_PKH_RA", "1", lambda H: True),
                           ("KDA_PKH_RA", "0", lambda H: False), ("KDA_PKH_RA_H", "16,24,8", lambda H: H in (16, 24, 8)),
                           ("KDA_PKH_RA_H", "", lambda H: False)):
        if key:
            os.environ[key] = env
        d2 += sum(1 for lens, H, h0, _ in R if len(lens) > 1 and B1.route(lens, H, h0) != B1.route(lens, H, h0, pkh_ra=want(H)))
        for k in ("KDA_PKH_RA", "KDA_PKH_RA_H"):
            os.environ.pop(k, None)
    print(f"PKH-RAH switch: default (PKH_RA_ON = {B1.PKH_RA_ON}, PKH_RA_H = {B1.PKH_RA_H}) / KDA_PKH_RA 1 / 0 / KDA_PKH_RA_H 16,24,8 / '' -> "
          f"{d2} rows off (must be 0)")
    bad += d2
    # (4b) default-on (pkh4a1 / pkh4a2) for the box-measured H only: with the env unset, route() == route(pkh_ra=True) on every B > 1 row
    # at H in PKH_RA_H (the dict too) and == route(pkh_ra=False) elsewhere; the default flips (vs pkh_ra=False) are counted by H
    dd, dflip = 0, {}
    seen_ = set()
    for lens, H, h0, _ in R:
        if len(lens) < 2:
            continue
        r = B1.route(lens, H, h0)
        dd += r != B1.route(lens, H, h0, pkh_ra=H in hs)
        if (tuple(lens), H, h0) not in seen_ and r["arm"] != B1.route(lens, H, h0, pkh_ra=False)["arm"]:
            dflip[H] = dflip.get(H, 0) + 1
        seen_.add((tuple(lens), H, h0))
    print(f"PKH-RAH default-on: PKH_RA_ON = {B1.PKH_RA_ON}, PKH_RA_H = {B1.PKH_RA_H}; {dd} B > 1 rows where route() != route(pkh_ra=H in "
          f"PKH_RA_H) (must be 0); default flips by H (distinct rows): {dict(sorted(dflip.items()))}")
    bad += dd + (B1.PKH_RA_ON is not True) + (B1.PKH_RA_H != (8, 16, 24)) + any(H not in hs for H in dflip)
    # (5) on: flips by today's family; each flip an arms.json key, guard == the planner's first_min, H % 8 == 0
    sys.path.insert(0, str(ROOT))
    from kda_b200 import arms as AR
    HP = load(ROOT / "kda_b200" / "persistent" / "hyplan32.py", "hyplan32_r")
    fam = lambda a: "k8dhs" if a in ("k8", "k8dhs") else "pkh" if a.startswith("pkh") else "rahWTME" if a.startswith("rahWTME") \
        else "rah" if a.startswith("rah_") else a[:4].rstrip("q")                                         # noqa: E731
    seen, flips, nf, lines, fl = set(), {}, {}, [], set()
    nguard = 0
    for lens, H, h0, src in R:
        if len(lens) < 2 or (tuple(lens), H, h0) in seen:
            continue
        seen.add((tuple(lens), H, h0))
        r0, r1 = B1.route(lens, H, h0, pkh_ra=False), B1.route(lens, H, h0, pkh_ra=True)
        f = fam(r0["arm"])
        nf[f] = nf.get(f, 0) + 1
        p = r1.get("pkh_ra") or {}
        for m in p.get("preds") or {}:            # every priced m: the router's guard == the planner's first piece
            ch = [-(-x // 32) for x in lens for _ in range(H)]
            nguard += 1
            if not (B1.pkh_ra_guard(lens, H, m) and HP.pkh_first_min(ch, m) >= 5 and H % 8 == 0):
                bad += 1
                print("BAD pkh-ra guard", src, lens[:6], H, m)
        if r0["arm"] != r1["arm"]:
            flips[f] = flips.get(f, 0) + 1
            m = p["m"]
            ok = (r1["arm"] == B1.pkh_ra_name(m) and "route:" + B1.arm_of(r1["arm"]) in AR.ARMS and p["base_arm"] == r0["arm"]
                  and p["preds"][m] <= (1 - B1.PKH_RA_MARGIN) * p["base_pred"])
            if ok and not any(int(x) % 64 for x in lens):
                P = HP.build_packed(list(range(len(lens) * H)), [lens[c // H] for c in range(len(lens) * H)], 148, 31, m, "inst",
                                    B1.PKH_RA_D, 1, 3, rah=True)
                ok = HP.emulate_packed(P)["ok"]
            if not ok:
                bad += 1
                print("BAD pkh-ra flip", src, lens[:6], H, r0["arm"], r1["arm"], p)
            fl.add((tuple(lens), H))
            lines.append(f"{src[:34]:34s} B{len(lens):<3d} H{H:<3d} T{sum(lens):<7d} {r0['arm']:>22s} -> {r1['arm']:<26s} "
                         f"{p['preds'][m] / p['base_pred']:.3f} x {p['base_pred']}")
    tot = sum(flips.values())
    lines.append(f"PKH-RAH on: {tot} of {len(seen)} distinct B > 1 rows flip; by today's family " +
                 ", ".join(f"{f} {flips.get(f, 0)}/{n_}" for f, n_ in sorted(nf.items(), key=lambda x: -x[1])) +
                 f"; {nguard} priced (row, m) pass the first-piece guard")
    print(lines[-1])
    # the PKH2 census list (ratio <= 0.96 over m 8..64 x D 2 / 3): the router's flips are the census flips at m in PKH_RA_MS, D 3, H % 8 == 0
    G = pathlib.Path(_RR, "ksc/plan/mixed/pkh2/gain.json") if _RR else pathlib.Path("/nonexistent")
    if G.exists():
        cen = {(tuple(f["lens"]), f["H"]) for f in json.loads(G.read_text())["census_flips"]}
        al = {k for k in fl if not any(x % 64 for x in k[0])}
        cen8 = {k for k in cen if k[1] % 8 == 0}
        lines.append(f"PKH-RAH vs the PKH2 census list: census {len(cen)} flips ({len(cen8)} at H % 8 == 0); router flips (64-aligned) "
                     f"{len(al)}: in the census {len(al & cen)}, not in it {len(al - cen)}; census-only {len(cen8 - al)} (m outside "
                     f"{B1.PKH_RA_MS} or D 2 there, or the router's base differs)")
        print(lines[-1])
    if RA_PICKS:
        pathlib.Path(RA_PICKS).write_text("\n".join(lines) + "\n")
    probes = {"a2:16": ([12288, 2048, 1024, 1024], 16, "pkh24_rahWTME_x5mnq1_w3"),
              "cp8a:16": ([6144, 1024, 512, 256, 256], 16, "pkh24_rahWTME_x5mnq1_w3"),
              "cp16b:16": ([12288, 2048, 1024, 512, 256, 256], 16, "pkh24_rahWTME_x5mnq1_w3"),
              "cp8f:16": ([5056, 1536, 704, 640, 320], 16, "pkh28_rahWTME_x5mnq1_w3"),
              "mix8k:16": ([3008, 2048, 1216, 960, 640, 320, 128, 64], 16, "pkh48_x5mnq1_w2"),
              "cp8b:8": ([4096, 2048, 1024, 512, 256, 256], 8, "rahWTME_x5mnq1_w3")}
    for rid, (lens, H, want) in probes.items():
        got = B1.route(lens, H, True, pkh_ra=True)["arm"]
        ok = got == want
        bad += not ok
        print(f"PKH-RAH PKH2 row {rid}: {got} ({'ok' if ok else 'want ' + want})")
    return bad


if __name__ == "__main__":
    sys.exit(main())
