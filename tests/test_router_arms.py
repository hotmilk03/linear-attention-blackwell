"""Every arm the package's router can return exists in kda_b200/arms.json (U3, 12-05; pure python, no torch, no GPU):
  1. the tables: every spec of routes.json / routes_old.json, arms.UNALIGNED, arms.route_b1_padded at every routes.json H x T 1K..256K;
  2. the B > 1 batch router through arms.route_batch (batch.route + batch.arm_of) under every env variant (KDA_BRULE unset / t0,
     KDA_BRULE_MR unset / 1, KDA_PKH unset / 0 / 1, KDA_PKH_HYB unset / 0 / 1, pkh4: KDA_PKH_RA unset / 0 / 1 x KDA_PKH_RA_H unset / "16,24,8";
     default-on at H16 since pkh4a1 / pkh4a2) on the routes_old.json rows,
     the measured-table keys
     (F35 / F42), the PKH round rows (tests/pkh_rows.py), a seeded sample of tests/ref/batch.json.gz (--full: all of it) and seeded random
     length profiles x H 8..128: the name batch.route returns, mapped by batch.arm_of, must be an arms.json key and route_batch must return
     it (no None, no KeyError at make_call).  Before U3, KDA_BRULE=t0 returned rah_x5mnq1_w2 / _w3 (no arm).
  The route() argument-only knob points (ws 0, c_base k8, rah / table off) are not reachable through the package; their names without an
  arm are listed, not failed.
  3. persistent_cph is frozen and never routed (U3 4d, 12-06): no spec of 1. and no arm 2. returns (any env variant) runs on the
     persistent_cph generator (arms.module_of) or in a CP-H world (cph / cph0).
  python tests/test_router_arms.py [--full] [--no-arm-of: the pre-U3 package, router names as is (shows the t0 KeyError rows)]"""
import gzip
import itertools
import json
import os
import pathlib
import random
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEYS = ("KDA_BRULE", "KDA_BRULE_MR", "KDA_PKH", "KDA_PKH_HYB", "KDA_PKH_RA", "KDA_PKH_RA_H")
for k in KEYS:
    os.environ.pop(k, None)
pkg = types.ModuleType("kda_b200")          # kda_b200.arms / .batch without the package __init__ (which imports torch)
pkg.__path__ = [str(ROOT / "kda_b200")]
sys.modules["kda_b200"] = pkg
sys.path.insert(0, str(ROOT / "tests"))
from kda_b200 import arms as AR, batch as BR  # noqa: E402
from pkh_rows import ROUNDS  # noqa: E402

bad = []
routed = {}                                  # 3.: every spec the package can route to -> where it came from
# 1. tables
for c in AR.ROUTES:
    routed.setdefault(c["spec"], f"routes.json H{c['H']} T{c['T']}")
for c in AR.ROUTES_OLD:
    routed.setdefault(c["spec"], f"routes_old.json {c['lens'][:4]} H{c['H']} {c['h0']}")
routed.setdefault(AR.UNALIGNED, "arms.UNALIGNED")
for c in AR.ROUTES:
    if c["spec"] not in AR.ARMS:
        bad.append(f"routes.json H{c['H']} T{c['T']}: {c['spec']}")
for c in AR.ROUTES_OLD:
    if c["spec"] not in AR.ARMS:
        bad.append(f"routes_old.json {c['lens'][:4]} H{c['H']} {c['h0']}: {c['spec']}")
if AR.UNALIGNED not in AR.ARMS:
    bad.append(f"arms.UNALIGNED {AR.UNALIGNED}")
nb1 = 0
for H in sorted({c["H"] for c in AR.ROUTES}):
    for T in (1024 * 2 ** i for i in range(9)):
        for t in (T, T + 64, T - 64):
            r = AR.route_b1_padded(H, t)
            nb1 += 1
            if r is not None:
                routed.setdefault(r[0], f"route_b1_padded H{H} T{t}")
            if r is None or r[0] not in AR.ARMS:
                bad.append(f"route_b1_padded H{H} T{t}: {r}")
print(f"ROUTER ARMS tables: routes.json {len(AR.ROUTES)}, routes_old.json {len(AR.ROUTES_OLD)}, UNALIGNED, route_b1_padded {nb1} "
      f"-> {len(bad)} missing")

# 2. B > 1 router under every env variant
prof = [(list(c["lens"]), c["H"], c["h0"]) for c in AR.ROUTES_OLD if len(c["lens"]) > 1]
prof += [(list(k[0]), k[1], "random" if k[2] else "absent") for k in list(BR.F35_TABLE) + list(BR.F42_TABLE)]
prof += [(list(l), H, h0) for rnd in ROUNDS.values() for _, l, H, h0, _ in rnd if len(l) > 1]
ref = [r for r in json.load(gzip.open(ROOT / "tests/ref/batch.json.gz", "rt"))["rows"] if len(r["lens"]) > 1]
rng = random.Random(1205)
if "--full" not in sys.argv:
    ref = rng.sample(ref, 500)
prof += [(list(r["lens"]), r["H"], r["h0"]) for r in ref]
for _ in range(300):
    B = rng.choice([2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64])
    lens = [64 * rng.randint(1, rng.choice([8, 32, 128, 512])) for _ in range(B)]
    if rng.random() < 0.3:
        lens = [lens[0]] * B
    prof.append((lens, rng.choice([8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 128]), rng.choice(["random", "zero", "mixed", "absent"])))
envs = []
for brule, mr, pk, hyb, ra, rah in itertools.product((None, "t0"), (None, "1"), (None, "0", "1"), (None, "0", "1"), (None, "0", "1"),
                                                     (None, "16,24,8")):
    if pk == "0" and (hyb is not None or ra is not None or rah is not None):
        continue                                # KDA_PKH=0 turns the extensions off too (tests/test_batch.py / test_pkh_router check that)
    if rah is not None and ra is not None:
        continue                                # KDA_PKH_RA 0 / 1 overrides the H scope
    envs.append({k: v for k, v in zip(KEYS, (brule, mr, pk, hyb, ra, rah)) if v is not None})
ARM_OF = (lambda n: n) if "--no-arm-of" in sys.argv else BR.arm_of      # --no-arm-of: the pre-U3 package (router name as is)
if "--no-arm-of" in sys.argv:
    AR.route_batch = lambda lens, H, h0=True, _f=AR.route_batch: (lambda s: s if s in AR.ARMS else None)(
        AR.old_spec(lens, H, h0) or ("route:" + BR.route(list(lens), H, h0)["arm"]
                                     if len(lens) > 1 and not any(int(x) % 64 for x in lens) else _f(lens, H, h0)))
names, per_env, raw_missing = {}, {}, set()
for env in envs:
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    tag = "+".join(f"{k}={v}" for k, v in env.items()) or "default"
    n_bad = 0
    for lens, H, h0 in prof:
        hb = h0 != "absent"
        got = AR.route_batch(lens, H, hb)
        if any(int(x) % 64 for x in lens):     # the package's unaligned guard answers before the router: k8bet (H % 8 == 0) or None
            if AR.old_spec(lens, H, hb) is None and got != (AR.UNALIGNED if H % 8 == 0 else None):
                n_bad += 1
                bad.append(f"{tag}: unaligned {lens[:6]} H{H} {h0}: route_batch {got}")
            continue
        name = BR.route(lens, H, hb)["arm"]
        s = "route:" + ARM_OF(name)
        if got is not None:
            routed.setdefault(got, f"{tag}: route_batch {lens[:4]} H{H} {h0}")
        if ("route:" + name) not in AR.ARMS:
            raw_missing.add(name)
        names.setdefault(s, set()).add(tag)
        if s not in AR.ARMS:
            n_bad += 1
            if n_bad <= 3:
                bad.append(f"{tag}: {lens[:6]} H{H} {h0} -> {name} -> {s}: not in arms.json")
        elif got is None or (got != s and AR.old_spec(lens, H, hb) is None):
            n_bad += 1
            if n_bad <= 3:
                bad.append(f"{tag}: {lens[:6]} H{H} {h0}: route_batch {got} != {s}")
    per_env[tag] = n_bad
for k in KEYS:
    os.environ.pop(k, None)
print(f"ROUTER ARMS B > 1: {len(prof)} profiles x {len(envs)} env variants; arms returned: "
      + ", ".join(f"{s[6:]} [{len(t)}]" for s, t in sorted(names.items())))
print(f"   router names without an arm of their own, run through batch.arm_of: {sorted(raw_missing)}")
print("   per env misses: " + ", ".join(f"{t} {n}" for t, n in per_env.items() if n) if any(per_env.values()) else "   per env misses: none")
# route() argument-only knob points (not reachable through the package): listed only
info = {}
for kw in (dict(ws=0, pkh=False), dict(c_base="k8", pkh=False), dict(rah=False, pkh=False), dict(table=False)):
    for lens, H, h0 in prof[:600]:
        n = BR.arm_of(BR.route(lens, H, h0 != "absent", **kw)["arm"])
        if "route:" + n not in AR.ARMS:
            info.setdefault(n, set()).add(",".join(f"{k}={v}" for k, v in kw.items()))
print(f"   (info) route() argument-only names without an arm: {dict((k, sorted(v)) for k, v in sorted(info.items()))}")
# 3. persistent_cph frozen, never routed
frozen = [(sp, src) for sp, src in sorted(routed.items()) if sp in AR.ARMS and (AR.module_of(AR.ARMS[sp]) == "persistent_cph"
                                                                                  or AR.ARMS[sp]["world"] in ("cph", "cph0"))]
bad += [f"routed to persistent_cph: {sp} ({src})" for sp, src in frozen]
print(f"ROUTER ARMS frozen persistent_cph: {len(routed)} distinct routed specs (tables + route_b1_padded + route_batch under {len(envs)} env "
      f"variants), on persistent_cph / a CP-H world: {len(frozen)}")
for b in bad[:20]:
    print("MISSING", b)
print(f"ROUTER ARMS {'PASS' if not bad else 'FAIL'}: {len(bad)} problems")
sys.exit(1 if bad else 0)
