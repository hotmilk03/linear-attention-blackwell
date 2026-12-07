"""PKH planner gate (no GPU, no torch): hyplan32.build_packed + emulate_packed + acyclic_packed on every planned row x m x mask x D x
warm (x ramp), the negative control (servers walk their units backwards -> a cycle), the planner limits, and a cross-check against the
census prototype ksc/plan/mixed/pkh_plan.py (same units, same P0, same LPT) when that file is present.
pkh4 (PKH-RAH, stage 2): build_packed(rah=True) on the PKH2 planner grid (ksc/plan/mixed/pkh2/planner_check.py: 12 real-shape rows x
H 8 / 16 / 24 x m 16..40 x D 2 / 3, ramp 3, mask 31, J0 1) through emulate_packed's RAH checks (first piece >= 5 J0, loader in-SM ==
fused in-SM, U ring) + acyclic_packed; negative controls: the stage-1 piece-local loader test must fail on every multi-piece CTA's plan,
a missing H_U / shifted P0 must fail, mask != 31 and a first piece < 5 J0 must be refused.
  python tests/test_pkh_plan.py [--quick] [--rah-only]"""
import importlib.util
import itertools
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
_sp = importlib.util.spec_from_file_location("hyplan32_pkh", ROOT / "kda_b200" / "persistent" / "hyplan32.py")
HP = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(HP)
_RR = os.environ.get("KDA_RESEARCH_ROOT", "")   # the research tree (optional cross-check; unset -> skipped)
PROTO = pathlib.Path(_RR, "ksc/plan/mixed/pkh_plan.py") if _RR else pathlib.Path("/nonexistent")
QUICK = "--quick" in sys.argv
SM = 148
MIX8K = [3000, 2048, 1200, 900, 600, 300, 100, 44]


def pad(L, g=64):
    return [-(-x // g) * g for x in L]


# the B200 round's rows (results/pkh1/PREREG_PKH1.md) + two odd profiles; lens padded to 64 as the router requires
ROWS = [("mix8k", pad(MIX8K), H) for H in (12, 16, 20, 24, 32)] + [("1024x16", [1024] * 16, H) for H in (8, 16)] + \
    [("ctrl3", [1024, 3072, 4096], 16), ("odd", [32, 96, 2048, 64, 5120, 160], 24), ("mix8k_pad32", pad(MIX8K, 32), 16)]
MS = (32, 40, 48, 56, 64) if QUICK else (16, 32, 40, 48, 56, 64, 80, 96)
MASKS = (31, 15) if QUICK else (31, 15, 7, 3, 0b10101)
DS = (2,) if QUICK else (1, 2, 3, 4)
WARMS = (1,) if QUICK else (1, 2)
RAMPS = (0,) if QUICK else (0, 3)

FAIL = []
# pkh4: the PKH2 planner grid (ksc/plan/mixed/pkh2/rows.py REAL; lens already 64-aligned)
RAH_ROWS = {"a2": [12288, 2048, 1024, 1024], "cp8a": [6144, 1024, 512, 256, 256], "cp16b": [12288, 2048, 1024, 512, 256, 256],
            "cp8f": [5056, 1536, 704, 640, 320], "cp16": [8192, 4096, 2048, 1024, 512, 512], "cp16h": [8192, 4096, 4096],
            "cp3": [6144, 1024, 1024], "cp8c": [7168, 512, 256, 256], "cp16c": [14336, 1024, 512, 512],
            "mix8k": [3008, 2048, 1216, 960, 640, 320, 128, 64], "cp8b": [4096, 2048, 1024, 512, 256, 256],
            "bnd7": [3520, 1856, 1152, 832, 512, 320, 192]}
RAH_HS = (8, 16, 24)
RAH_MS = (16, 24, 32) if QUICK else (16, 20, 24, 28, 32, 36, 40)
RAH_DS = (3,) if QUICK else (2, 3)


def check(ok, msg):
    if not ok:
        FAIL.append(msg)
        if len(FAIL) <= 20:
            print("FAIL", msg, flush=True)


def plan(lens, H, m, mask=31, ring="inst", D=2, warm=1, ramp=0, rah=False):
    chains = list(range(len(lens) * H))
    return HP.build_packed(chains, [lens[c // H] for c in chains], SM, mask, m, ring, D, warm, ramp, rah=rah)


def rah_grid():
    """pkh4 PKH-RAH: the PKH2 planner grid with rah=True (ramp 3, mask 31, J0 1, as route:pkh<m>_rahWTME_x5mnq1_w3) + negative controls"""
    t0 = time.time()
    n = neg = multi = 0
    for (name, lens), H, m, D in itertools.product(RAH_ROWS.items(), RAH_HS, RAH_MS, RAH_DS):
        nch = len(lens) * H
        if m >= nch:
            continue
        tag = f"RAH {name} H{H} m{m} D{D}"
        try:
            P = plan(lens, H, m, 31, "inst", D, 1, 3, rah=True)
        except ValueError as ex:
            check(False, f"{tag}: unexpected refusal {ex}")
            continue
        check(P["rah"] and P["hdr"][HP.H_U] == P["layout"]["u"] and P["first_min"] >= HP.NST, f"{tag}: rah plan header / first piece")
        e = HP.emulate_packed(P)
        check(e["ok"], f"{tag}: emulate {e['errors'][:3]}")
        a = HP.acyclic_packed(P)
        check(a["ok"], f"{tag}: event graph has a cycle ({a})")
        # negative control: the stage-1 piece-local loader test disagrees as soon as a CTA holds > 1 piece
        nm = sum(1 for j in range(P["nch"]) if sum(1 for x in P["pieces"] if x[0] == j) > 1)
        multi += nm
        en = HP.emulate_packed(P, loader="piece")
        check(en["ok"] == (nm == 0), f"{tag}: piece-local loader control ok={en['ok']} with {nm} multi-piece CTAs")
        neg += (not en["ok"])
        # without RAH the same plan has no U ring (stage 1 / knob-off plans unchanged)
        Q = plan(lens, H, m, 31, "inst", D, 1, 3)
        check(Q["hdr"][HP.H_U] == 0 and "u" not in Q["layout"] and Q["hdr"] == P["hdr"][:HP.H_U] + [0] + P["hdr"][HP.H_U + 1:] and
              Q["units"] == P["units"] and Q["ssrc"] == P["ssrc"], f"{tag}: rah=False plan != rah plan minus the U ring")
        n += 1
    print(f"RAH grid: {n} plans (emulate RAH checks + DAG) in {time.time() - t0:.0f} s; piece-local loader control failed on {neg} plans "
          f"({multi} multi-piece CTAs)", flush=True)
    check(n > 0 and neg > 0, "RAH grid: no plan / the negative control never fired")
    P = plan(RAH_ROWS["a2"], 16, 24, 31, "inst", 3, 1, 3, rah=True)
    bad = dict(P, hdr=list(P["hdr"]))
    bad["hdr"][HP.H_U] = 0
    check(not HP.emulate_packed(bad)["ok"], "RAH negative control: missing H_U passes emulation")
    bad = dict(P, ssrc=list(P["ssrc"]))
    bad["ssrc"][P["poff"][P["nch"]] + 3] += 1
    check(not HP.emulate_packed(bad)["ok"], "RAH negative control: shifted P0 passes emulation")
    bad = dict(P, layout=dict(P["layout"], total=P["layout"]["u"] + HP.U_BYTES))
    check(not HP.emulate_packed(bad)["ok"], "RAH negative control: a U ring too small passes emulation")
    for args, why in (((RAH_ROWS["a2"], 16, 24, 15), "mask 15"), (([64] * 2 + [4096], 16, 40, 31), "first piece < 5 J0")):
        try:
            plan(*args, "inst", 3, 1, 3, rah=True)
            check(False, f"RAH limit: {why} accepted")
        except ValueError:
            pass
    print(f"RAH negative controls done ({time.time() - t0:.0f} s)", flush=True)


def main():
    t0 = time.time()
    n = 0
    if "--rah-only" in sys.argv:
        rah_grid()
        print(f"PKH PLAN (RAH only) {'PASS' if not FAIL else 'FAIL'}: {len(FAIL)} failures ({time.time() - t0:.0f} s)")
        return 1 if FAIL else 0
    for (name, lens, H), m, mask, D, warm, ramp in itertools.product(ROWS, MS, MASKS, DS, WARMS, RAMPS):
        rings = ["inst"] + (["chain"] if HP.contiguous(mask) and D >= 2 else [])
        for ring in rings:
            tag = f"{name} H{H} m{m} mask{mask} {ring} D{D} J0 {warm} ramp {ramp}"
            try:
                P = plan(lens, H, m, mask, ring, D, warm, ramp)
            except ValueError as ex:                       # e.g. too few servers: not a plan
                check(SM - min(m, len(lens) * H) < HP.MIN_SRV, f"{tag}: unexpected refusal {ex}")
                continue
            e = HP.emulate_packed(P)
            check(e["ok"], f"{tag}: emulate {e['errors'][:3]}")
            # the deadlock model is per instance-ring order; run it on every plan but the slowest grid corner
            if not QUICK or ring == "inst":
                a = HP.acyclic_packed(P)
                check(a["ok"], f"{tag}: event graph has a cycle ({a})")
            n += 1
    print(f"emulate + DAG: {n} plans in {time.time() - t0:.0f} s", flush=True)
    # negative controls: a reversed server walk must deadlock, a moved P0 must fail emulation, a wrong header total must fail
    P = plan(pad(MIX8K), 16, 48)
    a = HP.acyclic_packed(P, reverse_servers=True)
    check(not a["ok"], f"negative control: reversed server order should have a cycle ({a})")
    print(f"negative control (reversed server walk): {a['done']} of {a['nodes']} events complete", flush=True)
    bad = dict(P, ssrc=list(P["ssrc"]))
    u = P["poff"][P["nch"]] + 3
    bad["ssrc"][u] += 1
    check(not HP.emulate_packed(bad)["ok"], "negative control: shifted P0 passes emulation")
    bad = dict(P, hdr=list(P["hdr"]))
    bad["hdr"][HP.H_PKN] += 5
    check(not HP.emulate_packed(bad)["ok"], "negative control: wrong H_PKN passes emulation")
    bad = dict(P, spt0=list(P["spt0"]))
    bad["spt0"][u] += HP.C
    check(not HP.emulate_packed(bad)["ok"], "negative control: wrong chain-local offset passes emulation")
    # limits
    try:
        plan([64] * 2100, 1, 64)
        check(False, "limit: > PKH_MAX_PIECES chain pieces accepted")
    except ValueError:
        pass
    check(HP.H_POFF + SM + 1 <= HP.H_PKN and HP.H_PKN + SM <= HP.H_DDS, "header words: POFF < PKN < DDS")
    check(HP.PKH_MAX_PIECES == 2048, "DUMP base table = 2048 int64 words below the header")
    # m >= chains: one chain per CTA, same units as build() (warm per CTA == per chain)
    P1 = plan([2048, 2048], 16, 64)
    B1 = HP.build(list(range(32)), [2048] * 32, SM, 31, "inst", 2, 1, warm=1)
    check(P1["nch"] == 32 and sorted(P1["units"]) == sorted((j, c0, n_, j, c0) for (j, c0, n_) in HP.units(B1["chunks"], 31, None, 1, 0)),
          "m >= chains: PKH units == build()'s")
    rah_grid()
    # kernel constant consistency (text: the kernel module needs cutlass)
    for mod in ("persistent_cph", "persistent"):      # U2a: PKH in both generators
        kt = (ROOT / "kda_b200" / mod / "kernel.py").read_text()
        check(f"HY_PKN = {HP.H_PKN}" in kt, f"{mod}/kernel.py HY_PKN == hyplan32.H_PKN")
        check(f"HY_POFF = {HP.H_POFF}" in kt and f"HY_DDS = {HP.H_DDS}" in kt, f"{mod}/kernel.py POFF / DDS == planner")
    # cross-check against the census prototype (same LPT, same unit list incl. P0 / chain-local offsets)
    if PROTO.exists():
        sp = importlib.util.spec_from_file_location("pkh_plan_proto", PROTO)
        PR = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(PR)
        k = 0
        for (name, lens, H), m in itertools.product(ROWS[:7], (32, 40, 48, 64, 96)):
            for ramp in (0, 3):
                Q = PR.build_pkh(lens, H, m, ramp=ramp, D=2)
                P = plan(lens, H, m, ramp=ramp)
                same = (P["units"] == [tuple(u) for u in Q["units"]] and P["makespan"] == Q["makespan"] and
                        P["ssrc"] == Q["ssrc"] and P["spt0"] == Q["spt0"] and P["sdst"] == Q["sdst"] and P["poff"] == Q["poff"])
                check(same, f"prototype cross-check {name} H{H} m{m} ramp {ramp}")
                k += 1
        print(f"prototype cross-check: {k} plans identical to pkh_plan.build_pkh", flush=True)
    print(f"PKH PLAN {'PASS' if not FAIL else 'FAIL'}: {len(FAIL)} failures ({time.time() - t0:.0f} s)")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
