"""PKH planner gate on a B200 round's rows (no GPU, no torch): tests/test_pkh_plan.py's grid (build_packed + emulate_packed +
acyclic_packed on every row x m x mask x D x warm x ramp, its negative controls and limits) run on the round's B > 1 rows of
tests/pkh_rows.py instead of its built-in list, plus the exact plans the round launches (m of each PKH arm, mask 31, D 2, J0 1, ramp 0).
  python tests/pkh_plan_rows.py pkh2 [--quick]"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_pkh_plan as TP  # noqa: E402
from pkh_rows import rows  # noqa: E402


def main(rnd):
    R = [(rid, list(lens), H) for rid, (_, lens, H, h0, arms) in rows(rnd).items() if len(lens) > 1]
    seen, TP.ROWS = set(), []
    for rid, lens, H in R:
        if (tuple(lens), H) not in seen:
            seen.add((tuple(lens), H))
            TP.ROWS.append((rid.split(":")[0], lens, H))
    # test_pkh_plan's prototype cross-check walks ROWS[:7] x m up to 96, and the census prototype needs chains >= m: rows with >= 96
    # chains first (stable), the smaller rows (ctrlB 48, cp8a:16 80 chains) still get the full emulate + DAG grid
    TP.ROWS.sort(key=lambda r: len(r[1]) * r[2] < 96)
    big = sum(len(r[1]) * r[2] >= 96 for r in TP.ROWS)
    if big < 7:     # pkh3 has 6 such rows: the prototype cross-check gets pkh1's mix8k H24 (192 chains) as its 7th (one more grid row)
        TP.ROWS.insert(big, ("mix8k_h24_proto", TP.pad(TP.MIX8K), 24))
        print(f"{rnd}: {big} rows with >= 96 chains; mix8k H24 added for the prototype cross-check", flush=True)
    print(f"{rnd}: {len(TP.ROWS)} distinct B > 1 rows x m {TP.MS} x masks {TP.MASKS} x D {TP.DS} x J0 {TP.WARMS} x ramp {TP.RAMPS}", flush=True)
    n = 0
    for rid, (_, lens, H, h0, arms) in rows(rnd).items():         # the exact launched plans
        for s in arms:
            if "pkh" in s:
                m = int(s.split("pkh")[1].split("_")[0])
                P = TP.plan(list(lens), H, m)
                e, a = TP.HP.emulate_packed(P), TP.HP.acyclic_packed(P)
                TP.check(e["ok"] and a["ok"], f"{rnd} {rid} {s}: emulate {e['ok']} DAG {a['ok']}")
                print(f"  {rid:11s} {s.split(':')[1]:18s} chain CTAs {P['nch']:3d} pieces {P['npc']:4d} makespan {P['makespan']:4d} units "
                      f"{len(P['units']):5d} emulate {e['ok']} DAG {a['ok']}", flush=True)
                n += 1
    print(f"exact round plans: {n}", flush=True)
    return TP.main()


if __name__ == "__main__":
    sys.exit(main(next(a for a in sys.argv[1:] if not a.startswith("--"))))
