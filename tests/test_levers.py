"""levers.json against the ladders (no GPU): every single-lever step of bench/ladders.json, rebuilt with arms.with_levers from its
previous step (or `vs`), must equal the arms.json entry of the step (knobs and hy; only the hy workspace key differs).
  python tests/test_levers.py"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kda_b200 import arms as AR  # noqa: E402

L = json.loads((ROOT / "bench" / "ladders.json").read_text())["rows"]


def nz(d):
    return {k: v for k, v in d.items() if v not in (0, None) or k == "restore_tail"}


ok = bad = multi = 0
for r in L:
    prev = None
    for s in r["steps"]:
        base = s.get("vs") or prev
        prev = s["spec"]
        if base is None:
            continue
        if not s["single"]:
            multi += 1
            continue
        lv = {k: v for k, v in s["levers"].items() if AR.LEVERS[k]["kind"] != "world"}
        world = [k for k in s["levers"] if AR.LEVERS[k]["kind"] == "world"]
        want = AR.arm(s["spec"])
        if world:                                       # a one-lever world step: same knobs / hy, the world's own fields
            got = AR.arm(base)
            same = nz(got["knobs"]) == nz(want["knobs"]) and {k: v for k, v in got["hy"].items() if k != "key"} == \
                {k: v for k, v in want["hy"].items() if k != "key"} and AR.module_of(got) == AR.module_of(want)
        else:
            got = AR.with_levers(base, **lv)
            same = nz(got["knobs"]) == nz(want["knobs"]) and {k: v for k, v in got["hy"].items() if k != "key"} == \
                {k: v for k, v in want["hy"].items() if k != "key"} and AR.module_of(got) == AR.module_of(want) and \
                all(got.get(k) == want.get(k) for k in want if k not in ("knobs", "hy", "name", "levers"))
        ok += same
        bad += not same
        print(f"{r['row']:22s} {base:36s} + {','.join(f'{k}={v}' for k, v in s['levers'].items()):24s} -> {s['spec']:34s} "
              f"{'SAME' if same else 'DIFF'}")
        if not same:
            print("   got ", {k: v for k, v in nz(got["knobs"]).items()}, got["hy"])
            print("   want", {k: v for k, v in nz(want["knobs"]).items()}, want["hy"])
print(f"LEVERS {ok}/{ok + bad} single-lever steps rebuilt exactly; {multi} multi-lever steps (jumps) named in ladders.json")
sys.exit(1 if bad else 0)
