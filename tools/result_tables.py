"""Markdown tables of the scoreboard per shape, from kda_b200/routes.json and bench/sota_reference.json.
  python tools/result_tables.py            -> prints the two tables in README.md (per-shape speed-up; per-shape SOTA times)"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARMS = ["frost", "frost_k32", "cake_cp", "cake_cp_k32", "smallbh_fp32", "tirx", "inst", "auto"]
WORLD = {"route": "route", "cp": "cp", "sf": "cp (sf)", "ph": "ph", "cph": "cph"}


def kt(T):
    return f"{T // 1024}K"


def main():
    routes = json.loads((ROOT / "kda_b200/routes.json").read_text())["cells"]
    ref = json.loads((ROOT / "bench/sota_reference.json").read_text())["cells"]
    routes.sort(key=lambda c: (-c["H"], c["T"]))
    print("| H | T | arm (world) | ours µs | best SOTA | SOTA µs | ours / SOTA | speed-up vs best SOTA | vs FlashInfer default | vs inst |")
    print("|---:|---:|---|---:|---|---:|---:|---:|---:|---:|")
    for c in routes:
        r = ref[f"H{c['H']}:{c['T']}"]["same_box"]
        ours = c["ratio"] * c["sota_us"]
        world = c["spec"].split(":")[0]
        x = lambda a: f"{r[a] / ours:.2f}×" if a in r else "–"  # noqa: E731
        print(f"| {c['H']} | {kt(c['T'])} | {WORLD.get(world, world)}{' *' if c.get('estimate') else ''} | {ours:.1f} | {c['sota']} | "
              f"{c['sota_us']:.1f} | {c['ratio']:.3f} | **{1 / c['ratio']:.2f}×** | {x('auto')} | {x('inst')} |")
    print()
    print("| H | T | " + " | ".join(ARMS) + " |")
    print("|---:|---:|" + "---:|" * len(ARMS))
    for c in routes:
        e = ref[f"H{c['H']}:{c['T']}"]
        cells = [("**%.1f**" if a == e["best"] else "%.1f") % e["same_box"][a] if a in e["same_box"] else "–" for a in ARMS]
        print(f"| {c['H']} | {kt(c['T'])} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
