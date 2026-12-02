"""Time the SOTA kernels on the routed cells, same inputs and timing as bench/run.py (the call, state reset included, captured as one
CUDA graph; rounds of back-to-back replays; median), plus FP64 precision.
  python bench/sota_run.py [--arms best|all] [--k32] [--cells H32:8192,..] [--out sota.jsonl] [--no-prec] [--order cost] [--deadline E]
  --arms best   each cell's best SOTA from kda_b200/routes.json (default); all = the scoreboard's candidate set (sota.candidates)
  --only / --skip  arm-name filters (TIRx needs its own env: run it as a separate process with --only tirx)
  --k32         the *_k32 arms only (FROST piece cap / CAKE CP parts 32: process-wide patches, so a separate process)
expected_us = routes.json sota_us for the cell's best arm; vs_expected = us / expected_us.
  python bench/sota_run.py --ratio run.jsonl sota.jsonl [sota_k32.jsonl ...]    same-box ratio ours / best SOTA per cell"""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tests"))


def ratio(paths):
    rows = [json.loads(l) for p in paths if pathlib.Path(p).exists() for l in open(p) if l.startswith("{") and '"H"' in l]
    ours = {(r["H"], r["T"]): r["us"] for r in rows if "spec" in r and "us" in r}
    best = {}
    for r in rows:
        if "arm" in r and "us" in r:
            k = (r["H"], r["T"])
            if k not in best or r["us"] < best[k][1]:
                best[k] = (r["arm"], r["us"])
    routes = {(c["H"], c["T"]): c for c in json.loads((ROOT / "kda_b200/routes.json").read_text())["cells"]}
    print(f"{'H':>3} {'T':>7} {'ours us':>9} {'best SOTA':>14} {'us':>9} {'ratio':>6} {'table':>6}")
    for k in sorted(ours, key=lambda x: (-x[0], x[1])):
        if k in best:
            a, u = best[k]
            print(f"{k[0]:>3} {k[1]:>7} {ours[k]:>9.2f} {a:>14} {u:>9.2f} {ours[k] / u:>6.3f} {routes.get(k, {}).get('ratio') or float('nan'):>6.3f}")


def main():
    if "--ratio" in sys.argv:
        return ratio(sys.argv[sys.argv.index("--ratio") + 1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", choices=("best", "all"), default="best")
    ap.add_argument("--k32", action="store_true")
    ap.add_argument("--cells", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-prec", action="store_true")
    ap.add_argument("--order", choices=("table", "cost"), default="table")
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--only", default=None, help="comma list of arm names to run (e.g. tirx)")
    ap.add_argument("--skip", default=None, help="comma list of arm names to leave out")
    a = ap.parse_args()
    import torch
    import sota
    import inputs as IN
    import reference as REF
    from run import time_graph
    if a.k32:
        sota.install_k32()
    torch.backends.cuda.matmul.allow_tf32 = False
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    want = set(a.cells.split(",")) if a.cells else None
    cells = json.loads((ROOT / "kda_b200/routes.json").read_text())["cells"]
    if a.order == "cost":
        cells.sort(key=lambda c: c["H"] * c["T"])
    fo = open(a.out, "w") if a.out else None
    for cell in cells:
        H, T = cell["H"], cell["T"]
        if want and f"H{H}:{T}" not in want:
            continue
        names = [cell["sota"]] if a.arms == "best" else sota.candidates(T, H, a.k32)
        names = [n for n in names if n.endswith("_k32") == a.k32 and (not a.only or n in a.only.split(",")) and n not in (a.skip or "").split(",")]
        ref = None
        for nm in names:
            rec = dict(H=H, T=T, arm=nm)
            if nm == cell["sota"]:
                rec["expected_us"] = cell["sota_us"]
            if a.deadline and time.time() > a.deadline:
                rec["skipped"] = "deadline"
            else:
                t0 = time.time()
                try:
                    inp, st0 = IN.make_inputs(T, H, True)
                    arm = sota.Arm(torch, nm, inp, st0)
                    arm()
                    torch.cuda.synchronize()
                    if not a.no_prec:
                        ref = ref or REF.truth(torch, inp, st0, [T])
                        rec["prec"] = REF.precision(torch, arm.out, arm.st, ref, "auto")
                    rec["us"], g = time_graph(arm, S)
                    del g, arm
                    if rec.get("expected_us"):
                        rec["vs_expected"] = round(rec["us"] / rec["expected_us"], 3)
                except Exception as ex:  # noqa: BLE001
                    rec["error"] = f"{type(ex).__name__}: {ex}"[-3000:]
                rec["s"] = round(time.time() - t0, 1)
            print(json.dumps(rec), flush=True)
            if fo:
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
