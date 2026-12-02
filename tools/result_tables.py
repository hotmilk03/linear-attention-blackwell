"""Write RESULTS.md: every shape's result and every SOTA arm's time, from the data files in the repo.
  python tools/result_tables.py            (rewrites RESULTS.md)
Part 1, B = 1 and H <= 32, 12-02, the current arms: kda_b200/routes.json + bench/sota_reference.json.
Part 2, H 48-96, B > 1 batches, h0 variants, 11-22, the earlier arm generation: bench/scoreboard_wide.json."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARMS1 = ["frost", "frost_k32", "cake_cp", "cake_cp_k32", "smallbh_fp32", "tirx", "inst", "auto"]
ARMS2 = ["frost", "cake_cp", "smallbh_fp32", "tirx1", "tirx2", "inst", "auto"]
NAME2 = {"tirx1": "tirx (split)", "tirx2": "tirx (fused)"}
WORLD = {"route": "route", "cp": "cp", "sf": "cp (sf)", "ph": "ph", "cph": "cph"}
VERDICT = {"W": "win", "L": "loss", "T": "tie", "M": "mixed", "S": "SOTA only"}
H0 = {"random": "h0 random", "zero": "h0 = 0", "mixed": "h0 mixed", "absent": "no h0"}


def kt(T):
    return f"{T // 1024}K" if T % 1024 == 0 and T >= 1024 else str(T)


def shape(lens):
    return f"{len(lens)}×{kt(lens[0])}" if len(set(lens)) == 1 else "+".join(kt(x) for x in lens)


def x(a, b):
    return f"{a / b:.2f}×" if a and b else "–"


def part1(L):
    routes = json.loads((ROOT / "kda_b200/routes.json").read_text())["cells"]
    ref = json.loads((ROOT / "bench/sota_reference.json").read_text())["cells"]
    routes.sort(key=lambda c: (-c["H"], c["T"]))
    L += ["## 1. One sequence (B = 1), H 1–32: current arms (12-02)", "",
          "Reproducible from this repo: `bench/run.py` (ours) and `bench/sota_run.py --arms all` (SOTA) on a B200.",
          "",
          "- **ours µs** = ratio × SOTA µs (`kda_b200/routes.json`).",
          "  - The ratio is ours / best SOTA, measured on the same box.",
          "  - `*` = an estimate composed from paired runs.",
          "- **Speed-up** = SOTA time / ours.",
          "- **FlashInfer default** = `backend=\"auto\"`. **inst** = FlashInfer's shipped persistent kernel (`cute-dsl-persistent`).", "",
          "### 1a. Result per shape", "",
          "| H | T | arm (world) | ours µs | best SOTA | SOTA µs | ours / SOTA | speed-up vs best SOTA | vs FlashInfer default | vs inst |",
          "|---:|---:|---|---:|---|---:|---:|---:|---:|---:|"]
    for c in routes:
        r = ref[f"H{c['H']}:{c['T']}"]["same_box"]
        ours = c["ratio"] * c["sota_us"]
        w = c["spec"].split(":")[0]
        L.append(f"| {c['H']} | {kt(c['T'])} | {WORLD.get(w, w)}{' *' if c.get('estimate') else ''} | {ours:.1f} | {c['sota']} | "
                 f"{c['sota_us']:.1f} | {c['ratio']:.3f} | **{1 / c['ratio']:.2f}×** | {x(r.get('auto'), ours)} | {x(r.get('inst'), ours)} |")
    L += ["", "### 1b. Every SOTA arm per shape (µs; bold = best)", "",
          "- **Same rental.** All arms of a cell, ours included, were timed in the same rental. `–` = not timed on that cell.",
          "- **inst** was timed only where H is a multiple of 8, and **FlashInfer default** only for H ≥ 4.",
          "- **k32** = FROST / CAKE with the CP fan-out raised to 32.", "",
          "| H | T | " + " | ".join(ARMS1) + " |", "|---:|---:|" + "---:|" * len(ARMS1)]
    for c in routes:
        e = ref[f"H{c['H']}:{c['T']}"]
        L.append(f"| {c['H']} | {kt(c['T'])} | " + " | ".join(
            (("**%.1f**" if a == e["best"] else "%.1f") % e["same_box"][a]) if a in e["same_box"] else "–" for a in ARMS1) + " |")


def part2(L):
    W = json.loads((ROOT / "bench/scoreboard_wide.json").read_text())["rows"]
    W.sort(key=lambda r: (len(r["lens"]) > 1, -r["H"], sum(r["lens"]), r["h0"]))
    L += ["", "## 2. H 48–96, batches of sequences, h0 variants: earlier arm generation (11-22)", "",
          "**Read this before using the numbers.**",
          "- **ours** is the routed arm of the 11-22 router, which is an earlier arm generation:",
          "  - the k8 / k8dhs persistent chain kernels;",
          "  - the hybrid x{N}… arms;",
          "  - the B > 1 tail rule.",
          "- **In the package since 12-02, not re-timed.** The 45 rows with an arm of ours are in `kda_b200/routes_wide.json` and their arms in",
          "  `kda_b200/arms.json` (dry-run launch logs and sm_100a cubins identical to the 11-22 code); `make_call` takes B > 1 (`cu_seqlens`) and",
          "  h0 absent. The times below have not been re-measured since 11-22.",
          "- **Same box per row.** Each row's arms were timed on one box (b2b graph-timed median). Different rows can come from different boxes.",
          "- **Verdict.** ≤ −5 % is a win, ≥ +5 % a loss, otherwise a tie. SOTA only = no arm of ours (H4 batches), so the router falls back to the",
          "  best SOTA.",
          "- **inst** is the best SOTA on 17 of these 51 rows: every H ≥ 64 batch, 1×32K at H96, and most B > 1 batches at H8–H32 with h0 = 0.",
          "", "### 2a. Result per shape", "",
          "| shape (sequences × tokens) | H | h0 | ours arm | ours µs | best SOTA | SOTA µs | ours / SOTA | speed-up | vs FlashInfer default | vs inst | verdict |",
          "|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for r in W:
        o, s, a = r["ours_us"], r["sota_us"], r["sota_all"]
        L.append(f"| {shape(r['lens'])} | {r['H']} | {H0[r['h0']]} | {r['ours_arm'] or '–'} | {o or '–'} | {NAME2.get(r['sota'], r['sota'])} | "
                 f"{s} | {f'{o / s:.3f}' if o else '–'} | {f'**{s / o:.2f}×**' if o else '–'} | {x(a.get('auto'), o)} | {x(a.get('inst'), o)} | "
                 f"{VERDICT.get(r['verdict'], r['verdict'])} |")
    L += ["", "### 2b. Every SOTA arm per shape (µs; bold = best)", "",
          "Upright = same run as the row's best SOTA. Exceptions: 3 rows are the mean of two boxes, as on the scoreboard, and 1 row is the nearest",
          "box (`sota_all_source` in `bench/scoreboard_wide.json`). FROST / CAKE k32 arms did not exist yet.",
          "*Italic* = not timed in that run: median of the other scoreboard runs of the same shape (other boxes), for orientation only.", "",
          "| shape | H | h0 | " + " | ".join(NAME2.get(a, a) for a in ARMS2) + " |", "|---|---:|---|" + "---:|" * len(ARMS2)]
    for r in W:
        a, o = r["sota_all"], r.get("sota_other_box", {})
        L.append(f"| {shape(r['lens'])} | {r['H']} | {H0[r['h0']]} | " + " | ".join(
            (("**%.1f**" if n == r["sota"] else "%.1f") % a[n]) if a.get(n) else (f"*{o[n]:.1f}*" if o.get(n) else "–") for n in ARMS2) + " |")


def main():
    L = ["# Results: every shape, ours and every SOTA arm (B200)", "",
         "Generated by `python tools/result_tables.py`; do not edit by hand. README.md has the summary.", ""]
    part1(L)
    part2(L)
    (ROOT / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
