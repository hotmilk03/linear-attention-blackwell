"""B200 ablation ladders (bench/ladders.json): every step of a row from its baseline to today's routed arm, timed in the same rounds.
  python bench/ablation.py [--rows 1x8192:32,1x8192:8] [--cache a.tgz,b.tgz] [--out abl.jsonl] [--sota sota.jsonl ...] [--no-prec]
  python bench/ablation.py --sota-only [--k32 | --sota-arm tirx] [--rows ..] --out sota_abl.jsonl   # the rows' SOTA arms alone (tirx: its own env)
  CUTE_DSL_ARCH=sm_100a python bench/ablation.py --dry [--rows ..]                    # flow smoke on any GPU (numbers meaningless)
  python bench/ablation.py --ladders bench/axes.json --no-sota --no-prec --vs-den ...  # another row file (the 3-axis sweep), cheap check
Specs may carry levers: "<arms.json key>|f=4" (bench/specs.py).  --vs-den: each arm's output / final state vs the denominator's (max abs
difference / max abs, no FP64 reference) -- a wrong-arm guard for sweeps.
Per row: the denominator (k8; the padded x4mq1_w2 on H4), every step, and ctrl (a second instance of the baseline arm) are built in
ladder order on the same inputs (bench/inputs.py, seeded), each call captured as one CUDA graph (as bench/run.py).  ROUNDS rounds; in
round i the arm order is rotated by i; in each round every arm runs REPS back-to-back replays between two events; time = the per-call
median over rounds.  SM clock: NVML's SM clock read after every arm's block, median.  Precision: FP64 (tests/reference.py) o_med /
o_max / s_med / s_max of each arm divided by the denominator's.  x SOTA: the row's SOTA arm (ladders.json `sota`) timed in the same
rounds when it runs in this process (frost, cake_cp, inst, smallbh_fp32), else from --sota files (bench/sota_run.py or --sota-only
output: tirx needs its own env, *_k32 a process of their own).  drift = ctrl / baseline.  The table puts the old measured time
(bench/ablation_reference.json) next to each step."""
import argparse
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tests"))
import torch  # noqa: E402
import specs as SPECS  # noqa: E402

ROUNDS, REPS = 15, 20
LADDERS = json.loads((ROOT / "bench" / "ladders.json").read_text())["rows"]
INPROC_SOTA = ("frost", "cake_cp", "inst", "smallbh_fp32", "auto")


class Clock:
    """SM clock (GHz) via NVML; None when NVML is not there"""

    def __init__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            self.nv = None

    def __call__(self):
        if self.nv is None:
            return None
        try:
            return self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM) / 1000.0
        except Exception:  # noqa: BLE001
            return None


def capture(c, stream):
    for _ in range(3):
        c()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        c()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    return g


def rounds(graphs, stream, clock):
    """graphs: [(label, graph)] -> {label: (median us, [us per round], median GHz)}; round i starts at arm i mod n"""
    n = len(graphs)
    t = {lab: [] for lab, _ in graphs}
    ck = {lab: [] for lab, _ in graphs}
    for i in range(ROUNDS):
        for lab, g in graphs[i % n:] + graphs[:i % n]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(stream)
            for _ in range(REPS):
                g.replay()
            b.record(stream)
            b.synchronize()
            t[lab].append(a.elapsed_time(b) * 1000 / REPS)
            c = clock()
            if c is not None:
                ck[lab].append(c)
    return {lab: (statistics.median(t[lab]), t[lab], statistics.median(ck[lab]) if ck[lab] else None) for lab in t}


def sota_times(paths):
    """{(H, T, arm): us} from bench/sota_run.py / --sota-only jsonl files"""
    out = {}
    for p in paths:
        if not pathlib.Path(p).exists():
            print(f"--sota: no {p}", flush=True)
            continue
        for line in open(p):
            if line.startswith("{"):
                r = json.loads(line)
                if "arm" in r and "us" in r and "spec" not in r:
                    out[(r["H"], r["T"], r["arm"])] = r["us"]
    return out


def ref_times():
    p = ROOT / "bench" / "ablation_reference.json"
    return json.loads(p.read_text())["rows"] if p.exists() else {}


def pct(x):
    return "" if x is None else f"{100 * (x - 1):+.1f} %"


def table(row, recs, ref):
    old = {s["spec"]: s for s in ref.get(row["row"], {}).get("steps", [])}
    print(f"\n## {row['row']}  (SOTA {row['sota']}: {recs[0].get('sota_us') or '-'} us; drift ctrl / baseline "
          f"{pct(recs[0].get('drift'))})")
    print("| step | lever added | spec | us | old us | Δ prev | Δ base | x SOTA | O med / O max / S med / S max vs k8 | GHz |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
    for r in recs:
        p = r.get("prec_vs_den") or {}
        pr = " / ".join(f"{p[k]:.3f}" for k in ("o_med", "o_max", "s_med", "s_max") if p.get(k) is not None)
        if r.get("vs_den"):
            pr += f"vs den o {r['vs_den']['o']:.1e} s {r['vs_den']['s'] if r['vs_den']['s'] is None else format(r['vs_den']['s'], '.1e')}"
        if r.get("error"):
            pr += f"ERROR {r['error'][:80]}"
        lev = ", ".join(f"{k}={v}" if not isinstance(v, bool) else (k if v else f"{k} off") for k, v in r["levers"].items())
        lev += "" if r["single"] else " (jump)"
        o = old.get(r["spec"], {}).get("us")
        xs = "" if r.get("x_sota") is None else f"{r['x_sota']:.3f}"
        gz = "" if r.get("ghz") is None else f"{r['ghz']:.3f}"
        us = "" if r.get("us") is None else f"{r['us']:.1f}"
        print(f"| {r['step']} | {lev} | `{r['spec']}` | {us} | {o if o is not None else ''} | {pct(r.get('d_prev'))} | "
              f"{pct(r.get('d_base'))} | {xs} | {pr} | {gz} |")


def run_row(row, a, S, clock, sota_us, REF, kda_b200, AR, jit, IN, ref):
    lens, H, h0 = row["lens"], row["H"], row["h0"]
    T = sum(lens)
    inp, st0 = IN.make_batch(lens, H, h0)
    truth = None
    if not a.no_prec and (not a.dry or a.prec_dry):
        truth = REF.truth(torch, inp, st0, lens)
    items = [("den", row["denominator"], None)] + [(f"step{i}", s["spec"], s) for i, s in enumerate(row["steps"])] + \
        [("ctrl", row["ctrl"], None)]
    built, recs = {}, {}
    den_out = None
    for lab, spec, s in items:
        rec = dict(row=row["row"], H=H, T=T, label=lab, spec=spec)
        if s is not None:
            rec.update(step=s["step"], levers=s["levers"], single=s["single"], vs=s.get("vs"))
        t0 = time.time()
        try:
            n0 = len(jit.CACHE_EV)
            c = kda_b200.make_call(*inp[:7], None if h0 == "absent" else st0, spec=SPECS.resolve(spec), cu_seqlens=lens,
                                   h0=h0 != "absent")
            c()
            torch.cuda.synchronize()
            rec["compiled"] = sum(not e["hit"] for e in jit.CACHE_EV[n0:])
            if truth is not None:
                rec["prec"] = REF.precision(torch, c.out, c.st, truth)
            if a.vs_den:
                if lab == "den":
                    den_out = (c.out.float().clone(), None if c.st is None else c.st.float().clone())
                elif den_out is not None:
                    o = (c.out.float() - den_out[0]).abs().max() / den_out[0].abs().max().clamp_min(1e-30)
                    st = None if c.st is None or den_out[1] is None else \
                        float((c.st.float() - den_out[1]).abs().max() / den_out[1].abs().max().clamp_min(1e-30))
                    rec["vs_den"] = dict(o=float(o), s=st)
            built[lab] = (c, capture(c, S))
        except Exception as ex:  # noqa: BLE001
            rec["error"] = f"{type(ex).__name__}: {ex}"[:300]
        rec["build_s"] = round(time.time() - t0, 1)
        recs[lab] = rec
    so = row["sota"]
    sota_arm = None
    if not a.dry and so in INPROC_SOTA and not a.no_sota:
        try:
            import sota
            sota_arm = sota.Arm(torch, so, inp, st0)
            built["sota"] = (sota_arm, capture(sota_arm, S))
        except Exception as ex:  # noqa: BLE001
            print(json.dumps(dict(row=row["row"], sota=so, error=f"{type(ex).__name__}: {ex}"[:300])), flush=True)
    res = rounds([(lab, g) for lab, (_, g) in built.items()], S, clock)
    sus = res["sota"][0] if "sota" in res else sota_us.get((H, T, so))
    for lab, (us, per, ghz) in res.items():
        if lab in recs:
            recs[lab].update(us=round(us, 3), rounds_us=[round(x, 3) for x in per], ghz=ghz)
    den = recs["den"].get("prec")
    steps = [recs[f"step{i}"] for i in range(len(row["steps"]))]
    by_spec = {r["spec"]: r for r in steps}
    base = steps[0].get("us")
    for i, r in enumerate(steps):
        prev = by_spec.get(r.get("vs")) if r.get("vs") else (steps[i - 1] if i else None)
        if r.get("us") is not None:
            r["d_prev"] = r["us"] / prev["us"] if prev and prev.get("us") else None
            r["d_base"] = r["us"] / base if base else None
            r["x_sota"] = r["us"] / sus if sus else None
        if den and r.get("prec"):
            r["prec_vs_den"] = {k: r["prec"][k] / den[k] for k in ("o_med", "o_max", "s_med", "s_max") if den.get(k)}
    steps[0]["sota_us"] = round(sus, 3) if sus else None
    if recs["ctrl"].get("us") and base:
        steps[0]["drift"] = recs["ctrl"]["us"] / base
    out = [recs["den"]] + steps + [recs["ctrl"]]
    table(row, steps, ref)
    del built, sota_arm
    torch.cuda.synchronize()
    for F in jit.loaded_forks():
        AR.reset_row(F)
    torch.cuda.empty_cache()
    return out


def sota_only(a, S, rows):
    import sota
    import inputs as IN
    import reference as REF
    if a.k32:
        sota.install_k32()
    fo = open(a.out, "w") if a.out else None
    for row in rows:
        so = row["sota"]
        if so.endswith("_k32") != a.k32 or (a.sota_arm and so != a.sota_arm):
            continue
        T, H = sum(row["lens"]), row["H"]
        rec = dict(H=H, T=T, arm=so, row=row["row"])
        try:
            inp, st0 = IN.make_batch(row["lens"], H, row["h0"])
            arm = sota.Arm(torch, so, inp, st0)
            if not a.no_prec:
                rec["prec"] = REF.precision(torch, arm.out, arm.st, REF.truth(torch, inp, st0, row["lens"]), "auto")
            res = rounds([("sota", capture(arm, S))], S, Clock())
            rec["us"], rec["ghz"] = round(res["sota"][0], 3), res["sota"][2]
        except Exception as ex:  # noqa: BLE001
            rec["error"] = f"{type(ex).__name__}: {ex}"[-2000:]
        print(json.dumps(rec), flush=True)
        if fo:
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        torch.cuda.empty_cache()


def main():
    global ROUNDS, REPS, LADDERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladders", default=None, help="row file in ladders.json form (default bench/ladders.json; e.g. bench/axes.json)")
    ap.add_argument("--vs-den", action="store_true", help="each arm's output / state vs the denominator's (no FP64 reference)")
    ap.add_argument("--rows", default=None, help="comma list of ladders.json row ids (default: all)")
    ap.add_argument("--cache", default=None, help="comma list of precompiled cache tarballs to install first")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sota", nargs="*", default=[], help="jsonl files with SOTA times (bench/sota_run.py, --sota-only)")
    ap.add_argument("--no-sota", action="store_true", help="do not time the in-process SOTA arm")
    ap.add_argument("--sota-only", action="store_true")
    ap.add_argument("--k32", action="store_true", help="with --sota-only: the *_k32 SOTA arms (process-wide patches)")
    ap.add_argument("--sota-arm", default=None, help="with --sota-only: only the rows whose SOTA is this arm (e.g. tirx)")
    ap.add_argument("--no-prec", action="store_true")
    ap.add_argument("--dry", action="store_true", help="flow smoke on a non-B200 GPU: spoofed B200, CuTe kernels no-ops")
    ap.add_argument("--prec-dry", action="store_true", help="with --dry: run the FP64 reference too (slow on big rows)")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds: start no new row after it")
    a = ap.parse_args()
    ROUNDS, REPS = a.rounds, a.reps
    if a.ladders:
        LADDERS = json.loads(pathlib.Path(a.ladders).read_text())["rows"]
    want = a.rows.split(",") if a.rows else None
    rows = [r for r in LADDERS if not want or r["row"] in want]
    assert not want or len(rows) == len(want), f"unknown rows: {set(want) - {r['row'] for r in rows}}"
    torch.backends.cuda.matmul.allow_tf32 = False
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    if a.sota_only:
        return sota_only(a, S, rows)
    from kda_b200 import arms as AR, jit
    import kda_b200
    import inputs as IN
    import reference as REF
    jit.install()
    for t in (a.cache or "").split(","):
        if t:
            print(json.dumps(jit.cache_install(t))[:400], flush=True)
    if a.dry:
        jit.spoof_b200()
    jit.install_hook("check" if a.dry else "run")
    clock = Clock()
    sota_us = sota_times(a.sota)
    ref = ref_times()
    fo = open(a.out, "w") if a.out else None
    for row in rows:
        if a.deadline and time.time() > a.deadline:
            print(json.dumps(dict(row=row["row"], skipped="deadline")), flush=True)
            continue
        t0 = time.time()
        for rec in run_row(row, a, S, clock, sota_us, REF, kda_b200, AR, jit, IN, ref):
            if fo:
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
        print(f"ROW {row['row']} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
