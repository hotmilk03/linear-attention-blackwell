"""Run the sweep of e2e/sweep.py: G0 (gdn_point.py) then the sublayers (sublayer.py), one subprocess per (model, TP) with all of
the model's backends interleaved.  A subprocess that dies (a backend's illegal access poisons the CUDA context) is rerun one backend
per process for the backends that have no record yet.  Stops starting new work after --deadline (epoch seconds).
  python e2e/run_sweep.py --out DIR [--cache a.tgz,b.tgz] [--deadline EPOCH] [--only g0|sub] [--dry]"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

E2E = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(E2E))
import sweep as SW  # noqa: E402
from models import MODELS  # noqa: E402


def done_backends(path, model, tp):
    got = set()
    if path.exists():
        for l in path.read_text().splitlines():
            if l.startswith("{"):
                r = json.loads(l)
                if r.get("model") == model and r.get("tp") == tp:
                    got.add((r["call"], r["backend"]))
    return got


def run(cmd, log, timeout):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, start_new_session=True).returncode
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n")
            return -9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--deadline", type=float, default=time.time() + 3600)
    ap.add_argument("--only", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--sweep", default="a", help="e2e/sweep.py SWEEPS key")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    common = ["--rounds", str(a.rounds), "--reps", str(a.reps)] + (["--cache", a.cache] if a.cache else []) + (["--dry"] if a.dry else [])
    left = lambda: a.deadline - time.time()          # noqa: E731
    if a.sweep == "g0" or a.only == "g0":     # gdn-port: the G0 GDN points (e2e/gdn_point.py over SW.G0)
        for sh in SW.G0:
            if left() < 60:
                break
            rc = run([py, "-u", str(E2E / "gdn_point.py"), "--shapes", sh, "--backends", SW.G0_BACKENDS, "--out", str(out / "g0.jsonl")]
                     + common, out / "g0.log", min(600, left()))
            print(f"G0 {sh}: rc {rc}", flush=True)
        return
    sublayer, backends = SW.SWEEPS[a.sweep]
    for model, tps, calls in sublayer:
        bes = backends["softplus" if MODELS[model]["gate"] == "softplus" else "lb"]
        for tp in tps:
            if left() < 90:
                print(f"deadline: skip {model} tp{tp}", flush=True)
                continue
            jl = out / "sub.jsonl"
            base = [py, "-u", str(E2E / "sublayer.py"), "--model", model, "--tp", str(tp), "--calls", ",".join(calls), "--out", str(jl)]
            groups = [g for g in (",".join(b for b in bes.split(",") if "k32" not in b),
                                  ",".join(b for b in bes.split(",") if "k32" in b)) if g]
            rc = 0
            for g in groups:                  # the k32 arms patch FROST / Cake process-wide: their own process
                rc |= run(base + ["--backends", g] + common, out / "sub.log", min(900, left()))
            print(f"SUB {model} tp{tp}: rc {rc}", flush=True)
            if rc != 0:
                got = done_backends(jl, model, tp)
                for be in bes.split(","):
                    if be.startswith("sota:") and "set" in be:
                        continue          # per-cell arm sets: their failures are recorded per arm, no rerun
                    miss = [c for c in calls if (c, be) not in got]
                    if miss and left() > 60:
                        rc2 = run(base[:-4] + ["--calls", ",".join(miss), "--out", str(jl), "--backends", be] + common,
                                  out / "sub.log", min(600, left()))
                        print(f"   rerun {be} {len(miss)} calls: rc {rc2}", flush=True)


if __name__ == "__main__":
    main()
