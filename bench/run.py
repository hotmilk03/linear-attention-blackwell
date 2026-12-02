"""B200 scoreboard of the routed cells: time (kernel-alone CUDA graph), FP64 precision, output hash.
  python bench/run.py [--cache kda_b200_cache.tgz] [--cells H32:8192,H4:4096] [--out run.jsonl] [--no-prec] [--order cost] [--deadline EPOCH]
Timing: the call captured as one CUDA graph, ROUNDS rounds of REPS back-to-back replays between
two events, the per-call median over rounds.  expected_us = the route table's ratio x the best SOTA's time on the scoreboard box.
prec_match: o_max / s_max equal (rel 1e-9) to the scoreboard run's (bench/reference_prec.json) -- the end-to-end regression check."""
import argparse
import hashlib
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
import kda_b200  # noqa: E402
from kda_b200 import arms as AR, jit  # noqa: E402
import inputs as IN  # noqa: E402

ROUNDS, REPS = 15, 20


def time_graph(c, stream):
    for _ in range(3):
        c()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        c()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(ROUNDS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(stream)
        for _ in range(REPS):
            g.replay()
        b.record(stream)
        b.synchronize()
        res.append(a.elapsed_time(b) * 1000 / REPS)
    return statistics.median(res), g


def digest(*ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None)
    ap.add_argument("--cells", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-prec", action="store_true")
    ap.add_argument("--order", choices=("table", "cost"), default="table", help="cost: smallest H*T first")
    ap.add_argument("--dry", action="store_true", help="flow smoke on a non-B200 GPU: spoofed B200, CuTe kernels no-ops (numbers meaningless)")
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds: start no new cell after it")
    a = ap.parse_args()
    jit.install()
    if a.cache:
        print(json.dumps(jit.cache_install(a.cache))[:400], flush=True)
    if a.dry:
        jit.spoof_b200()
    jit.install_hook("check" if a.dry else "run")
    torch.backends.cuda.matmul.allow_tf32 = False
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    want = set(a.cells.split(",")) if a.cells else None
    fo = open(a.out, "w") if a.out else None
    import reference as REF
    RP = json.loads((ROOT / "bench/reference_prec.json").read_text())["cells"]
    cells = list(AR.ROUTES)
    if a.order == "cost":
        cells.sort(key=lambda c: c["H"] * c["T"])
    for cell in cells:
        H, T, spec = cell["H"], cell["T"], cell["spec"]
        if want and f"H{H}:{T}" not in want:
            continue
        if a.deadline and time.time() > a.deadline:
            print(json.dumps(dict(H=H, T=T, spec=spec, skipped="deadline")), flush=True)
            continue
        rec = dict(H=H, T=T, spec=spec, expected_us=round(cell["ratio"] * cell["sota_us"], 2) if cell.get("ratio") else None)
        t0 = time.time()
        try:
            inp, st0 = IN.make_inputs(T, H, True)
            n0 = len(jit.CACHE_EV)
            c = kda_b200.make_call(*inp[:7], st0, spec=spec)
            c()
            torch.cuda.synchronize()
            rec["digest"] = digest(c.out, c.st)
            rec["compiled"] = sum(not e["hit"] for e in jit.CACHE_EV[n0:])
            if not a.no_prec:
                ref = REF.truth(torch, inp, st0, [T])
                rec["prec"] = REF.precision(torch, c.out, c.st, ref)
                rp = RP.get(f"H{H}:{T}")
                if rp and rp["spec"] == spec:
                    rec["prec_match"] = all(abs(rec["prec"][x] - rp[x]) <= 1e-9 * abs(rp[x]) for x in ("o_max", "s_max"))
            rec["us"], g = time_graph(c, S)
            torch.cuda.synchronize()
            rec["digest_after"] = digest(c.out, c.st)       # replays rewrite the same buffers from the same inputs
            del g
            if rec.get("expected_us"):
                rec["vs_expected"] = round(rec["us"] / rec["expected_us"], 3)
        except Exception as ex:  # noqa: BLE001
            rec["error"] = f"{type(ex).__name__}: {ex}"[:300]
        rec["s"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        if fo:
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        for F in jit.loaded_forks():
            AR.reset_row(F)


if __name__ == "__main__":
    main()
