"""px1 (12-05): FlashInfer backend="ptx" (NVlabs kda-for-kda static PTX, SM103a-only as shipped; sm_100a via sota/ptx_b200.py) against
our routed arm and the in-process FlashInfer arms (inst, frost, auto) on one B200: same inputs, same rounds, CUDA graphs.
  python bench/ptx_cmp.py [--rows 1x8192:96,..] [--cache a.tgz,b.tgz] [--out px.jsonl] [--rounds 15] [--reps 20] [--deadline E] [--no-prec]
  CUTE_DSL_ARCH=sm_100a python bench/ptx_cmp.py --dry [--rows ..]   # any GPU: spoofed B200, our kernels no-ops (cache hit / miss only),
                                                                     # ptx planned + shim built + TMA table uploaded, stops at its launch
Rows: bench/ptx1.json (ladders.json fields: `steps[0].spec` = ours, `denominator` = k8 for the precision ratio; `arms` = FlashInfer arms).
Per row: inputs bench/inputs.make_batch(lens, H, "random") (raw q / k, raw gate pre-activation, beta logits, h0 0.1 randn); the FP64
truth (tests/reference.py); every arm built, called once (FP64 precision: o / s median and max, and their ratio to the denominator's),
then captured as one CUDA graph (state reset included, as bench/run.py).  The denominator runs once for precision only (not timed).
Timing as bench/ablation.py: ROUNDS rounds, arm order rotated by round, REPS back-to-back replays per arm between two events, per-call
median; NVML SM clock.  Records: us, x_ours, x_ptx; ptx: its plan (schedule string, bound programs, grid) and cubins; inst: its piece
schedule (CTAs, split chains: FlashInfer's shape-generic planner on this device's SM count)."""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tests"))
import torch  # noqa: E402
import ablation as AB  # noqa: E402

ROWS = ROOT / "bench" / "ptx1.json"
PREC = ("o_med", "o_max", "s_med", "s_max")


def inst_plan(lens, H):
    """FlashInfer cute-dsl-persistent's piece schedule for these lengths on this device: (CTAs, pieces, split chains)"""
    from flashinfer.kda_kernels.persistent import forward as PF
    sms = PF._sm_count(torch.device("cuda", torch.cuda.current_device()))
    off, chain, *_, G, nbuf = PF._piece_schedule(list(lens), H, sms, "cpu")
    return dict(sms=sms, ctas=int(G), pieces=int(chain.numel()), split_chains=int(nbuf))


def clear_cuda_error():
    """dry runs: take the pending launch error (no kernel image) off the CUDA runtime the process loaded, so the next op does not see it"""
    import ctypes
    import re
    for line in open("/proc/self/maps"):
        m = re.search(r"(/\S*libcudart\.so[.\d]*)$", line.strip())
        if m:
            return ctypes.CDLL(m.group(1)).cudaGetLastError()
    return None


def table(row, recs):
    b3 = row.get("b300_ptx_us")
    print(f"\n## {row['row']}  lens {row['lens'] if len(row['lens']) <= 8 else len(row['lens'])}  (B300 ptx #9247: {b3 or '-'} us)")
    print("| arm | spec | us | x ours | x ptx | o_med | o_max | s_max | o_max / den | s_max / den | GHz | note |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in recs:
        p, pd = r.get("prec") or {}, r.get("prec_vs_den") or {}
        f = lambda d, k, s: "" if d.get(k) is None else format(d[k], s)  # noqa: E731
        note = ""
        if r.get("ptx_plan"):
            note = "; ".join(f"{x['schedule']} {x['programs']} grid {x['grid']}" for x in r["ptx_plan"])
        if r.get("inst_plan"):
            note = "CTAs {ctas}, pieces {pieces}, split {split_chains}".format(**r["inst_plan"])
        if r.get("error"):
            note = "ERROR " + r["error"][-160:].replace("\n", " ")
        print(f"| {r['label']} | `{r['spec']}` | {f(r, 'us', '.1f')} | {f(r, 'x_ours', '.3f')} | {f(r, 'x_ptx', '.3f')} | "
              f"{f(p, 'o_med', '.2e')} | {f(p, 'o_max', '.2e')} | {f(p, 's_max', '.2e')} | {f(pd, 'o_max', '.3f')} | "
              f"{f(pd, 's_max', '.3f')} | {f(r, 'ghz', '.3f')} | {note} |")


def run_row(row, a, S, clock, M):
    kda_b200, AR, jit, IN, REF, sota, PX = M
    lens, H = row["lens"], row["H"]
    T = sum(lens)
    inp, st0 = IN.make_batch(lens, H, row.get("h0", "random"))
    truth = None
    if not a.no_prec and not a.dry:
        t0 = time.time()
        truth = REF.truth(torch, inp, st0, lens)
        print(f"truth {row['row']} {time.time() - t0:.1f} s", flush=True)
    ours = row["steps"][0]["spec"]
    items = [("den", row["denominator"]), ("ours", ours)] + [(n, n) for n in row["arms"] if not a.dry or n == "ptx"]
    built, recs = {}, []
    for lab, spec in items:
        rec = dict(row=row["row"], H=H, T=T, B=len(lens), label=lab, spec=spec)
        if lab == "den" and (spec == ours or (truth is None and not a.dry)):     # dry: built anyway (cache hit / miss)
            continue
        t0 = time.time()
        np0, n0 = len(PX.PLANS), len(jit.CACHE_EV)
        c = None
        try:
            if lab in ("den", "ours"):
                c = kda_b200.make_call(*inp[:7], st0, spec=spec, cu_seqlens=lens, h0=True)
                c()
                layout = "vk"
            else:
                if spec == "inst":
                    rec["inst_plan"] = inst_plan(lens, H)
                c = sota.Arm(torch, spec, inp, st0)          # runs the call once
                layout = "auto"
            torch.cuda.synchronize()
            ev = jit.CACHE_EV[n0:]
            if ev:
                rec.update(kernels=len(ev), missed=sum(not e["hit"] for e in ev))
                if a.dry:
                    rec["kernel_ids"] = sorted({f"{e['module']}/{e['kernel']}" for e in ev})
            if truth is not None:
                rec["prec"] = REF.precision(torch, c.out, c.st, truth, layout)
            if lab != "den" and not a.dry:
                built[lab] = (c, AB.capture(c, S))
        except Exception as ex:  # noqa: BLE001
            rec["error"] = f"{type(ex).__name__}: {ex}"[-1500:]
            if a.dry:
                rec["cleared_cuda_error"] = clear_cuda_error()
        if spec == "ptx":
            rec["ptx_plan"] = PX.PLANS[np0:]
            rec["ptx_cubins"] = {k: {x: v.get(x) for x in ("arch", "ptxas_version", "cached", "regs", "spill_st", "spill_ld", "cubin_sha16")}
                                 for k, v in PX.INFO.items()}
        rec["build_s"] = round(time.time() - t0, 1)
        recs.append(rec)
        if lab == "den":
            del c
            torch.cuda.empty_cache()
    res = AB.rounds([(lab, g) for lab, (_, g) in built.items()], S, clock) if built else {}
    by = {r["label"]: r for r in recs}
    for lab, (us, per, ghz) in res.items():
        by[lab].update(us=round(us, 3), rounds_us=[round(x, 3) for x in per], ghz=ghz)
    ou, pu = by.get("ours", {}).get("us"), by.get("ptx", {}).get("us")
    den = (by.get("den") or by.get("ours") or {}).get("prec") or {}
    for r in recs:
        if r.get("us"):
            r["x_ours"] = r["us"] / ou if ou else None
            r["x_ptx"] = r["us"] / pu if pu else None
        if r.get("prec") and den:
            r["prec_vs_den"] = {k: r["prec"][k] / den[k] for k in PREC if r["prec"].get(k) is not None and den.get(k)}
        if r.get("ptx_plan") is not None or r["label"] == "ours":
            r["b300_ptx_us"] = row.get("b300_ptx_us")
    table(row, recs)
    del built
    torch.cuda.synchronize()
    for F in jit.loaded_forks():
        AR.reset_row(F)
    torch.cuda.empty_cache()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=None, help="comma list of bench/ptx1.json row ids (default: all, in file order)")
    ap.add_argument("--rowfile", default=str(ROWS))
    ap.add_argument("--cache", default=None, help="comma list of precompiled cache tarballs (our arms) to install first")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-prec", action="store_true")
    ap.add_argument("--dry", action="store_true", help="flow smoke on a non-B200 GPU (CUTE_DSL_ARCH=sm_100a): no timing, no precision")
    ap.add_argument("--rounds", type=int, default=AB.ROUNDS)
    ap.add_argument("--reps", type=int, default=AB.REPS)
    ap.add_argument("--deadline", type=float, default=None, help="epoch seconds: start no new row after it")
    a = ap.parse_args()
    AB.ROUNDS, AB.REPS = a.rounds, a.reps
    rows = json.loads(pathlib.Path(a.rowfile).read_text())["rows"]
    want = a.rows.split(",") if a.rows else None
    rows = [r for r in rows if not want or r["row"] in want]
    assert not want or len(rows) == len(want), f"unknown rows: {set(want) - {r['row'] for r in rows}}"
    torch.backends.cuda.matmul.allow_tf32 = False
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    from kda_b200 import arms as AR, jit
    import kda_b200
    import inputs as IN
    import reference as REF
    import sota
    from sota import ptx_b200 as PX
    jit.install()
    fo = open(a.out, "w") if a.out else None

    def emit(rec):
        print(json.dumps(rec, default=str)[:3000], flush=True)
        if fo:
            fo.write(json.dumps(rec, default=str) + "\n")
            fo.flush()
    for t in (a.cache or "").split(","):
        if t:
            emit(jit.cache_install(t))
    if a.dry:
        jit.spoof_b200()
    jit.install_hook("check" if a.dry else "run")
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    emit(dict(kind="ptx_install", gpu=p.name, sms=p.multi_processor_count, cc=f"{p.major}.{p.minor}", torch=torch.__version__,
              **PX.install(dry=a.dry)))
    clock = AB.Clock()
    M = (kda_b200, AR, jit, IN, REF, sota, PX)
    for row in rows:
        if a.deadline and time.time() > a.deadline:
            emit(dict(row=row["row"], skipped="deadline"))
            continue
        t0 = time.time()
        for rec in run_row(row, a, S, clock, M):
            if fo:
                fo.write(json.dumps(rec, default=str) + "\n")
                fo.flush()
        print(f"ROW {row['row']} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
