"""ncu of package arms: each arm is built and warmed OUTSIDE the profiled window, then ONE call runs between cudaProfilerStart / Stop
inside an NVTX range `kda:<i>:<arm>`; the raw CSV becomes a per-arm metric table (tools/ncu_parse.py).

  python tools/ncu.py profile --arms route:x5mn_w3,route:x5rnq1_w3 --shape 1x8192:32 --out-dir nc/ [--name g] [--base route:x5mn_w3]
                              [--cache a.tgz] [--ncu /usr/local/cuda/bin/ncu] [--no-metrics]
      runs: ncu --profile-from-start off --clock-control none --cache-control none --nvtx <sections> --metrics <list> -f -o nc/g \\
                python tools/ncu.py target ...;   ncu -i nc/g.ncu-rep --page raw --csv --print-nvtx-rename kernel > nc/g.raw.csv;
            then parse -> nc/g.md / nc/g.csv / nc/g.json
  python tools/ncu.py target --arms .. [--shape ..] [--cache ..] [--dry]      the process ncu wraps (one profiled call per arm)
  python tools/ncu.py count --arms .. --map m.json [--dry]                    no ncu: torch.profiler lists the kernels one call launches
  python tools/ncu.py parse nc/g.raw.csv [--log nc/g.log] [--map m.json] [--base ARM] [--out nc/g]     (no GPU)
  python tools/ncu.py --ladder "1x8192:32 chain legs" profile --out-dir nc/          the steps of a bench/ladders.json row
Arm items: tools/profcommon.py (SPEC, SPEC+lever=value+..., arm.json), plus sota:<name> (bench SOTA arms, e.g. sota:frost).
Counter access: ncu needs a box that exposes the GPU counters (ERR_NVGPUCTRPERM otherwise).  Clock / cache control none: the default
locks the base clock (distorts unit trade-offs) and flushes L2 before every kernel.  Each value is one call: descriptive, not timing."""
import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ncu_parse as NP  # noqa: E402


def items_of(a):
    import profcommon as PC
    out = []
    if a.ladder:
        lens, H, h0, steps = PC.ladder(a.ladder)
        out += [(sp, lb, (lens, H, h0)) for sp, lb in steps]
    out += [(x, x, None) for x in (a.arms or "").split(",") if x]
    return out


def build_all(a, torch):
    """-> [(item, label, shape name, call)] built in order (arms that fail to build are reported and skipped)"""
    import profcommon as PC
    import kda_b200
    jit = PC.setup(torch, "check" if a.dry else "run", (a.cache or "").split(","), a.dry)
    built = []
    for item, label, shp in items_of(a):
        try:
            if item.startswith("sota:"):
                import sota
                lens, H, h0 = PC.parse_shape(a.shape) if a.shape else shp
                inp, st0 = PC.inputs(lens, H, h0)
                c = sota.Arm(torch, item[5:], inp, st0)
            else:
                lab, spec, base = PC.resolve(item)
                shp = shp or (PC.parse_shape(a.shape) if a.shape else PC.shape_of(base if base else item))
                if shp is None:
                    raise ValueError("no shape: pass --shape BxT:H")
                lens, H, h0 = shp
                inp, st0 = PC.inputs(lens, H, h0)
                jit.CUR["arm"] = item
                c = PC.make(kda_b200, inp, st0, lens, h0, spec)
            c()                                   # build + warm, outside the window
            torch.cuda.synchronize()
            built.append((item if "/" not in item else pathlib.Path(item).stem, label, PC.shape_name(lens, H, h0), c))
        except Exception as ex:  # noqa: BLE001
            print(f"NCU BUILD FAIL {item}: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
    return built, jit


def target(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_stream(torch.cuda.Stream())
    built, jit = build_all(a, torch)
    for i, (item, label, shape, c) in enumerate(built):
        c()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(f"kda:{i}:{item}")
        torch.cuda.profiler.start()
        c()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        torch.cuda.nvtx.range_pop()
        print(f"NCU RUN OK {item} {shape}", flush=True)
    print("build cache misses:", [e["kernel"][-12:] for e in jit.CACHE_EV if not e.get("hit")][:6], flush=True)
    return 0 if len(built) == len(items_of(a)) else 1


def count(a):
    """no ncu: per arm, the kernels one call launches (torch.profiler); a throw-away session first (the first session of a process can
    record no kernels)"""
    import torch
    from torch.profiler import ProfilerActivity, profile
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_stream(torch.cuda.Stream())
    built, _ = build_all(a, torch)
    x = torch.zeros(16, device="cuda")
    with profile(activities=[ProfilerActivity.CUDA]):
        x.add_(1)
        torch.cuda.synchronize()
    mp = []
    for item, label, shape, c in built:
        c()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            c()
            torch.cuda.synchronize()
        ks = [e.name for e in p.events() if getattr(e, "device_type", None) is not None and str(e.device_type).endswith("CUDA")
              and not e.name.startswith(("Memcpy", "Memset", "cudaMemcpy", "cudaMemset"))]
        mp.append(dict(arm=item, label=label, shape=shape, n_kernels=len(ks), kernels=[k[:160] for k in ks]))
        print(f"NCU COUNT {item} {shape}: {len(ks)} kernels {[k[:40] for k in ks][:6]}", flush=True)
    if a.map:
        pathlib.Path(a.map).write_text(json.dumps(dict(arms=mp, dry=a.dry), indent=1) + "\n")
    return 0


def write_tables(res, out, base=None, labels=None):
    order = res["order"]
    rows = NP.table(res["arms"], order, base=base or (order[0] if order else None), labels=labels)
    text = NP.md(rows)
    text += f"\n\nrows assigned by {res['method']}; " + (f"deltas vs {base or (order[0] if order else '-')}" if order else "no arms")
    text += "".join(f"\n- note: {n}" for n in res["notes"])
    if res["refused"]:
        text += "\n\nmetrics ncu refused: " + ", ".join(res["refused"])
    pathlib.Path(out + ".md").write_text(text + "\n")
    print(text)
    keys = [k for k, _, _ in NP.NCU_COLS]
    import csv
    with open(out + ".csv", "w", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(["arm", "label"] + keys + ["kernels"])
        for arm in order:
            m = res["arms"].get(arm, {})
            w.writerow([arm, (labels or {}).get(arm, arm)] + ["" if m.get(k) is None else m[k] for k in keys] + ["; ".join(m.get("kernels", []))])
    pathlib.Path(out + ".json").write_text(json.dumps(res, indent=1, default=str) + "\n")


def profile(a):
    """run ncu on `target`, export the raw page with NVTX names, parse"""
    od = pathlib.Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    rep = od / a.name
    log = od / f"{a.name}.log"
    fwd = [x for x in sys.argv[1:] if x != "profile"]
    tgt = [sys.executable, "-u", str(HERE / "ncu.py")] + _strip(fwd, ("--out-dir", "--name", "--base", "--ncu", "--timeout"),
                                                               ("--no-metrics",)) + ["target"]
    sect = [y for s in NP.NCU_SECTIONS for y in ("--section", s)]
    met = [] if a.no_metrics else ["--metrics", NP.NCU_METRICS]

    def go(m):
        cmd = [a.ncu, *NP.NCU_FLAGS, *sect, *m, "-f", "-o", str(rep)] + tgt
        print("+", " ".join(cmd), flush=True)
        with open(log, "w") as fo:
            return subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, timeout=a.timeout).returncode
    rc = go(met)
    txt = log.read_text(errors="replace")
    if met and any(s in txt for s in ("Failed to find metric", "==ERROR== Unknown metric")):
        print("ncu refused the metric list: again with the sections only", flush=True)
        rc = go([])
        txt = log.read_text(errors="replace")
    print(f"ncu rc={rc}; {txt.count('==PROF== Profiling')} kernel passes, {txt.count('NCU RUN OK')} arms", flush=True)
    if not (od / f"{a.name}.ncu-rep").exists():
        print("\n".join(txt.splitlines()[-15:]))
        return 1
    raw = od / f"{a.name}.raw.csv"
    with open(raw, "w") as fo:
        subprocess.run([a.ncu, "-i", str(od / f"{a.name}.ncu-rep"), "--page", "raw", "--csv", "--print-nvtx-rename", "kernel"], stdout=fo,
                       check=True)
    res = NP.parse(raw, log, a.map or None)
    labels = {it: lb for it, lb, _ in items_of(a)}
    write_tables(res, str(od / a.name), a.base or None, labels)
    return 0 if rc == 0 else 1


def _strip(argv, with_val, flags):
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False
            continue
        if x in with_val:
            skip = True
            continue
        if any(x.startswith(f + "=") for f in with_val) or x in flags:
            continue
        out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="")
    ap.add_argument("--ladder", default="")
    ap.add_argument("--shape", default="")
    ap.add_argument("--cache", default="")
    ap.add_argument("--dry", action="store_true", help="spoofed B200 on another GPU: CuTe kernels are no-ops (flow check)")
    ap.add_argument("--map", default="", help="count: write the map here; profile / parse: cross-check against it")
    ap.add_argument("--out-dir", default="ncu_out")
    ap.add_argument("--name", default="ncu")
    ap.add_argument("--base", default="", help="deltas vs this arm (default: the first profiled arm)")
    ap.add_argument("--ncu", default="ncu")
    ap.add_argument("--no-metrics", action="store_true", help="sections only (no explicit metric list)")
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("cmd", choices=("profile", "target", "count", "parse"))
    ap.add_argument("raw", nargs="?", default="", help="parse: the raw CSV")
    ap.add_argument("--log", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "parse":
        res = NP.parse(a.raw, a.log or None, a.map or None)
        write_tables(res, a.out or str(pathlib.Path(a.raw).with_suffix("")).removesuffix(".raw"), a.base or None)
        return 0
    if not (a.arms or a.ladder):
        ap.error("--arms or --ladder")
    return dict(profile=profile, target=target, count=count)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
