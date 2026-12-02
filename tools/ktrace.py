"""In-kernel clock trace of any arm: build its measurement twin (the arm's knobs | the trace bits; nothing else changes), run it, check it
bitwise against the untraced arm, dump the stamps to npz and parse them into the chain-leg table and a per-CTA start / exit table.

  python tools/ktrace.py --arms route:lzf5dx_rahWTME_x5rnq1_w4,route:x5mn_w3 --shape 1x8192:32 --out-dir tr/ [--cache a.tgz,..]
                        [--time] [--prec] [--rlog auto|on|off]
  python tools/ktrace.py --ladder "1x8192:32 chain legs" --out-dir tr/ --time --prec       # the steps of a bench/ladders.json row
  python tools/ktrace.py --parse tr/*.npz [--out-dir D]                                     # offline: npz -> tables (no GPU, no torch)
  CUTE_DSL_ARCH=sm_100a python tools/ktrace.py --precompile STAGE [--pack t.tgz] (--arms .. | --all) [--twin-only]   # build twins, any GPU
  CUTE_DSL_ARCH=sm_100a python tools/ktrace.py --dry --arms ..                              # flow smoke on a non-B200 GPU (no stamps)
Arm items: see tools/profcommon.py (SPEC, SPEC+lever=value+..., arm.json).  Shape: --shape, else the arm's routed table row.

Twins (tools/trace_parse.py has the buffer layouts):
  clg  RA hybrid arms of the persistent generator: P42_ |= 3 << 67 (CLG 3) and P37_ |= 256 (SLOG) [| 16 (RLOG: <= 64 chains; auto drops
       it above)].  Legs: wake / snapshot / -> MMA1-U / MMA1-U / U2->R / -> MMA4a / MMA4a; clock from SLOG.
  htr  every other arm: TRACE_ 1, P24_ |= 2, P25_ |= 256, P36_ |= 1.  The trace buffer holds <= 384 chunks per CTA (12K tokens per chain).
  RA hybrids of persistent_cph (route:rah_x5rnq1_w3) have neither: the kernel asserts RAH untraced and CLG only exists on persistent.
  The kernel's own asserts decide the rest: --precompile is the gate (an arm whose twin fails to build is reported, not traced).
Per arm, in this order (as the tr1 round): the untraced call eagerly (+ FP64 with --prec), the twin eagerly twice (warm, kept), bitwise
twin == untraced (out and final state), stamps -> <out>/<tag>.npz, then (--time) the untraced call timed as one CUDA graph, 7 x 20 b2b.
Outputs: chain_legs.csv / .md (profiles/chain_legs_tr1.csv columns), legs_<tag>.csv (every leg), ctas_<tag>.csv (per CTA), trace.jsonl.
Cycles -> ns with the in-kernel clock of the same launch (never the telemetry clock)."""
import argparse
import copy
import glob
import json
import os
import pathlib
import re
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trace_parse as TP  # noqa: E402

CLG_BITS = 3 << 67
SLOG, RLOG = 256, 16
ROUNDS, REPS = 7, 20


def tag_of(item):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", item).strip("_")


def family(a, AR):
    """'clg' | 'htr' | None (not traceable) for arm dict a"""
    m = AR.module_of(a)
    p40 = int(a["knobs"].get("p40") or 0)
    rah = (p40 >> 31) & 1 if m == "persistent" else (p40 >> 12) & 1
    if rah:
        return "clg" if m == "persistent" else None
    return "htr"


def twin(spec, AR, rlog=True):
    """the measurement twin of an arm (key or dict) -> (arm dict, family); family None: no twin exists"""
    a = copy.deepcopy(AR.arm(spec))
    fam = family(a, AR)
    kn = a["knobs"]
    if fam == "clg":
        kn["p42"] = int(kn.get("p42") or 0) | CLG_BITS
        kn["p37"] = int(kn.get("p37") or 0) | SLOG | (RLOG if rlog else 0)
    elif fam == "htr":
        kn["trace"] = 1
        kn["p24"] = int(kn.get("p24") or 0) | 2
        kn["p25"] = int(kn.get("p25") or 0) | 256
        kn["p36"] = int(kn.get("p36") or 0) | 1
    a["hy"] = dict(a["hy"], key=f"{a['hy']['key']}|trace")
    return a, fam


def stamps(c, fam, lens, rlog):
    """after the twin's kept call: the raw arrays + meta of its launch"""
    import numpy as np
    F, a = c.F, c.a
    chunks = (max(lens) + 31) // 32
    if fam == "clg":
        k = TP.kconst("persistent")
        tb = F.HY.get("tbuf")
        if tb is None:
            raise RuntimeError("no timer buffer after the twin's call")
        w = tb.detach().cpu().numpy()
        clg = TP.clg_rows(w, k)
        used = [b for b in range(clg.shape[0]) if clg[b].any()]
        nrow = min(k["CLG_MAXC"], chunks + 1)
        meta = dict(F.HY.get("meta", {}).get(a["hy"]["key"]) or {})
        arr = dict(clg=clg[used, :nrow].copy(), clg_ctas=np.array(used, dtype=np.int64), slog=TP.slog_rows(w, k).copy(),
                   chunks=np.array(min(chunks, k["CLG_MAXC"])))
        if rlog and meta.get("nch"):
            n = int(meta["nch"]) * 5 * k["R64_LR"] * 32
            arr["rlog"] = w[k["R64_LOG"]:k["R64_LOG"] + n].reshape(int(meta["nch"]), 5, k["R64_LR"], 32).copy()
        info = dict(nch=meta.get("nch"), nsrv=meta.get("nsrv"), grid=meta.get("grid"), chunks=chunks,
                    clg_chunks_kept=min(chunks, k["CLG_MAXC"]), routed=(F.HY.get("routed") or {}).get(a["hy"]["key"]))
        return arr, info
    k = TP.kconst(AR_module(a))
    tb, tm = F.TRACE.get("buf"), F.TRACE.get("meta")
    if tb is None or tm is None:
        raise RuntimeError("no trace buffer after the twin's call")
    ev, hdr, bases = TP.htr_arrays(tb.detach().cpu().numpy(), int(tm["G"]), k)
    hy = tm.get("hy")
    info = dict(G=int(tm["G"]), npieces=int(tm["npieces"]), max_chunks=int(tm["max_chunks"]), hy=hy, chunks=chunks,
                plan={n: [int(x) for x in t.tolist()] for n, t in (tm.get("plan") or {}).items()})
    return dict(ev=ev, hdr=hdr, bases=bases), info


def AR_module(a):
    from kda_b200 import arms as AR
    return AR.module_of(a)


def timer(torch, S, c, rounds=ROUNDS, reps=REPS):
    """one call captured as one CUDA graph; rounds x reps back-to-back replays -> median us per call"""
    with torch.cuda.stream(S):
        for _ in range(2):
            c()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=S):
        c()
    torch.cuda.synchronize()
    with torch.cuda.stream(S):
        for _ in range(3):
            g.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(rounds):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(S)
        for _ in range(reps):
            g.replay()
        e1.record(S)
        e1.synchronize()
        res.append(e0.elapsed_time(e1) * 1e3 / reps)
    med = statistics.median(res)
    return dict(us=round(med, 3), rounds=[round(x, 3) for x in res], spread=round((max(res) - min(res)) / med, 4)), g


def emitter(path):
    fo = open(path, "a") if path else None

    def emit(r):
        s = json.dumps(r, default=str)
        print(s[:400], flush=True)
        if fo:
            fo.write(s + "\n")
            fo.flush()
    return emit


def tables(recs, out_dir):
    """trace / arm / time records -> chain_legs.csv + .md, legs_<tag>.csv, ctas_<tag>.csv"""
    od = pathlib.Path(out_dir)
    rows = []
    for r in recs:
        s = r["summary"]
        rows.append(TP.leg_row(r["label"], s["kind"], s, r.get("call_us"), r.get("bitwise"), r.get("o_max")))
        TP.write_csv(od / f"legs_{r['tag']}.csv", ["leg", "class", "cycles", "ns"],
                     [[lb, c, round(v, 1), round(v / s["f_ghz"], 1) if s.get("f_ghz") else ""] for lb, c, v in s["legs"]])
        if s["ctas"]:
            ks = list(s["ctas"][0])
            TP.write_csv(od / f"ctas_{r['tag']}.csv", ks, [[("" if x.get(k) is None else (round(x[k], 4) if isinstance(x[k], float) else x[k]))
                                                             for k in ks] for x in s["ctas"]])
    TP.write_csv(od / "chain_legs.csv", TP.LEG_COLS, rows)
    md = TP.md_table(TP.LEG_COLS, rows)
    (od / "chain_legs.md").write_text(md + "\n")
    print(md)
    return rows


def run(a):
    import numpy as np  # noqa: F401
    import torch
    import profcommon as PC
    from kda_b200 import arms as AR
    import kda_b200
    torch.backends.cuda.matmul.allow_tf32 = False
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    mode = "precompile" if a.precompile else ("check" if a.dry else "run")
    jit = PC.setup(torch, mode, (a.cache or "").split(","), a.dry)
    od = pathlib.Path(a.out_dir or (a.precompile or "."))
    od.mkdir(parents=True, exist_ok=True)
    emit = emitter(str(od / ("trace_precompile.jsonl" if a.precompile else "trace.jsonl")))
    emit(dict(kind="env", mode=mode, gpu=torch.cuda.get_device_name(0), dry=a.dry, time=time.strftime("%Y-%m-%d %H:%M:%S")))
    items = []
    if a.ladder:
        lens, H, h0, steps = PC.ladder(a.ladder)
        items = [(sp, f"{lb} {sp.split(':', 1)[-1]}", (lens, H, h0)) for sp, lb in steps]
    for it in [x for x in (a.arms or "").split(",") if x]:
        items.append((it, it, None))
    if a.all:
        items += [(k, k, None) for k in AR.ARMS]
    recs, errs = [], 0
    for item, label, shp in items:
        rec = dict(kind="trace", item=item, label=label, tag=tag_of(item))
        try:
            lab, spec, base = PC.resolve(item)
            shp = shp or (PC.parse_shape(a.shape) if a.shape else PC.shape_of(base if base else item))
            if shp is None:
                raise ValueError("no shape: pass --shape BxT:H")
            lens, H, h0 = shp
            rec.update(shape=PC.shape_name(lens, H, h0), module=AR.module_of(AR.arm(spec)))
            tw, fam = twin(spec, AR, rlog=a.rlog != "off")
            rec["family"] = fam
            if fam is None:
                raise ValueError("no twin: a RA hybrid on persistent_cph (the kernel asserts RAH untraced; CLG exists on persistent only)")
            inp, st0 = PC.inputs(lens, H, h0)
            n0 = len(jit.CACHE_EV)
            ref = None
            if not a.twin_only:
                AR_cur(jit, item)
                c = PC.make(kda_b200, inp, st0, lens, h0, spec)
                c()
                torch.cuda.synchronize()
                ref = (c.out.clone(), PC.final_state(c).clone())
                if a.prec and not a.precompile:
                    import reference as REF
                    rec["prec"] = REF.precision(torch, c.out, PC.final_state(c), REF.truth(torch, inp, st0, lens))
            AR_cur(jit, item + " (twin)")
            use_rlog = fam == "clg" and a.rlog != "off"
            try:
                t = PC.make(kda_b200, inp, st0, lens, h0, tw)
                for _ in range(1 if a.precompile else 2):
                    t()
                torch.cuda.synchronize()
            except ValueError as ex:
                if not (use_rlog and a.rlog == "auto" and "RLOG" in str(ex)):
                    raise
                tw, fam = twin(spec, AR, rlog=False)
                use_rlog = False
                rec["rlog"] = f"off ({ex})"
                t = PC.make(kda_b200, inp, st0, lens, h0, tw)
                for _ in range(1 if a.precompile else 2):
                    t()
                torch.cuda.synchronize()
            rec["kernels"] = [dict(kernel=e["kernel"][-12:], hit=e["hit"], s=e.get("s"), arm=e.get("arm")) for e in jit.CACHE_EV[n0:]]
            rec["twin_knobs"] = {k: v for k, v in tw["knobs"].items() if v not in (0, None, False) and k in ("trace", "p24", "p25", "p36", "p37", "p42")}
            if a.precompile:
                rec["ok"] = True
                emit(rec)
                PC.reset(torch, jit)
                continue
            if ref is not None and not a.dry:                  # dry: the kernels are no-ops, outputs are not comparable
                ts = PC.final_state(t)
                rec["bitwise"] = bool(torch.equal(t.out, ref[0])) and (ts is None or bool(torch.equal(ts, ref[1])))
            arr, info = stamps(t, fam, lens, use_rlog)
            meta = dict(item=item, label=label, shape=rec["shape"], module=rec["module"], family=fam, gpu=torch.cuda.get_device_name(0),
                        dry=a.dry, **{k: v for k, v in info.items() if k != "plan"})
            if fam == "htr":
                meta["plan"] = info.get("plan")
            npz = od / f"{rec['tag']}.npz"
            TP.save_npz(npz, fam, meta, **arr)
            s = TP.summarize_npz(TP.load_npz(npz))
            rec.update(npz=npz.name, info={k: v for k, v in info.items() if k not in ("plan", "hy")}, summary=s,
                       period_cyc=s["period_cyc"], f_ghz=s["f_ghz"], by_class=s["by_class"])
            if not s["legs"]:
                rec["note"] = "no stamps" + (" (dry run: the kernels are no-ops)" if a.dry else "")
            if rec.get("prec"):
                rec["o_max"] = rec["prec"].get("o_max")
            del t
            if a.time and not a.twin_only:
                tm, g = timer(torch, S, c, a.rounds, a.reps)
                rec["time"] = tm
                rec["call_us"] = tm["us"]
                del g
            emit({k: v for k, v in rec.items() if k != "summary"} | dict(summary={k: v for k, v in s.items() if k != "ctas"}))
            recs.append(rec)
        except Exception as ex:  # noqa: BLE001
            errs += 1
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:600]}"
            emit(rec)
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                emit(dict(kind="sticky", item=item))
                return 4
        c = t = None
        PC.reset(torch, jit)
    if a.precompile:
        kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
        out = pathlib.Path(a.pack) if a.pack else pathlib.Path(a.precompile) / "kda_b200_trace_cache.tgz"
        try:
            man = jit.cache_pack(a.precompile, out, kern)
            print(f"TRACE PRECOMPILE {len(items)} items, {len(kern)} kernels -> {out} (arch {man['arch']}); errors {errs}")
        except Exception as ex:  # noqa: BLE001
            print(f"TRACE PRECOMPILE {len(items)} items, {len(kern)} kernels; pack failed: {type(ex).__name__}: {ex}; errors {errs}")
        return 1 if errs else 0
    if recs:
        tables(recs, od)
    print(f"TRACE {len(recs)} traced, {errs} errors -> {od}")
    return 1 if errs else 0


def AR_cur(jit, name):
    jit.CUR["arm"] = name


def parse(paths, out_dir):
    """offline: npz files -> the same tables (call T / bitwise / FP64 from a trace.jsonl next to them when present)"""
    files = sorted({p for x in paths for p in glob.glob(x)})
    side = {}
    for f in files:
        j = pathlib.Path(f).parent / "trace.jsonl"
        if j.exists():
            for line in j.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("npz"):
                    side[r["npz"]] = r
    recs = []
    for f in files:
        d = TP.load_npz(f)
        s = TP.summarize_npz(d)
        r = side.get(pathlib.Path(f).name, {})
        recs.append(dict(tag=pathlib.Path(f).stem, label=d["meta"].get("label") or d["meta"].get("item") or pathlib.Path(f).stem, summary=s,
                         call_us=r.get("call_us"), bitwise=r.get("bitwise"), o_max=r.get("o_max")))
    od = pathlib.Path(out_dir or (pathlib.Path(files[0]).parent if files else "."))
    od.mkdir(parents=True, exist_ok=True)
    tables(recs, od)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="", help="comma list of arm items")
    ap.add_argument("--ladder", default="", help="a bench/ladders.json row id: its steps, its shape, its step labels")
    ap.add_argument("--all", action="store_true", help="every arms.json key at its table shape (with --precompile: the coverage run)")
    ap.add_argument("--shape", default="", help="BxT:H[:h0] for every item (default: the arm's table row)")
    ap.add_argument("--cache", default="", help="comma list of precompiled cache tarballs to install first")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--time", action="store_true", help="time the untraced call (one CUDA graph, rounds x reps b2b)")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--prec", action="store_true", help="FP64 precision of the untraced call (tests/reference.py)")
    ap.add_argument("--rlog", default="auto", choices=("auto", "on", "off"), help="RLOG on clg twins (auto: off when > 64 chains)")
    ap.add_argument("--twin-only", action="store_true", help="build / run the twin only (no untraced call, no bitwise check)")
    ap.add_argument("--dry", action="store_true", help="spoofed B200 on another GPU; CuTe kernels no-ops (flow check; no stamps)")
    ap.add_argument("--precompile", default="", help="STAGE dir: compile the twins (spoofed B200), pack the cache; the coverage gate")
    ap.add_argument("--pack", default="", help="with --precompile: tarball path (default STAGE/kda_b200_trace_cache.tgz)")
    ap.add_argument("--parse", nargs="*", default=None, help="npz files (globs): tables only, no GPU")
    a = ap.parse_args()
    if a.parse is not None:
        return parse(a.parse, a.out_dir)
    if a.precompile:
        os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(pathlib.Path(a.precompile).resolve()))
    if not (a.arms or a.ladder or a.all):
        ap.error("--arms, --ladder or --all")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
