#!/bin/bash
# phc (U2b-C, 12-05): why the persistent PH world carries ~6 us more fixed cost than the persistent_cph CP-H world at H4, B = 1
#   (ksc/plan/unify/U2B_C.md; PREREG results/phc/PREREG_PHC.md).  Rows / cells: bench/phc.json.  Box phase (default):
#   (i)  prof: per arm of bench/phc.json "prof" (H4 2K / 4K: CP-H N4 / N6, PH k8 N4 knob steps, PH N3u / N5u / N6u), one eager call
#        and 20 graph replays under torch.profiler (CUDA activity: every graph node's device time, node-to-node gaps, span), plus the
#        full / pass (c.main) / back-end (c.correct) graphs timed in the same rotated rounds -> /root/fq/out/phc_prof.jsonl
#   (ii) ablation: bench/phc.json rows (PH k8 N4 + XH + DEDUP + TF32 + LS / ramp, N3u / N5u, the RA+lz twin; 4K: N4 / N5u / N6u vs
#        CP-H N4 / N6), 9 rounds x 20 replays, FP64 vs the reference + --vs-den -> /root/fq/out/phc_A.jsonl
#   Both through the embedded phc_tool.py (bench/specs.py + host fields xh= / order= / ramp= / back=, and P43_ synced with the N lever
#   on ph arms; no kernel bits).  Deadline-aware (DEADLINE_EPOCH, default now + 360 s), own JIT dir (/root/fiws_phc) and DSL cache;
#   runs from the repo copy PHC_REPO (default /root/fq/kda-phc, e2e-kda sources: the cache is checked against them); env /root/vl as
#   e2e20 / axes1 / lk8 (made here if it is missing), so it runs alone or as a phase after another one on the same box.
# PHC_ROWS (default bench/phc.json) = the rows / prof file, PHC_TAG (default phc) = the output prefix (/root/fq/out/<tag>_*);
# e2e/remote_phc2.sh = this script with bench/phc2.json / phc2 (U2b candidate c: the back= field, kda_b200/ph_cp2.py).
# $0 modes on the cluster RTX 5090 (spoofed B200; PHC_PY = the venv python, run from anywhere):
#   PHC_MODE=precompile PHC_STAGE=<jit dir> bash e2e/remote_phc.sh     -> stage/kda_b200_phc_cache.tgz (tools/precompile.py --cells=abl)
#   PHC_MODE=dry bash e2e/remote_phc.sh                                -> the same prof + ablation flow, CuTe kernels no-ops, raw back
#                                                                         ends real; the cache installed into a fresh JIT dir (misses = 0)
set -u
MODE=${PHC_MODE:-box}
TOOL_DIR=$(mktemp -d /tmp/phc_tool.XXXXXX)
cat > "$TOOL_DIR/phc_tool.py" <<'PHC_TOOL_PY'
"""phc (U2b-C, ksc/plan/unify/U2B_C.md): PH vs CP-H at H4, B = 1.  Run from the repo root.
  phc_tool.py run <script.py> [args]    run a repo script (bench/ablation.py, tools/precompile.py) with the phc spec grammar installed
  phc_tool.py prof --out f.jsonl [--cache a.tgz] [--dry] [--rounds 9 --reps 20 --replays 20 --deadline EPOCH]
      per arm of bench/phc.json "prof": (1) one eager call under torch.profiler (CUDA activity): every device op and its duration;
      (2) three CUDA graphs per arm -- full call, pass (c.main) and back end (c.correct) -- timed in the same rotated rounds
      (REPS back-to-back replays between two events, median over rounds; the arms of a cell share the rounds);
      (3) the full graph replayed REPLAYS times under torch.profiler: per graph node its device duration, the node-to-node gaps and
      the span of one replay; (4) host plan facts (hybrid plan meta, back-end plan).
phc spec grammar = bench/specs.py + host fields that levers.json has no lever for (no kernel bits):
  xh=0|1  PH X image          order=il|ls  PH tile order      ramp=k  hy ramp (server single-chunk units, first k windows)
  back=cp2|cp2m  PH back end: cp_compose2 on the PH layout + a correction-only fused3x (kda_b200/ph_cp2.py; flags from the compose
                 program | a memset node); default the fused3 back end
  back=cp2x|cp2x2|cp2x4  the same compose + the TMA correction cpx_s1x1 | s2x1 | s4x2 (csrc/cpx_corr.cu, CORR_KERNEL.md)
  on cp arms (CORR_KERNEL.md section 6): back=cp2x|cp2x2 on cp2SJ = corr.Cp2xCorr (cp2x_s1x1 | s2x1: cpx rows with the in-kernel X_1
                 image + the X_end slabs, one launch); back=sfx|sfx2 on sf arms = sf_cpx.SFBackX (cp_compose2 on the SF layout + cpx s1x1 | s2x1)
Rows / prof cells: $PHC_ROWS (default bench/phc.json).
and the N field lever on a ph arm also sets P43_ = N (the PH-map piece count the kernel reads)."""
import copy
import json
import os
import pathlib
import runpy
import statistics
import sys
import tempfile
import time

ROOT = pathlib.Path.cwd()
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "tests"), str(ROOT)]
EXTRA = ("xh", "order", "ramp", "back")
ROWS = os.environ.get("PHC_ROWS", "bench/phc.json")


def install_grammar():
    import specs as SPECS
    orig = SPECS.resolve
    if getattr(orig, "_phc", False):
        return SPECS

    def resolve(spec):
        if not isinstance(spec, str) or "|" not in spec:
            return orig(spec)
        from kda_b200 import arms as AR
        base, rest = spec.split("|", 1)
        keep, ext = [], {}
        for kv in rest.split(","):
            k, v = kv.split("=", 1)
            (ext.__setitem__(k.strip(), v.strip()) if k.strip() in EXTRA else keep.append(kv))
        a = copy.deepcopy(AR.arm(orig(base + "|" + ",".join(keep)) if keep else base))
        if a["world"] == "ph":
            a["knobs"]["p43"] = int(a["N"])
        if "xh" in ext:
            a["xh"] = bool(int(ext["xh"]))
        if "order" in ext:
            assert ext["order"] in ("il", "ls"), ext
            a["order"] = ext["order"]
        if "ramp" in ext:
            a["hy"]["ramp"] = int(ext["ramp"])
        if "back" in ext:
            if a["world"] == "cp" and a.get("corr") == "r5a":      # sf arms: back=sfx|sfx2 -> the back dict gains cpx (kda_b200/sf_cpx.py)
                assert ext["back"] in ("sfx", "sfx2"), ext
                a["back"] = dict(a["back"], cpx={"sfx": "s1x1", "sfx2": "s2x1"}[ext["back"]])
            elif a["world"] == "cp":                                 # cp2SJ arms: back=cp2x|cp2x2 (corr.Cp2xCorr)
                assert ext["back"] in ("cp2x", "cp2x2"), ext
                a["back"] = ext["back"]
            else:
                assert ext["back"] in ("cp2", "cp2m", "cp2x", "cp2x2", "cp2x4"), ext
                a["back"] = ext["back"]
        if ext:
            tag = ",".join(f"{k}={v}" for k, v in sorted(ext.items()))
            a["hy"]["key"] = f"{a['hy']['key']}|{tag}"
            a["name"] = f"{a.get('name', '')}|{tag}"
        return a
    resolve._phc = True
    SPECS.resolve = resolve
    return SPECS


def short(name):
    n = name.split("(")[0].split("<")[0].strip()
    return n.replace("void ", "")[-48:] or name[:48]


def device_ops(fn, n):
    """fn() n times under torch.profiler (CUDA activity) -> [(name, ts us, dur us)] in device order"""
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    f.close()
    prof.export_chrome_trace(f.name)
    ev = json.load(open(f.name))["traceEvents"]
    os.unlink(f.name)
    ops = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
    return [(short(e["name"]), float(e["ts"]), float(e["dur"])) for e in ops]


def per_replay(ops, n):
    """ops of n graph replays -> per node: name, median duration; median gap before each node; median span / period"""
    if not ops or len(ops) % n:
        return dict(error=f"{len(ops)} device ops for {n} replays", names=[o[0] for o in ops[:12]])
    m = len(ops) // n
    reps = [ops[i * m:(i + 1) * m] for i in range(n)]
    if any([o[0] for o in r] != [o[0] for o in reps[0]] for r in reps):
        return dict(error="node names differ between replays", names=[o[0] for o in reps[0]])
    med = statistics.median
    nodes = [dict(name=reps[0][j][0], dur=round(med(r[j][2] for r in reps), 2),
                  gap=None if j == 0 else round(med(r[j][1] - (r[j - 1][1] + r[j - 1][2]) for r in reps), 2)) for j in range(m)]
    span = med(r[-1][1] + r[-1][2] - r[0][1] for r in reps)
    period = med(reps[i + 1][0][1] - reps[i][0][1] for i in range(n - 1)) if n > 1 else None
    return dict(nodes=nodes, span=round(span, 2), period=None if period is None else round(period, 2), busy=round(sum(x["dur"] for x in nodes), 2))


def prof(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--cells", default=None, help="comma list of prof cell ids (default all)")
    a = ap.parse_args(argv)
    import torch
    SPECS = install_grammar()
    import ablation as ABL
    ABL.ROUNDS, ABL.REPS = a.rounds, a.reps
    from kda_b200 import arms as AR, jit
    import kda_b200
    import inputs as IN
    torch.backends.cuda.matmul.allow_tf32 = False
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    jit.install()
    for t in a.cache.split(","):
        if t:
            print(json.dumps(jit.cache_install(t))[:300], flush=True)
    if a.dry:
        jit.spoof_b200()
    jit.install_hook("check" if a.dry else "run")
    clock = ABL.Clock()
    cells = json.loads((ROOT / ROWS).read_text())["prof"]
    want = a.cells.split(",") if a.cells else None
    fo = open(a.out, "w")
    for cell in cells:
        if want and cell["cell"] not in want:
            continue
        if a.deadline and time.time() > a.deadline:
            print(json.dumps(dict(cell=cell["cell"], skipped="deadline")), flush=True)
            continue
        T, H = cell["T"], cell["H"]
        inp, st0 = IN.make_batch([T], H, "random")
        recs, graphs = {}, []
        for spec in cell["specs"]:
            rec = dict(kind="phc_prof", cell=cell["cell"], H=H, T=T, spec=spec)
            try:
                n0 = len(jit.CACHE_EV)
                arm = SPECS.resolve(spec)
                c = kda_b200.make_call(*inp[:7], st0, spec=arm, cu_seqlens=[T], h0=True)
                c()
                torch.cuda.synchronize()
                rec["compiled"] = sum(not e["hit"] for e in jit.CACHE_EV[n0:])
                c()
                torch.cuda.synchronize()
                rec["eager_ops"] = [(nm, round(du, 2)) for nm, _, du in device_ops(c, 1)]
                F, A = c.F, AR.arm(arm)
                meta = (F.HY.get("meta") or {}).get(A["hy"]["key"]) or {}
                rec["hy"] = {k: meta.get(k) for k in ("nch", "nsrv", "wr", "f", "served", "total", "units", "srv_max", "warm", "ramp",
                                                      "dedup_pairs", "dedup", "grid")}
                rec["routed"] = {str(k): v for k, v in (F.HY.get("routed") or {}).items()}
                if A["world"] == "ph" and getattr(c, "b2", None) is not None:
                    rec["back"] = c.b2.info()
                elif A["world"] == "ph":
                    pl = c.c.plan3(c.H, c.T, c.N, c.pa)
                    rec["back"] = dict(kernel=c.c.k3, Pf=pl["Pf"], n_comp=pl["n_comp"], tiles=pl["tiles"], n_sm=c.c.n_sm,
                                       resident3=c.c.resident3)
                elif A["world"] == "cph":
                    rec["back"] = c.r.info()
                elif A["world"] == "cp" and getattr(c, "cx", None) is not None:      # cp2x
                    rec["back"] = c.corr.info(c.cx)
                elif A["world"] == "cp" and hasattr(c.corr, "prog"):                 # sfx
                    rec["back"] = c.corr.info()
                gf = ABL.capture(c, S)
                gp = ABL.capture(c.main, S)
                gb = ABL.capture(c.correct, S)
                rec["graph_full"] = per_replay(device_ops(gf.replay, a.replays), a.replays)
                rec["graph_pass"] = per_replay(device_ops(gp.replay, a.replays), a.replays)
                rec["graph_back"] = per_replay(device_ops(gb.replay, a.replays), a.replays)
                graphs += [(f"{spec}#full", gf), (f"{spec}#pass", gp), (f"{spec}#back", gb)]
                recs[spec] = (rec, c)
            except Exception as ex:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                rec["error"] = f"{type(ex).__name__}: {ex}"[:300]
                recs[spec] = (rec, None)
        res = ABL.rounds(graphs, S, clock) if graphs else {}
        for spec, (rec, _) in recs.items():
            for part in ("full", "pass", "back"):
                r = res.get(f"{spec}#{part}")
                if r:
                    rec[f"t_{part}"] = round(r[0], 3)
                    rec[f"t_{part}_rounds"] = [round(x, 3) for x in r[1]]
                    rec["ghz"] = r[2]
            if rec.get("t_full") and rec.get("t_pass"):
                rec["t_back_in_call"] = round(rec["t_full"] - rec["t_pass"], 3)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            gfn = rec.get("graph_full", {})
            print(f"PROF {cell['cell']} {spec}: full {rec.get('t_full')} pass {rec.get('t_pass')} back {rec.get('t_back')} "
                  f"(in-call {rec.get('t_back_in_call')}) | graph nodes "
                  + " ".join(f"{x['name'][-22:]}:{x['dur']}" + (f"(+{x['gap']})" if x.get("gap") is not None else "")
                             for x in gfn.get("nodes", [])) + (f" span {gfn.get('span')}" if gfn.get("span") else f" {gfn.get('error', '')}")
                  + (f" ERROR {rec['error']}" if rec.get("error") else ""), flush=True)
        del graphs, recs
        torch.cuda.synchronize()
        for Fm in jit.loaded_forks():
            AR.reset_row(Fm)
        torch.cuda.empty_cache()
    fo.close()


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "prof"):
        sys.exit(__doc__)
    if sys.argv[1] == "prof":
        return prof(sys.argv[2:])
    install_grammar()
    script = sys.argv[2]
    sys.argv = [script] + sys.argv[3:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
PHC_TOOL_PY
TOOL="$TOOL_DIR/phc_tool.py"
CACHES=${PHC_CACHES:-stage/kda_b200_phc_cache.tgz}
ROWS=${PHC_ROWS:-bench/phc.json}
TAG=${PHC_TAG:-phc}
export PHC_ROWS=$ROWS

if [ "$MODE" != box ]; then
    K=$(cd "$(dirname "$0")/.." && pwd)
    PYL=${PHC_PY:-python}
    export CUTE_DSL_ARCH=sm_100a PYTHONUNBUFFERED=1
    cd "$K" || exit 1
    if [ "$MODE" = precompile ]; then
        ST=${PHC_STAGE:?PHC_STAGE = a JIT stage dir}
        mkdir -p "$ST"
        $PYL "$TOOL" run tools/precompile.py "$ST" "$K/$CACHES" --cells=abl --ladders=$ROWS 2>&1 | grep -v "^USDT\|Persisted"
        exit "${PIPESTATUS[0]}"
    fi
    [ "$MODE" = dry ] || { echo "PHC_MODE: box | precompile | dry"; exit 2; }
    WS=$(mktemp -d /tmp/phc_ws.XXXXXX)
    export FLASHINFER_WORKSPACE_BASE=$WS CUTE_DSL_CACHE_DIR=$WS/dsl
    OUTL=${PHC_OUT:-$WS}
    $PYL "$TOOL" prof --dry --cache "$CACHES" --out "$OUTL/${TAG}_prof_dry.jsonl" --rounds 3 --reps 10 --replays 5 2>&1 | grep -E "^PROF|rror|cache"
    $PYL "$TOOL" run bench/ablation.py --dry --ladders $ROWS --no-sota --no-prec --vs-den --rounds 2 --reps 3 --cache "$CACHES" \
        --out "$OUTL/${TAG}_A_dry.jsonl" 2>&1 | grep -E "^## |ROW|rror"
    $PYL -c "import json, sys; r = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')] + [json.loads(l) for l in open(sys.argv[2])]; \
print('PHC DRY $TAG', len(r), 'records, errors', sum(1 for x in r if x.get('error')), ', compile misses', sum(x.get('compiled') or 0 for x in r))" \
        "$OUTL/${TAG}_prof_dry.jsonl" "$OUTL/${TAG}_A_dry.jsonl"
    exit 0
fi

# ---------------------------------------------------------------------------------------------------------------- box phase
K=${PHC_REPO:-/root/fq/kda-phc}
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 360 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] $TAG: $* #####"; }
trap 'cd "$OUT" && tar czf ${TAG}_out.tgz ${TAG}_* 2>/dev/null; ls -la "$OUT" | tail -12; echo "PHC DONE $TAG"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/${TAG}_smi.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
if [ "${PHC_NONINJA:-0}" = 1 ]; then          # drop PATH dirs that hold ninja (vast images: it flips vLLM's MoE backend; no JIT build here)
    PATH=$(printf '%s' "$PATH" | tr ':' '\n' | while read -r d; do [ -n "$d" ] && [ ! -x "$d/ninja" ] && echo "$d"; done | paste -sd: -)
    export PATH
    echo "PATH without ninja dirs: $PATH (ninja: $(command -v ninja || echo none))"
fi
PYV=/root/vl/bin/python
if ! $PYV -c "import torch, flashinfer, cutlass" >/dev/null 2>&1; then
    phase "0 env /root/vl (as e2e20 / axes1 / lk8: vllm 0.33.0 + the kda_b200 pins)"
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/${TAG}_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/${TAG}_pip.log" 2>&1
fi
$PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/${TAG}_env.txt"
# own flashinfer JIT dir and DSL cache: cache_install stamps each module dir's meta.json with its sources, so another phase's sources
# (gdn-port / lk8) in the same dir would force rebuilds
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache_phc PYTHONUNBUFFERED=1 FLASHINFER_WORKSPACE_BASE=/root/fiws_phc
mkdir -p /root/fiws_phc
cd "$K" || exit 1
cp "$TOOL" "$OUT/${TAG}_tool.py"
# (i) the cause first: per-kernel device times (eager + graph replays) and the full / pass / back graphs of every prof arm
if [ "$(left)" -ge 90 ]; then
    phase "(i) prof: per-kernel device times, full / pass / back graphs"
    timeout $(( $(left) - 40 )) $PYV -u "$TOOL" prof --cache "$CACHES" --rounds 9 --reps 20 --replays 20 --deadline $(( END - 60 )) \
        --out "$OUT/${TAG}_prof.jsonl" > "$OUT/${TAG}_prof.log" 2>&1
    echo "prof rc $?"
    grep -E "^PROF|Error|error" "$OUT/${TAG}_prof.log" | grep -v "cute_dsl_core" | head -40
else
    echo "deadline: skip prof"
fi
# (ii) the knob ladder, same rounds, FP64 + --vs-den
if [ "$(left)" -ge 75 ]; then
    phase "(ii) ablation rows ($ROWS)"
    timeout $(( $(left) - 20 )) $PYV -u "$TOOL" run bench/ablation.py --ladders $ROWS --no-sota --vs-den --rounds 9 --reps 20 \
        --cache "$CACHES" --deadline $(( END - 45 )) --out "$OUT/${TAG}_A.jsonl" > "$OUT/${TAG}_A.log" 2>&1
    echo "ablation rc $?"
    grep -E "^\| |^## |ROW |Error|error" "$OUT/${TAG}_A.log" | grep -v "cute_dsl_core" | head -40
else
    echo "deadline: skip ablation"
fi
