#!/bin/bash
# U3 (12-05/06, ksc/plan/unify/U3_BUILD_NOTES.md; PREREG results/u3/PREREG.md): the reduced B200 regression box of the module switch
#   persistent_cph -> persistent.  NOT run / enqueued by the U3 builder: the user approves any rental.  Rows bench/u3box.json: per row a
#   moved arm's '@cph' alias (the old persistent_cph entry) as denominator vs the arm on persistent + bitwise k8 references, groups
#   R = route B = 1 H48 / H64 / H96 8K (x5rnq1_w3 / x4m_w2 / x2mq1_w2 + k8), D = B > 1 k8dhs mix8k H16, P = PKH (pkh1 mix8k:16 pkh48,
#   pkh3 cp8b:16 pkh40), C = the PH H4 8K control (untouched) and (int, 12-06) the H4 2K / 4K cells routed CP-H -> PH + cpx (back=cp2x):
#   the new route vs the old CP-H route (denominator).  Box phases (deadline-aware, DEADLINE_EPOCH default now + 900 s):
#   (1) smoke: tests/u3_smoke.py --real (imports, call objects of every moved arm + its '@cph' alias, refresh / reuse at H4 2K / 4K of
#       the routed PH + cpx arms and of the CP-H arms bitwise vs a fresh call, e2e/vllm_kda.py's arm resolution) -> /root/fq/out/u3_smoke.log
#   (2) bitwise: tests/xmod.py bitwise bench/u3box.json (eager x2, CUDA graph x3 replays, == denominator or the step's "eq"; the PH + cpx
#       steps of the C rows: eq null, no equality with CP-H)                                          -> u3_bitwise.json / .log
#   (3) time: bench/ablation.py --ladders bench/u3box.json --no-sota --no-prec --vs-den, 9 rounds x 20 replays -> u3_time.jsonl / .log
#   (3b) FP64 of the C rows (PH + cpx vs CP-H: o / s errors vs the FP64 reference, / den), 3 rounds x 10 replays -> u3_prec.jsonl / .log
#   (4) HY lifetime (kda_b200/hylife.py, ksc/plan/unify/HY_LIFETIME.md 3.4): (4a) tests/reuse.py --real with KDA_HY_CACHE=2 (evictions
#       between calls / cells; reused + graph-replay outputs bitwise == fresh) on the HY-using B = 1 cells + the plugin path -> u3_hy_reuse.*;
#       (4b) tests/hy_churn.py --release (120 short-lived call objects, real kernels, default cap 16: memory_allocated / HY bytes / hy_stats
#       flat) + the wrapper's host us per eager call (wrapped / original) -> u3_hy_churn.*; (4c) the control: KDA_HY_CACHE=0, no release
#       (grows) -> u3_hy_ctrl.*
#   Run order (deadline-aware; each later phase is skipped when its time is gone): 1, 2, 4a, 4b, 3, 3b, 4c.
#   Runs from the repo copy U3_REPO (default /root/fq/kda-u3, branch int sources: the cache is checked against them); env /root/vl as
#   e2e20 / axes1 / lk8 (made here if it is missing), so it runs alone or as a phase after another one on the same box.
# $0 modes on the cluster RTX 5090 (spoofed B200; U3_PY = the venv python; run from the repo root):
#   U3_MODE=precompile U3_STAGE=<jit dir> bash e2e/remote_u3.sh   -> stage/kda_b200_u3_cache.tgz (bench/u3box.json cells via tools/precompile.py
#                                                                    --cells=abl + every kernel tests/u3_smoke.py touches)
#   U3_MODE=dry [U3_CACHES=a.tgz] bash e2e/remote_u3.sh            -> the smoke + ablation + HY flow dry (CuTe kernels no-ops; with
#                                                                    U3_CACHES the HY churn installs it and requires 0 compile misses)
set -u
MODE=${U3_MODE:-box}
HY_CELLS=48:8192,64:8192,96:8192,4:8192,4:2048,4:4096          # (4a) B = 1 cells whose arms use HY (WS hybrids, PH, PH + cpx)
HY_PCELLS=48:8192,4:2048,4:4096                                 # (4a) the plugin path (_ours_v3: pack + reuse + graph)
if [ "$MODE" = precompile ]; then
    PY=${U3_PY:-python}
    ST=${U3_STAGE:?U3_STAGE}
    mkdir -p stage "$ST"
    export CUTE_DSL_ARCH=sm_100a PYTHONUNBUFFERED=1 FLASHINFER_WORKSPACE_BASE=$ST
    $PY -u tests/u3_smoke.py --precompile stage/kda_b200_u3_smoke.tgz || echo "smoke (dry) rc $? (kernels still packed)"
    $PY -u tools/precompile.py "$ST" stage/kda_b200_u3_cache.tgz --cells=abl --ladders=bench/u3box.json
    exit $?
fi
if [ "$MODE" = dry ]; then
    PY=${U3_PY:-python}
    export CUTE_DSL_ARCH=sm_100a PYTHONUNBUFFERED=1
    $PY -u tests/u3_smoke.py
    $PY -u bench/ablation.py --dry --ladders bench/u3box.json --no-sota --no-prec --vs-den --rounds 2 --reps 2
    rc=$?
    $PY -u bench/ablation.py --dry --prec-dry --ladders bench/u3box.json --rows "u3 C H4 2K,u3 C H4 4K" --no-sota --vs-den --rounds 2 --reps 2
    rc=$(( rc | $? ))
    DC=${U3_CACHES:-}
    KDA_HY_CACHE=2 $PY -u tests/reuse.py ${DC:+--cache $DC} --cells "$HY_CELLS" --plugin-cells "$HY_PCELLS" || rc=$(( rc | 2 ))
    $PY -u tests/hy_churn.py --dry --release ${DC:+--cache $DC} --steps 60 --overhead 20 || rc=$(( rc | 4 ))
    KDA_HY_CACHE=0 $PY -u tests/hy_churn.py --dry ${DC:+--cache $DC} --steps 60 --overhead 0 || echo "(control: growth expected, rc ignored)"
    exit $rc
fi
K=${U3_REPO:-/root/fq/kda-u3}
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 900 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] u3: $* #####"; }
trap 'cd "$OUT" && tar czf u3_out.tgz u3_* 2>/dev/null; ls -la "$OUT" | tail -12; echo "U3 DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
# U3_ONLY="2 4a 4b ..." runs only those phases after smoke (1 always runs); unset = every phase (vast boxes < $1 split the box)
# U3_GATE_4A / U3_KEEP_4A / U3_GATE_4B / U3_KEEP_4B / U3_CHURN_STEPS: phase-4 time gates (defaults = the full Verda box)
want() { [ -z "${U3_ONLY:-}" ] || [[ " $U3_ONLY " == *" $1 "* ]]; }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/u3_smi.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
PYV=/root/vl/bin/python
if ! $PYV -c "import torch, flashinfer, cutlass" >/dev/null 2>&1; then
    phase "0 env /root/vl (as e2e20 / axes1 / lk8: vllm 0.33.0 + the kda_b200 pins)"
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/u3_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/u3_pip.log" 2>&1
fi
$PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/u3_env.txt"
# own flashinfer JIT dir and DSL cache (cache_install stamps each module dir's meta.json with its sources)
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache_u3 PYTHONUNBUFFERED=1 FLASHINFER_WORKSPACE_BASE=/root/fiws_u3
mkdir -p /root/fiws_u3
cd "$K" || exit 1
for k in KDA_BRULE KDA_BRULE_MR KDA_PKH KDA_PKH_HYB; do unset $k; done      # the package defaults (the router's env switches unset)
CACHES=${U3_CACHES:-stage/kda_b200_u3_cache.tgz}     # packed last in U3_MODE=precompile: every object of the stage (smoke + rows)
phase "1 smoke (imports, call objects, CPHCall.refresh / reuse, plugin arm resolution)"
timeout $(( $(left) - 30 )) $PYV -u tests/u3_smoke.py --real --cache "$CACHES" > "$OUT/u3_smoke.log" 2>&1
echo "smoke rc $?"; grep -E "^(PASS|FAIL)|U3 SMOKE" "$OUT/u3_smoke.log" | tail -60
if want 2 && [ "$(left)" -gt 120 ]; then
    phase "2 bitwise (eager x2, graph x3, == denominator)"
    timeout $(( $(left) - 30 )) $PYV -u tests/xmod.py bitwise bench/u3box.json "$OUT/u3_bitwise.json" --cache="$CACHES" > "$OUT/u3_bitwise.log" 2>&1
    echo "bitwise rc $?"; grep -v "cute_dsl_core\|^cache" "$OUT/u3_bitwise.log" | tail -40
else
    echo "deadline / U3_ONLY: skip bitwise"
fi
if want 4a && [ "$(left)" -gt ${U3_GATE_4A:-240} ]; then
    phase "4a HY: tests/reuse.py --real with KDA_HY_CACHE=2 (reused / graph outputs bitwise == fresh after evictions)"
    KDA_HY_CACHE=2 timeout $(( $(left) - ${U3_KEEP_4A:-150} )) $PYV -u tests/reuse.py --real --cache "$CACHES" --cells "$HY_CELLS" --plugin-cells "$HY_PCELLS" \
        --out "$OUT/u3_hy_reuse.json" > "$OUT/u3_hy_reuse.log" 2>&1
    echo "hy reuse rc $?"; grep -E "^FAIL|REUSE" "$OUT/u3_hy_reuse.log" | tail -12
else
    echo "deadline / U3_ONLY: skip HY reuse (4a)"
fi
if want 4b && [ "$(left)" -gt ${U3_GATE_4B:-180} ]; then
    phase "4b HY: churn with release (default cap) + wrapper host us per eager call"
    timeout $(( $(left) - ${U3_KEEP_4B:-120} )) $PYV -u tests/hy_churn.py --release --steps ${U3_CHURN_STEPS:-120} --cache "$CACHES" --deadline $(( END - ${U3_KEEP_4B:-120} - 30 )) \
        --out "$OUT/u3_hy_churn.jsonl" > "$OUT/u3_hy_churn.log" 2>&1
    echo "hy churn rc $?"; grep -E '"kind": "(rec|overhead)"|HY CHURN|Error' "$OUT/u3_hy_churn.log" | cut -c1-260 | tail -20
else
    echo "deadline / U3_ONLY: skip HY churn (4b)"
fi
if want 3 && [ "$(left)" -gt 120 ]; then
    phase "3 time (9 rounds x 20 replays, --vs-den)"
    timeout $(( $(left) - 30 )) $PYV -u bench/ablation.py --ladders bench/u3box.json --no-sota --no-prec --vs-den \
        --rounds 9 --reps 20 --cache "$CACHES" --deadline $(( END - 60 )) --out "$OUT/u3_time.jsonl" > "$OUT/u3_time.log" 2>&1
    echo "time rc $?"; grep -E "^\| |^## |ROW |Error|error" "$OUT/u3_time.log" | grep -v "cute_dsl_core" | head -80
else
    echo "deadline / U3_ONLY: skip time"
fi
if want 3b && [ "$(left)" -gt 90 ]; then
    phase "3b FP64 of the C rows (PH + cpx vs CP-H at H4 2K / 4K)"
    timeout $(( $(left) - 20 )) $PYV -u bench/ablation.py --ladders bench/u3box.json --rows "u3 C H4 2K,u3 C H4 4K" --no-sota --vs-den \
        --rounds 3 --reps 10 --cache "$CACHES" --deadline $(( END - 30 )) --out "$OUT/u3_prec.jsonl" > "$OUT/u3_prec.log" 2>&1
    echo "prec rc $?"; grep -E "^\| |^## |ROW |Error|error" "$OUT/u3_prec.log" | grep -v "cute_dsl_core" | head -30
else
    echo "deadline / U3_ONLY: skip FP64 (3b)"
fi
if want 4c && [ "$(left)" -gt 45 ]; then
    phase "4c HY control: churn with KDA_HY_CACHE=0, no release (expected to grow)"
    KDA_HY_CACHE=0 timeout $(( $(left) - 10 )) $PYV -u tests/hy_churn.py --steps 120 --overhead 0 --cache "$CACHES" --deadline $(( END - 20 )) \
        --out "$OUT/u3_hy_ctrl.jsonl" > "$OUT/u3_hy_ctrl.log" 2>&1
    echo "hy control rc $? (growth expected)"; grep -E "HY CHURN" "$OUT/u3_hy_ctrl.log" | cut -c1-260
else
    echo "deadline / U3_ONLY: skip HY control (4c)"
fi
