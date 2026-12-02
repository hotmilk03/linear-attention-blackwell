#!/bin/bash
# End-to-end check on a rented B200 (rentq / Verda session.sh or vast compat). Layout on the box: /root/fq/kda-b200, outputs in /root/fq/out.
#   A: time + output digest of all routed cells (bench/run.py --no-prec), smallest first;
#   B (PREC=1, default): the same with FP64 precision and prec_match against the scoreboard runs (bench/reference_prec.json), until the deadline;
#   S (SOTA=1, default; SOTA_CELLS=H1:65536,.. limits the cells): TIRx install, each cell's best SOTA (bench/sota_run.py, then --k32), and the same-box ratio table.
#   L (ABL=1, default off; ABL_ROWS=1x8192:8,.. limits the rows): the ablation ladders (bench/ablation.py) with kda-b200/stage/kda_b200_abl_cache.tgz
#     (tools/precompile.py --cells=abl) installed too; tirx rows' SOTA from a --sota-only run in the TIRx env (when S installed it), k32 rows' from S2.
#   T (TRACE=1, default off): in-kernel trace (tools/ktrace.py) of TRACE_ARMS=a,b,.. (default: the ladder TRACE_LADDER, "1x8192:32 chain legs"),
#     TRACE_SHAPE=1x8192:32 optional; twins from kda-b200/stage/kda_b200_trace_cache.tgz when present (tools/ktrace.py --precompile), else
#     compiled on the box; outputs in e2e_trace.tgz.
#   N (NCU=1, default off): ncu (tools/ncu.py profile, one profiled call per arm) of NCU_ARMS (default: the ladder NCU_LADDER, same default);
#     NCU_BIN=/usr/local/cuda/bin/ncu; needs a box that exposes the counters; outputs in e2e_ncu.tgz.
# Precompiled CuTe cache expected at kda-b200/stage/kda_b200_cache.tgz (tools/precompile.py on any GPU with CUTE_DSL_ARCH=sm_100a).
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1500 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
grp_timeout() {   # grp_timeout <sec> <logfile> cmd...: own process group, kill -9 of the group on expiry
    local t=$1 log=$2; shift 2
    setsid "$@" > "$log" 2>&1 &
    local p=$! i=0
    while kill -0 $p 2>/dev/null; do
        sleep 1; i=$(( i + 1 ))
        if [ $i -ge $t ]; then echo "   !! watchdog ${t}s: kill -9 group $p ($(basename "$log"))"; kill -9 -- -$p 2>/dev/null; break; fi
    done
    wait $p; return $?
}
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* sv_* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -8; }
trap 'pack; echo "REMOTE DONE"' EXIT
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,clocks.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/fib"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYF=/root/fib/bin/python
envok() {
    [ -x $PYF ] && $PYF - <<'PYEOF' 2>/dev/null
import sys, importlib.metadata as m
import torch
want = {"flashinfer-python": "0.7.2.post1", "nvidia-cudnn-frontend": "1.32.0", "nvidia-cutlass-dsl": "4.8.1", "apache-tvm-ffi": "0.1.15.post1"}
ok = torch.__version__.startswith("2.9.1") and "cu130" in torch.__version__ and all(m.version(k) == v for k, v in want.items())
sys.exit(0 if ok else 1)
PYEOF
}
if envok; then
    echo "   /root/fib has the pins"
else
    [ -x $PYF ] || timeout 300 uv venv /root/fib --python 3.11 --python-preference only-managed >/dev/null 2>&1 \
        || timeout 300 uv venv /root/fib --python 3.11 >/dev/null 2>&1
    timeout 900 uv pip install --python $PYF -q "torch==2.9.1+cu130" numpy --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match > "$OUT/sv_pip.log" 2>&1
    timeout 900 uv pip install --python $PYF -q flashinfer-python==0.7.2.post1 nvidia-cudnn-frontend==1.32.0 "nvidia-cutlass-dsl[cu13]==4.8.1" \
        "cuda-python>=13,<14" "apache-tvm-ffi==0.1.15.post1" ninja einops setuptools wheel filelock >> "$OUT/sv_pip.log" 2>&1
    envok || { echo "FATAL: env check after install"; tail -5 "$OUT/sv_pip.log"; exit 1; }
fi
CU13LIB=$($PYF -c "import site,glob; print(':'.join(glob.glob(site.getsitepackages()[0]+'/nvidia/cu13/lib')))")
export PATH=/root/fib/bin:$PATH          # ninja for FlashInfer JIT builds (CAKE compiles its modules on first use)
export FI_NVRTC13=1 LD_LIBRARY_PATH=$CU13LIB:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache
K=/root/fq/kda-b200; C=$K/stage/kda_b200_cache.tgz
cd $K
phase "A time + digest, all cells (no precision)"
grp_timeout $(( $(left) > 500 ? 420 : $(left) / 2 )) "$OUT/e2e_time.log" $PYF -u bench/run.py --cache $C --order cost ${CELLS:+--cells $CELLS} --no-prec --out "$OUT/e2e_time.jsonl" --deadline $(( END - 300 ))
tail -3 "$OUT/e2e_time.log"
if [ "${PREC:-1}" = 1 ]; then
    BEND=$(( END - 120 )); [ "${SOTA:-1}" = 1 ] && BEND=$(( $(date +%s) + $(left) / 3 ))       # with SOTA: B gets a third of what is left
    phase "B FP64 precision + prec_match, smallest first, until $(date -u -d @$BEND +%H:%M:%S)"
    grp_timeout $(( BEND - $(date +%s) + 80 )) "$OUT/e2e_prec.log" $PYF -u bench/run.py --cache $C --order cost --out "$OUT/e2e_prec.jsonl" --deadline $BEND
fi
if [ "${SOTA:-1}" = 1 ] && [ "$(left)" -gt 240 ]; then
    phase "S0 TIRx install (sota/install_tirx.sh)"
    ( export PY=$PYF TIRX_HOME=/root/tirx; source $K/sota/install_tirx.sh && tirx_install ) > "$OUT/e2e_tirx_install.log" 2>&1
    tail -2 "$OUT/e2e_tirx_install.log"
    if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1; then        # FlashInfer JIT (CAKE) needs a host C++ compiler
        [ "$(id -u)" = 0 ] && timeout 300 apt-get install -y -qq g++ >/dev/null 2>&1 && echo "   installed g++"
    fi
    echo "   ninja: $(command -v ninja || echo missing); c++: $(command -v c++ || command -v g++ || echo missing); nvcc: $(command -v nvcc || echo missing)"
    phase "S1 best SOTA per cell"
    nvcc --version 2>/dev/null | tail -1
    grp_timeout $(( $(left) - 100 )) "$OUT/e2e_sota.log" $PYF -u bench/sota_run.py --order cost --skip tirx ${SOTA_CELLS:+--cells $SOTA_CELLS} --out "$OUT/e2e_sota.jsonl" --deadline $(( END - 220 ))
    ( export PY=$PYF TIRX_HOME=/root/tirx; source $K/sota/install_tirx.sh; tirx_env       # TIRx's CUDA_PATH / JIT dir only for TIRx
      grp_timeout $(( $(left) - 100 )) "$OUT/e2e_sota_tirx.log" $PYF -u bench/sota_run.py --order cost --only tirx ${SOTA_CELLS:+--cells $SOTA_CELLS} --out "$OUT/e2e_sota_tirx.jsonl" --deadline $(( END - 160 )) )
    phase "S2 k32 SOTA arms"
    grp_timeout $(( $(left) - 60 )) "$OUT/e2e_sota_k32.log" $PYF -u bench/sota_run.py --k32 --order cost ${SOTA_CELLS:+--cells $SOTA_CELLS} --no-prec --out "$OUT/e2e_sota_k32.jsonl" --deadline $(( END - 75 ))
    $PYF bench/sota_run.py --ratio "$OUT/e2e_time.jsonl" "$OUT/e2e_sota.jsonl" "$OUT/e2e_sota_tirx.jsonl" "$OUT/e2e_sota_k32.jsonl" > "$OUT/e2e_ratio.txt" 2>&1
    cat "$OUT/e2e_ratio.txt"
fi
if [ "${ABL:-0}" = 1 ] && [ "$(left)" -gt 120 ]; then
    CA=$K/stage/kda_b200_abl_cache.tgz
    [ -f $CA ] || echo "   !! no $CA: the ladder arms outside the routed cells compile on first use"
    if [ -d /root/tirx ]; then
        phase "L0 tirx SOTA of the ladder rows"
        ( export PY=$PYF TIRX_HOME=/root/tirx; source $K/sota/install_tirx.sh; tirx_env
          grp_timeout $(( $(left) / 4 )) "$OUT/e2e_abl_sota_tirx.log" $PYF -u bench/ablation.py --sota-only --sota-arm tirx --no-prec \
              ${ABL_ROWS:+--rows "$ABL_ROWS"} --out "$OUT/e2e_abl_sota_tirx.jsonl" )
    fi
    phase "L ablation ladders"
    grp_timeout $(( $(left) - 60 )) "$OUT/e2e_abl.log" $PYF -u bench/ablation.py --cache $C${CA:+,$CA} ${ABL_ROWS:+--rows "$ABL_ROWS"} \
        --sota "$OUT/e2e_abl_sota_tirx.jsonl" "$OUT/e2e_sota_k32.jsonl" --out "$OUT/e2e_abl.jsonl" --deadline $(( END - 90 ))
    grep "^ROW\|Traceback" "$OUT/e2e_abl.log" | tail -10
fi
if [ "${TRACE:-0}" = 1 ] && [ "$(left)" -gt 120 ]; then
    CT=$K/stage/kda_b200_trace_cache.tgz
    [ -f $CT ] || { echo "   !! no $CT: the traced twins compile on first use"; CT=""; }
    if [ -n "${TRACE_ARMS:-}" ]; then TSEL=(--arms "$TRACE_ARMS"); else TSEL=(--ladder "${TRACE_LADDER:-1x8192:32 chain legs}"); fi
    phase "T in-kernel trace ${TSEL[*]}"
    grp_timeout $(( $(left) - 60 )) "$OUT/e2e_trace.log" $PYF -u tools/ktrace.py "${TSEL[@]}" ${TRACE_SHAPE:+--shape $TRACE_SHAPE} \
        --cache $C${CT:+,$CT} --time --prec --out-dir "$OUT/e2e_trace"
    tail -12 "$OUT/e2e_trace.log" | cut -c1-240
    ( cd "$OUT" && tar czf e2e_trace.tgz e2e_trace )
fi
if [ "${NCU:-0}" = 1 ] && [ "$(left)" -gt 120 ]; then
    NB=${NCU_BIN:-/usr/local/cuda/bin/ncu}
    if [ -x "$NB" ]; then
        if [ -n "${NCU_ARMS:-}" ]; then NSEL=(--arms "$NCU_ARMS"); else NSEL=(--ladder "${NCU_LADDER:-1x8192:32 chain legs}"); fi
        phase "N ncu ${NSEL[*]}"
        grp_timeout $(( $(left) - 60 )) "$OUT/e2e_ncu.log" $PYF -u tools/ncu.py "${NSEL[@]}" ${NCU_SHAPE:+--shape $NCU_SHAPE} --cache $C \
            --ncu "$NB" --out-dir "$OUT/e2e_ncu" --name ncu profile
        tail -20 "$OUT/e2e_ncu.log" | cut -c1-240
        ( cd "$OUT" && tar czf e2e_ncu.tgz e2e_ncu )
    else
        echo "   !! NCU=1 but no ncu at $NB"
    fi
fi
phase "C summary"
$PYF - "$OUT/e2e_time.jsonl" "$OUT/e2e_prec.jsonl" > "$OUT/e2e_summary.txt" 2>&1 <<'PYEOF'
import json, sys
def rows(p):
    try: return [json.loads(l) for l in open(p) if l.startswith("{") and '"H"' in l]
    except FileNotFoundError: return []
A, B = rows(sys.argv[1]), rows(sys.argv[2])
for lab, R in (("A", A), ("B", B)):
    done = [r for r in R if "us" in r]; err = [r for r in R if "error" in r]
    ve = sorted(r["vs_expected"] for r in done if r.get("vs_expected"))
    print(f"{lab}: {len(done)} timed, {len(err)} errors, {sum('skipped' in r for r in R)} skipped; vs_expected min/med/max",
          (ve[0], ve[len(ve) // 2], ve[-1]) if ve else None, "; compiled", sum(r.get("compiled", 0) for r in R))
    for r in err: print("  ERR", r["H"], r["T"], r["error"][:200])
pm = [r for r in B if "prec_match" in r]
print(f"prec_match: {sum(r['prec_match'] for r in pm)}/{len(pm)}; finite all:", all(r["prec"]["finite"] for r in B if "prec" in r))
for r in pm:
    if not r["prec_match"]: print("  MISMATCH", r["H"], r["T"], r["spec"], r["prec"])
dA = {(r["H"], r["T"]): r.get("digest") for r in A}
print("digest A==B:", sum(dA.get((r["H"], r["T"])) == r.get("digest") for r in B if "digest" in r), "/", sum("digest" in r for r in B),
      "; digest stable over replays:", sum(r.get("digest") == r.get("digest_after") for r in A + B if "digest_after" in r), "/", sum("digest_after" in r for r in A + B))
PYEOF
cat "$OUT/e2e_summary.txt"
