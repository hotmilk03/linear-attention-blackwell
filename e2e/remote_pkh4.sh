#!/bin/bash
# pkh4a (12-06, prepared, NOT enqueued: main registers rentq jobs, the user approves any rental): PKH on the RAH arm
# (route:pkh<m>_rahWTME_x5mnq1_w3; PKH stage 2, ksc/plan/mixed/PKH2_DESIGN.md) on one B200.  PREREG results/pkh4/PREREG_PKH4A.md; rows /
# arms / roles bench/pkh4a.json ("rows" = the full round pkh4a; "boxes" = the vast split pkh4a1 / pkh4a2, 12-06).
# PKH4_BOX selects the box (default pkh4a = every row, the 10-min Verda box):
#   pkh4a1  the decisive box: ADOPT rows cp8a (k8 + FP64) / a2 / cp16b / cp8f :16, then ctrl1:16; stress 50
#   pkh4a2  probes cp16 (k8 + FP64) / cp16h / cp3 :16, keeps mix8k:16 / cp8b:8, ctrl1:16 (stress 200), then the 200-call stress-only pass
#           of pkh4a1's PKH-RAH arms (round pkh4a2s, --phase stress)
#   pkh4b   PKH-RAH at H24 / H8 (bench/pkh4b.json; ADOPT per H): H24 a2 / cp8a (k8 + FP64) / cp16b (k8 + FP64; RA ref falls back) / cp3 /
#           cp8c / cp16c, H8 census rows r12 (k8 + FP64) / r179 / r205 / r207, interleaved by H, then ctrl1:16; stress 50; own cache
# Phases (deadline-aware against DEADLINE_EPOCH -- the vast compat wrapper sets it from rentq's remote budget; a later phase / row is
# skipped when its time is gone; PKH4_RESERVE s are kept for the report + pack):
#   G   tests/pkh_round.py --phase full, one row per process (process-group watchdog: a hang loses its row only, logged as "hang"):
#       eager + routing / plan meta, FP64 (marked rows) + fp64_vs_k8, bitwise_vs_k8 (WS arms, rows with k8), bitwise_vs_ra (every PKH-RAH
#       arm == the row's unpacked rahWTME_x5mnq1_w3: the decisive gate), graph == eager, rotated timing (PKH4_ROUNDS x PKH4_REPS), stress
#       (PKH4_STRESS calls, half eager / half graph; PKH-RAH vs the RA reference)
#   S   (pkh4a2) the stress-only pass (eager + bitwise + capture + graph == eager + PKH4_STRESS calls, no FP64 / timing)
#   R1 / R2  the timing rounds again in fresh processes (interleaved replicates), rows in reverse then forward order, while time is left
#   report  tests/pkh_report.py <box>.jsonl results/pkh4/<box>_pred.json
# Env knobs: PKH4_ONLY="G S R1 R2" (phase selector; unset = all), PKH4_ROUNDS / PKH4_REPS / PKH4_STRESS (box defaults below),
# PKH4_ROW_S (watchdog of a G / S row process, default 75), PKH4_TROW_S (of a replicate process, default 45), PKH4_RESERVE (default 20).
# Cache: stage/kda_b200_pkh4a_cache.tgz (tests/pkh_precompile.py round --round=pkh4a, built offline on the 5090 from branch pkh4; it covers
# every box).  DRY=1 (5090 rehearsal): no env install, PYF / FQ from the environment, pkh_round --dry (spoofed B200, CuTe kernels no-ops:
# numbers meaningless; every kernel must be a cache hit), 2 rounds x 2 reps, stress 4.
set -u
FQ=${FQ:-/root/fq}
DRY=${DRY:-0}
BOX=${PKH4_BOX:-pkh4a}
cd "$FQ"
OUT=$FQ/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 600 ))}
RES=${PKH4_RESERVE:-20}
case $BOX in
    pkh4a)  ROWS="ctrl1:16 a2:16 cp16b:16 cp8a:16 cp8f:16 cp16:16 cp16h:16 cp3:16 mix8k:16 cp8b:8"; SROWS=""; RD=21; RP=20; ST=200 ;;
    pkh4a1) ROWS="cp8a:16 a2:16 cp16b:16 cp8f:16 ctrl1:16"; SROWS=""; RD=15; RP=20; ST=50 ;;
    pkh4a2) ROWS="cp16:16 cp16h:16 cp3:16 mix8k:16 cp8b:8 ctrl1:16"; SROWS="a2:16 cp16b:16 cp8a:16 cp8f:16"; RD=15; RP=20; ST=200 ;;
    pkh4b)  ROWS="a2:24 r12:8 cp8a:24 r205:8 cp16b:24 r179:8 cp3:24 r207:8 cp8c:24 cp16c:24 ctrl1:16"; SROWS=""; RD=15; RP=20; ST=50 ;;
    *) echo "unknown PKH4_BOX $BOX"; exit 2 ;;
esac
RD=${PKH4_ROUNDS:-$RD}; RP=${PKH4_REPS:-$RP}; ST=${PKH4_STRESS:-$ST}
ROW_S=${PKH4_ROW_S:-75}; TROW_S=${PKH4_TROW_S:-45}
JL=$OUT/$BOX.jsonl
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] $BOX: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
want() { [ -z "${PKH4_ONLY:-}" ] || [[ " $PKH4_ONLY " == *" $1 "* ]]; }
grp_timeout() {   # grp_timeout <sec> <logfile> cmd...: own process group, kill -9 of the group on expiry
    local t=$1 log=$2; shift 2
    setsid "$@" > "$log" 2>&1 &
    local p=$! i=0
    while kill -0 $p 2>/dev/null; do
        sleep 1; i=$(( i + 1 ))
        if [ $i -ge $t ]; then echo "   !! watchdog ${t}s: kill -9 group $p ($(basename "$log"))"; echo '{"kind": "hang", "log": "'"$(basename "$log")"'", "watchdog_s": '"$t"'}' >> "$JL"; kill -9 -- -$p 2>/dev/null; break; fi
    done
    wait $p; return $?
}
budget() {   # budget <cap>: the watchdog of the next process = min(cap, time left - reserve); 0 = skip
    local l=$(( $(left) - RES ))
    [ $l -lt 15 ] && { echo 0; return; }
    [ $l -lt $1 ] && echo $l || echo $1
}
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls $BOX* e2e_* sv_* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
trap 'pack; echo "REMOTE DONE"' EXIT
phase "device (rows: $ROWS${SROWS:+; stress-only: $SROWS}; rounds $RD x $RP, stress $ST)"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,clocks.sm,power.limit,memory.total,uuid,serial,pci.bus_id --format=csv \
    | tee "$OUT/e2e_smi.txt" || exit 1
echo "host $(hostname) $(cat /etc/machine-id 2>/dev/null | cut -c1-12)" | tee -a "$OUT/e2e_smi.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

if [ "$DRY" = 1 ]; then
    phase "0 env: DRY (PYF=${PYF:?DRY needs PYF})"
    RD=2; RP=2; ST=4; DARG="--dry"
    export CUTE_DSL_ARCH=sm_100a PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
else
    phase "0 env /root/fib (torch 2.9.1+cu130 + the kda_b200 pins)"
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    PYF=/root/fib/bin/python; DARG=""
    envok() {
        [ -x $PYF ] && $PYF - <<'PYEOF' 2>/dev/null
import sys, importlib.metadata as m
import torch
want = {"flashinfer-python": "0.7.2.post1", "nvidia-cutlass-dsl": "4.8.1", "apache-tvm-ffi": "0.1.15.post1"}
ok = torch.__version__.startswith("2.9.1") and all(m.version(k) == v for k, v in want.items())
sys.exit(0 if ok else 1)
PYEOF
    }
    if envok; then
        echo "   /root/fib has the pins"
    else
        [ -x $PYF ] || timeout 300 uv venv /root/fib --python 3.11 --python-preference only-managed >/dev/null 2>&1 \
            || timeout 300 uv venv /root/fib --python 3.11 >/dev/null 2>&1
        timeout 600 uv pip install --python $PYF -q "torch==2.9.1+cu130" numpy pynvml --index-url https://download.pytorch.org/whl/cu130 \
            --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match > "$OUT/sv_pip.log" 2>&1
        timeout 600 uv pip install --python $PYF -q flashinfer-python==0.7.2.post1 "nvidia-cutlass-dsl[cu13]==4.8.1" "cuda-python>=13,<14" \
            "apache-tvm-ffi==0.1.15.post1" ninja einops setuptools wheel filelock >> "$OUT/sv_pip.log" 2>&1
        envok || { echo "FATAL: env check after install"; tail -5 "$OUT/sv_pip.log"; exit 1; }
    fi
    CU13LIB=$($PYF -c "import site,glob; print(':'.join(glob.glob(site.getsitepackages()[0]+'/nvidia/cu13/lib')))")
    export PATH=/root/fib/bin:$PATH FI_NVRTC13=1 LD_LIBRARY_PATH=$CU13LIB:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1 \
        CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1
fi
K=$FQ/kda-b200; C=$K/stage/kda_b200_$( [ $BOX = pkh4b ] && echo pkh4b || echo pkh4a )_cache.tgz     # pkh4b: its own cache (+ H24 kernels)
cd $K
for k in KDA_BRULE KDA_BRULE_MR KDA_PKH KDA_PKH_HYB KDA_PKH_RA; do unset $k; done      # the package defaults (router switches unset)
$PYF -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" | tee "$OUT/${BOX}_env.txt"
sha256sum $C kda_b200/persistent/kernel.py kda_b200/persistent/forward.py kda_b200/persistent/hyplan32.py | tee -a "$OUT/${BOX}_env.txt"
RUN="tests/pkh_round.py --cache $C --out $JL $DARG"
summ() {   # summ <log>: one status line of a G / S row process
    echo "   rc $1 | $(grep -c '"ok": false' "$2") failed gates | $(grep -c '"gate": "bitwise_vs_ra", .*"ok": true' "$2") bitwise_vs_ra ok | $(grep -c '"error"' "$2") arm errors | compiled $(grep '"kind": "arm"' "$2" | grep -o '"compiled": [0-9]*' | awk '{s += $2} END {print s + 0}')"
}
if want G; then
    for r in $ROWS; do
        t=$(budget $ROW_S); [ "$t" -lt 30 ] && { echo "   deadline: skip G $r"; continue; }
        phase "G $r (watchdog ${t}s)"
        grp_timeout $t "$OUT/${BOX}_full_${r/:/_}.log" $PYF -u $RUN --round $BOX --row $r --phase full --rounds $RD --reps $RP --stress $ST
        summ $? "$OUT/${BOX}_full_${r/:/_}.log"
        nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader
    done
fi
if want S && [ -n "$SROWS" ]; then
    for r in $SROWS; do
        t=$(budget $ROW_S); [ "$t" -lt 25 ] && { echo "   deadline: skip S $r"; continue; }
        phase "S $r (stress-only, $ST calls, watchdog ${t}s)"
        grp_timeout $t "$OUT/${BOX}_stress_${r/:/_}.log" $PYF -u $RUN --round pkh4a2s --row $r --phase stress --rounds 1 --reps 1 --stress $ST
        summ $? "$OUT/${BOX}_stress_${r/:/_}.log"
    done
fi
REV=$(echo $ROWS | tr ' ' '\n' | tac | tr '\n' ' ')
for pass in R1 R2; do
    want $pass || continue
    [ $pass = R1 ] && ORDER=$REV || ORDER=$ROWS
    for r in $ORDER; do
        t=$(budget $TROW_S); [ "$t" -lt 20 ] && { echo "   deadline: stop $pass at $r"; break 2; }
        phase "$pass (timing replicate) $r"
        grp_timeout $t "$OUT/${BOX}_time_${pass}_${r/:/_}.log" $PYF -u $RUN --round $BOX --row $r --phase time --rounds $RD --reps $RP
    done
done
phase "report"
$PYF tests/pkh_report.py "$JL" $FQ/results/pkh4/${BOX}_pred.json > "$OUT/${BOX}_report.txt" 2>&1; cat "$OUT/${BOX}_report.txt"
