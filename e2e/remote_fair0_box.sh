#!/bin/bash
# fair0 ONE-BOX run (12-06, user-approved: one 4 x B200 vast box, "time limit도 잘 걸고 deadlock 없는지 모니터링"): a plan of configs
# (model x TP x harness) in stages; configs of one stage run CONCURRENTLY on disjoint GPUs with disjoint CPU cores (taskset), stages in
# order.  Every config has a hard budget (timeout -k on its process group) and a STALL watchdog: no new progress line in its log for
# F0_STALL_BOOT s (before its first progress line: vLLM boot, cache install) / F0_STALL_RUN s (after) -> the whole process group (all TP
# ranks, NCCL hang included: a hung collective spins at 100 % util, so util is no signal, progress lines are) is killed, the config is
# recorded STALL and the stage goes on.  The box deadline (DEADLINE_EPOCH) caps every budget; rentq's cap / vastrun's reaper cap the box.
#
# Plan file (F0_PLAN, relative to $FQ), one config per line:
#   stage | label | cfg dir (rel. to $K) | TP | GPU ids (comma) | harness (opshare | graph | cmd) | modes | rows | budget s | env (k=v ...) | extra args
# Lines starting with # are skipped.  'graph' = e2e/vllm_model.py --regime graph (CUTLASS_MLA), 'opshare' = e2e/opshare.py (eager),
# 'cmd' = bash -c "<extra args>" (12-06: EG's FASTB op bench / gate).  env F0_K=<dir>: run this config in another tree (a second snapshot,
# e.g. the FASTB stage; its stage/ links to $K/stage), default $K.  A stage whose configs all need more time than is left is skipped
# config by config (run_cfg: < 60 s budget -> SKIP); F0_MIN_LEFT=<s> in a line's env skips it when fewer seconds are left.
# Progress lines (the watchdog's signal): any line matching F0_PROGRESS_RE (default: the harnesses' row / rep / profile / scen records).
set -u
FQ=${FQ:-/root/fq}
K=$FQ/kda-b200
OUT=${F0_OUT:-$FQ/out}; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1500 ))}
PLAN=${F0_PLAN:?F0_PLAN}
NEED_NG=${F0_NG:-4}
NEED=${F0_GPU_NAME:-B200}
DRY=${DRY:-0}
PYV=${PYV:-/root/vl/bin/python}; export PYV       # the cmd harness lines call $PYV
STALL_BOOT=${F0_STALL_BOOT:-300}
STALL_RUN=${F0_STALL_RUN:-150}
PROG_RE=${F0_PROGRESS_RE:-'"kind": "(scen|row|rep|prof|meta|stats)"|^\[r0\] (row|rep|profile|scen)|F0PROG'}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] fair0 box: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
pack() { cd "$OUT" && tar czf f0_out.tgz $(ls 2>/dev/null | grep -v f0_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -40; }
cleanup() { pkill -f "e2e/opshare.py|e2e/vllm_model.py|torch.distributed.run" 2>/dev/null; }
trap 'cleanup; pack; echo "REMOTE DONE"' EXIT
nonj() {      # PATH without any ninja (e2e17: ninja on PATH flips vLLM's MoE backend)
    local d m f out=""
    local IFS=:
    for d in $PATH; do
        [ -z "$d" ] && continue
        if [ -e "$d/ninja" ]; then
            case "$d" in
                /usr/bin|/bin|/usr/local/bin|/usr/sbin|/sbin)
                    m=/root/nonj$(echo "$d" | tr / _); rm -rf "$m"; mkdir -p "$m"
                    for f in "$d"/*; do [ "${f##*/}" = ninja ] || ln -s "$f" "$m/" 2>/dev/null; done
                    out="$out:$m" ;;
                *) echo "   PATH: dropped $d (ninja)" ;;
            esac
        else
            out="$out:$d"
        fi
    done
    export PATH="${out#:}"
}

phase "0 device (need exactly $NEED_NG x $NEED)"
if [ "$DRY" = 1 ]; then NG=${F0_DRY_NG:-$NEED_NG}; NAME=$NEED; NCPU=${F0_DRY_NCPU:-64}; else
    nvidia-smi --query-gpu=index,name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total,pci.bus_id --format=csv | tee "$OUT/f0_smi.txt" || exit 1
    NG=$(nvidia-smi -L | grep -c "^GPU ")
    [ "${F0_NG_CVD:-0}" = 1 ] && NG=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr , '\n' | grep -c .)
    NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u | tr '\n' ';')
    nvidia-smi topo -m > "$OUT/f0_topo.txt" 2>&1 || true
    nvidia-smi nvlink -s > "$OUT/f0_nvlink.txt" 2>&1 || true
    NCPU=$(nproc)
    { hostname; grep -m1 "model name" /proc/cpuinfo; echo "nproc $NCPU"; free -g | head -2; df -h / | tail -1; } > "$OUT/f0_host.txt" 2>&1
fi
echo "GPUs: $NG ($NAME), CPUs $NCPU" | tee -a "$OUT/f0_smi.txt"
if [ "$NG" -ne "$NEED_NG" ] || ! echo "$NAME" | grep -q "$NEED"; then
    echo "!! WRONG BOX: $NG GPU(s) '$NAME', this round needs exactly $NEED_NG x $NEED -- stopping before the env install"
    exit 3
fi

phase "1 env /root/vl (vllm 0.33.0 + pins) + ninja off PATH"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
UV=$(command -v uv || echo $HOME/.local/bin/uv)
if [ "$DRY" != 1 ] && [ "${F0_SKIP_ENV:-0}" != 1 ]; then
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    UV=$(command -v uv || echo $HOME/.local/bin/uv)
    if ! $PYV -c "import vllm, flashinfer, cutlass" >/dev/null 2>&1; then
        timeout 300 $UV venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 $UV venv /root/vl --python 3.11 >/dev/null 2>&1
        timeout 600 $UV pip install --python $PYV -q vllm==0.33.0 > "$OUT/f0_pip.log" 2>&1
        timeout 400 $UV pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
            "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
            einops ninja >> "$OUT/f0_pip.log" 2>&1
    fi
    [ -x /root/vl/bin/ninja ] || timeout 120 $UV pip install --python $PYV -q ninja >> "$OUT/f0_pip.log" 2>&1
    timeout 180 $UV pip install --python $PYV -q "nvidia-cudnn-frontend==1.32.0" >> "$OUT/f0_pip.log" 2>&1   # S arm (EG a124597)
fi
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- the runs would be void"; exit 3; fi
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$FQ/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0 KDA_PLUGIN_PD=0
cd $K || { echo "!! no $K"; exit 2; }
[ "$DRY" != 1 ] && $PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cudnn-frontend', m.version('nvidia-cudnn-frontend'), 'gpus', torch.cuda.device_count())" 2>&1 | tail -1 | tee "$OUT/f0_env.txt"
git rev-parse --short HEAD 2>/dev/null | tee "$OUT/f0_rev.txt"
CACHES=""
for c in ${F0_CACHE:-}; do CACHES="$CACHES${CACHES:+,}$FQ/$c"; done
if [ -n "$CACHES" ] && [ "$DRY" != 1 ]; then
    phase "2 kda_b200 cache install"
    $PYV - "$CACHES" <<'PY' 2>&1 | tail -3 | tee "$OUT/f0_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:500])
PY
    grep -q '"installed": true' "$OUT/f0_cache.txt" || echo "!! cache NOT installed: kernels compile on first use (the boot watchdog allows $STALL_BOOT s)"
fi

GLM_OK=0; GLM_TRIED=0
glm_env_once() {   # lazily, right before the first stage with a glm* config: the Kimi stages run on the plain venv (no flashinfer-jit-cache
    [ "$GLM_TRIED" = 1 ] && return; GLM_TRIED=1   # wheels, no nvcc 13.0.88 pin), as validated; GLM configs source its exports
    phase "GLM env (e2e/glm_env.sh once: FlashInfer AOT fmha_gen + cubins, nvcc 13.0.88 CUDA_HOME); GLM configs source its exports"
    if [ "$DRY" = 1 ]; then GLM_OK=1; echo "DRY: glm env"; return; fi
    ( export PYV UV OUT K; source e2e/glm_env.sh && export -p ) > "$OUT/f0_glm_exports.sh" 2> "$OUT/f0_glm_env.log"; local rc=$?
    tail -5 "$OUT/f0_glm_env.log"
    if [ "$rc" = 0 ] && grep -q CUDA_HOME "$OUT/f0_glm_exports.sh"; then GLM_OK=1; else echo "!! GLM env failed (rc $rc): GLM configs SKIPPED" | tee -a "$OUT/f0_status.txt"; fi
}

# ---- one config: run in its own process group, with a hard budget and the stall watchdog ----
cpuset() {    # cpuset <slot> <nslots>: a contiguous core range per concurrent config (no overlap)
    local s=$1 n=$2 per=$(( NCPU / $2 ))
    [ "$per" -lt 2 ] && { echo "0-$(( NCPU - 1 ))"; return; }
    echo "$(( s * per ))-$(( (s + 1) * per - 1 ))"
}
run_cfg() {   # run_cfg <label> <cfg> <tp> <gpus> <harness> <modes> <rows> <budget> <env> <extra> <cpus>
    local L=$1 CFG=$2 TP=$3 GPUS=$4 H=$5 MODES=$6 ROWS=$7 B=$8 ENVS=$9 EXTRA=${10} CPUS=${11}
    local LOG="$OUT/f0_${L}.log" T
    T=$(( $(left) - 20 )); [ "$B" -lt "$T" ] && T=$B
    local ML; ML=$(echo " $ENVS " | grep -o " F0_MIN_LEFT=[0-9]*" | cut -d= -f2)
    if [ -n "$ML" ] && [ "$(left)" -lt "$ML" ]; then echo "SKIP $L ($(left) s left < F0_MIN_LEFT $ML)" | tee -a "$OUT/f0_status.txt"; return; fi
    if [ "$T" -lt 60 ]; then echo "SKIP $L ($(left) s left)" | tee -a "$OUT/f0_status.txt"; return; fi
    local ARGS
    if [ "$H" = cmd ]; then         # a plain command (EXTRA, run by bash in the config's tree); progress = its own output lines
        ARGS=(-c "$EXTRA"); EXTRA=""
    elif [ "$H" = graph ]; then
        ARGS=(e2e/vllm_model.py --model "$CFG" --out "$OUT/f0_${L}.jsonl" --regime graph --modes "$MODES" --scen "$ROWS" --gpu-mem 0.7
              --deadline $(( $(date +%s) + T - 30 )) --first-free 1 --attn-backend "${F0_ATTN:-CUTLASS_MLA}")
    else
        ARGS=(e2e/opshare.py --model "$CFG" --label "$L" --out "$OUT/f0_${L}.jsonl" --modes "$MODES" --rows "$ROWS" --gpu-mem 0.7
              --deadline $(( $(date +%s) + T - 30 )))
    fi
    [ -n "$CACHES" ] && [ "$H" != cmd ] && ARGS+=(--cache "$CACHES")
    # shellcheck disable=SC2206
    [ -n "$EXTRA" ] && ARGS+=($EXTRA)
    local PRE=(); [ "$TP" -gt 1 ] && PRE=(-m torch.distributed.run --standalone --nproc-per-node "$TP" --master-port $(( 29500 + RANDOM % 1000 )))
    echo "$(date -u +%H:%M:%S) START $L tp$TP gpus $GPUS cpus $CPUS budget ${T}s env [$ENVS]" | tee -a "$OUT/f0_status.txt"
    if [[ "$L" == glm* ]] && [ "$GLM_OK" != 1 ]; then echo "SKIP $L (GLM env not usable)" | tee -a "$OUT/f0_status.txt"; return; fi
    local CMD=("$PYV" "${PRE[@]}" "${ARGS[@]}")
    [ "$H" = cmd ] && CMD=(bash "${ARGS[@]}")
    if [ "$DRY" = 1 ]; then     # the same watchdog path on a fake command: F0_DRY_LINES progress lines every F0_DRY_S s, F0_DRY_HANG=<label> hangs
        local hang=0; [ "${F0_DRY_HANG:-}" = "$L" ] && hang=1
        echo "DRY: env $ENVS CUDA_VISIBLE_DEVICES=$GPUS taskset -c $CPUS timeout -k 20 $T ${CMD[*]}" > "$LOG"
        CMD=(bash -c "for i in \$(seq 1 ${F0_DRY_LINES:-3}); do echo F0PROG \$i; sleep ${F0_DRY_S:-1}; done; [ $hang = 1 ] && sleep 100000; exit 0")
        CPUS=0
    fi
    # shellcheck disable=SC2086
    ( [[ "$L" == glm* ]] && [ "$DRY" != 1 ] && source "$OUT/f0_glm_exports.sh";    # GLM env first: the line's own env wins over it
      export CUDA_VISIBLE_DEVICES=$GPUS $ENVS;
      cd "${F0_K:-$K}" || exit 2; [ -n "${F0_K:-}" ] && echo "tree $(pwd) rev $(cat .f0_rev 2>/dev/null || git rev-parse --short HEAD 2>/dev/null)";
      exec taskset -c "$CPUS" timeout -k 20 "$T" "${CMD[@]}" ) >> "$LOG" 2>&1 &
    local PID=$! last=0 lastt=$(date +%s) seen=0 st=0 n lim     # PID = timeout's pid = its own process group (setpgid(0, 0))
    while kill -0 $PID 2>/dev/null; do
        sleep "${F0_POLL:-5}"
        n=$(grep -cE "$PROG_RE" "$LOG" 2>/dev/null); n=${n:-0}
        if [ "$n" -gt "$last" ]; then last=$n; lastt=$(date +%s); seen=1; fi
        lim=$STALL_BOOT; [ "$seen" = 1 ] && lim=$STALL_RUN
        if [ $(( $(date +%s) - lastt )) -gt "$lim" ]; then
            echo "$(date -u +%H:%M:%S) STALL $L: no progress line for ${lim}s (seen=$seen, lines $n) -> kill its process group" | tee -a "$OUT/f0_status.txt"
            [ "$DRY" != 1 ] && nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> "$OUT/f0_status.txt" 2>&1
            [ "$DRY" != 1 ] && { command -v py-spy >/dev/null && py-spy dump --pid "$(pgrep -P $PID | head -1)" > "$OUT/f0_${L}.stack.txt" 2>&1; } || true
            kill -TERM -- -"$PID" 2>/dev/null; sleep "${F0_KILL_GRACE:-10}"; kill -KILL -- -"$PID" 2>/dev/null; st=1; break
        fi
    done
    wait $PID 2>/dev/null; local rc=$?
    [ "$st" = 1 ] && rc=STALL
    echo "$(date -u +%H:%M:%S) END $L rc $rc" | tee -a "$OUT/f0_status.txt"
    [ "$DRY" = 1 ] && return
    [ "$H" = cmd ] && { grep -i -m3 -E "Traceback|FAIL" "$LOG" | cut -c1-300; return; }    # no model: no MoE oracle
    # MoE oracle: Kimi bf16 prints "Using TRITON Unquantized MoE backend", GLM fp8 "Using TRITON Fp8 MoE ..." (EG); either = valid
    if grep -qE "Using TRITON (Unquantized|Fp8) MoE" "$LOG"; then echo "MoE TRITON ($L)"; else echo "!! $L: no TRITON MoE line -> VOID" | tee -a "$OUT/f0_void.txt"; fi
    if [[ "$L" == glm* ]] && grep -qE "Building JIT module|Failed to load AOT" "$LOG"; then
        echo "!! $L: FlashInfer JIT build / AOT load failure (GLM env not effective) -> VOID" | tee -a "$OUT/f0_void.txt"; fi
    grep -v "base.py:3[0-9][0-9]\]" "$LOG" | grep -i -m3 -E "Traceback|Error|OOM|out of memory" | grep -v "render_chat\|Tokenizer not available" | cut -c1-300
}

# ---- stages ----
STAGES=$(grep -v '^\s*#' "$FQ/$PLAN" | grep -v '^\s*$' | cut -d'|' -f1 | tr -d ' ' | sort -nu)
for S in $STAGES; do
    mapfile -t LINES < <(grep -v '^\s*#' "$FQ/$PLAN" | grep -v '^\s*$' | awk -F'|' -v s="$S" '{g=$1; gsub(/ /,"",g); if (g==s) print}')
    printf '%s\n' "${LINES[@]}" | awk -F'|' '{print $2}' | grep -q glm && glm_env_once
    phase "stage $S: ${#LINES[@]} config(s) concurrently"
    i=0; PIDS=()
    for ln in "${LINES[@]}"; do
        IFS='|' read -r _ L CFG TP GPUS H MODES ROWS B ENVS EXTRA <<< "$ln"
        tr_() { echo "$1" | xargs; }
        L=$(tr_ "$L"); CFG=$(tr_ "$CFG"); TP=$(tr_ "$TP"); GPUS=$(tr_ "$GPUS"); H=$(tr_ "$H"); MODES=$(tr_ "$MODES"); ROWS=$(tr_ "$ROWS")
        B=$(tr_ "$B"); ENVS=$(tr_ "$ENVS"); EXTRA=$(tr_ "$EXTRA")
        run_cfg "$L" "$CFG" "$TP" "$GPUS" "$H" "$MODES" "$ROWS" "$B" "$ENVS" "$EXTRA" "$(cpuset $i ${#LINES[@]})" &
        PIDS+=($!); i=$(( i + 1 ))
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '; echo
    cleanup; sleep 3
done

phase "report"
cat "$OUT/f0_status.txt" 2>/dev/null
if [ "$DRY" != 1 ]; then
    $PYV e2e/opshare_report.py $(ls "$OUT"/f0_*.jsonl 2>/dev/null | grep -v "_rows.jsonl\|graph") > "$OUT/f0_opshare_report.md" 2>&1
    echo "opshare report rc $?"; head -80 "$OUT/f0_opshare_report.md"
fi
