#!/bin/bash
# opshare (12-05): TTFT share of the linear-attention op / layer in vLLM 0.33.0 whole-model prefill, any TP (one box, OPS_TP GPUs).
# PREREG results/opshare1/PREREG.md (TP1), results/opshare2/PREREG.md (TP2); design ksc/plan/mixed/OPSHARE.md.
#
#   OPS_PLAN   plan file, one model per line:  label | cfg dir (relative to $FQ) | modes | scenarios | gpu-mem | cap s | extra opshare args
#              (in order: the most important first; each model gets min(cap, time left - reserve) and is skipped below OPS_MIN_S)
#   OPS_TP     GPUs per model (1: one process; n > 1: torch.distributed.run --nproc-per-node n, vLLM external_launcher)
#   DEADLINE_EPOCH   the box's end (the job wrapper sets it); OPS_CACHE  kda_b200 cache tarball(s) for 'ours' (relative to $FQ)
#   DRY=1      control flow only (no env install, no python: every run is echoed and takes OPS_DRY_S seconds) -- the $0 gate
#   OPS_SKIP_ENV=1 PYV=<python>   the $0 rehearsal of the real flow on a 5090 node (no uv install; the plan file decides what runs)
set -u
FQ=${FQ:-/root/fq}
K=$FQ/kda-b200
OUT=${OPS_OUT:-$FQ/out}; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1000 ))}
TP=${OPS_TP:-1}
PLAN=${OPS_PLAN:?plan file}
MIN_S=${OPS_MIN_S:-75}
RESERVE=${OPS_RESERVE:-40}
DRY=${DRY:-0}
PYV=${PYV:-/root/vl/bin/python}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] opshare TP$TP: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
pack() { cd "$OUT" && tar czf opshare_out.tgz $(ls *.jsonl *.log *.md *.txt 2>/dev/null) 2>/dev/null; ls -la "$OUT" | tail -40; }
trap 'pack; echo "REMOTE DONE"' EXIT

phase "device (need $TP GPUs)"
if [ "$DRY" = 1 ]; then NG=${OPS_DRY_NG:-$TP}; else
    nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/opshare_smi.txt" || exit 1
    NG=$(nvidia-smi -L | grep -c "^GPU ")
    nvidia-smi topo -m > "$OUT/opshare_topo.txt" 2>&1 || true
fi
if [ "$NG" -lt "$TP" ]; then
    echo "!! WRONG BOX: $NG GPU(s), this round needs $TP -- stopping before the env install"
    exit 3
fi

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins, as e2e19 / e2e20)"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH      # NOT the venv bin: ninja on PATH flips vLLM's MoE (e2e17)
if [ "$DRY" != 1 ] && [ "${OPS_SKIP_ENV:-0}" != 1 ]; then
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/opshare_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/opshare_pip.log" 2>&1
    $PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'gpus', torch.cuda.device_count())" 2>&1 | tail -1 | tee "$OUT/opshare_env.txt"
fi
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $K || { echo "!! no $K (the job wrapper copies .wt/opshare there)"; exit 2; }
[ "${OPS_SKIP_ENV:-0}" = 1 ] && $PYV -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__, 'gpus', torch.cuda.device_count())" 2>&1 | tail -1 | tee "$OUT/opshare_env.txt"
CACHES=""
for c in ${OPS_CACHE:-}; do CACHES="$CACHES${CACHES:+,}$FQ/$c"; done
if [ -n "$CACHES" ] && [ "$DRY" != 1 ]; then          # once, before any rank starts (cache_install is idempotent by tarball sha)
    phase "kda_b200 cache install"
    $PYV - "$CACHES" <<'PY' 2>&1 | tail -3 | tee "$OUT/opshare_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:500])
PY
fi

n=0
while IFS='|' read -r LABEL CFG MODES SCEN GMEM CAP EXTRA; do
    LABEL=$(echo "$LABEL" | xargs); [ -z "$LABEL" ] && continue; case "$LABEL" in \#*) continue;; esac
    CFG=$(echo "$CFG" | xargs); MODES=$(echo "$MODES" | xargs); SCEN=$(echo "$SCEN" | xargs); GMEM=$(echo "$GMEM" | xargs)
    CAP=$(echo "$CAP" | xargs); EXTRA=$(echo "$EXTRA" | xargs)
    n=$(( n + 1 ))
    L=$(left)
    T=$(( L - RESERVE )); [ "$T" -gt "$CAP" ] && T=$CAP
    if [ "$T" -lt "$MIN_S" ]; then
        phase "$n $LABEL: SKIPPED ($L s left, needs >= $(( MIN_S + RESERVE )))"
        echo "SKIP $LABEL $L" >> "$OUT/opshare_skipped.txt"
        continue
    fi
    phase "$n $LABEL TP$TP: modes $MODES, $SCEN, budget ${T}s"
    ARGS=(e2e/opshare.py --model "$FQ/$CFG" --label "$LABEL" --out "$OUT/os_${LABEL}_tp${TP}.jsonl" --modes "$MODES" --scen "$SCEN"
          --gpu-mem "$GMEM" --deadline $(( $(date +%s) + T - 25 )))
    [ -n "$CACHES" ] && ARGS+=(--cache "$CACHES")
    # shellcheck disable=SC2206
    [ -n "$EXTRA" ] && ARGS+=($EXTRA)
    if [ "$DRY" = 1 ]; then
        echo "DRY: timeout -k 20 $T $([ "$TP" -gt 1 ] && echo "torchrun x$TP") python ${ARGS[*]}"
        sleep "${OPS_DRY_S:-1}"; rc=0
    elif [ "$TP" -gt 1 ]; then
        timeout -k 20 "$T" $PYV -m torch.distributed.run --standalone --nproc-per-node "$TP" "${ARGS[@]}" > "$OUT/os_${LABEL}_tp${TP}.log" 2>&1
        rc=$?
    else
        timeout -k 20 "$T" $PYV -u "${ARGS[@]}" > "$OUT/os_${LABEL}_tp${TP}.log" 2>&1
        rc=$?
    fi
    echo "rc $rc ($LABEL)" | tee -a "$OUT/opshare_rc.txt"
    grep -h '"kind": "scen"' "$OUT/os_${LABEL}_tp${TP}.log" 2>/dev/null | cut -c1-260
    grep -v "base.py:3[0-9][0-9]\]" "$OUT/os_${LABEL}_tp${TP}.log" 2>/dev/null | grep -m3 -E "Traceback|Error|error:|OOM|out of memory" | cut -c1-300   # (vLLM's chat-template warm-up traceback: harmless, no tokenizer)
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '; echo
    pkill -f "e2e/opshare.py" 2>/dev/null; sleep 1                   # no stray rank holds GPU memory for the next model
done < "$FQ/$PLAN"

phase "report"
if [ "$DRY" != 1 ]; then
    $PYV e2e/opshare_report.py "$OUT" > "$OUT/opshare_report.md" 2>&1; echo "report rc $?"; head -80 "$OUT/opshare_report.md"
fi
