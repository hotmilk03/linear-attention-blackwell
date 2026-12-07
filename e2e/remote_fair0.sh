#!/bin/bash
# fair0 (12-06, PLAN_1206_FAIR_E2E.md step 0c): ONE vast box per TP (1 / 2 / 4 / 8 x B200), Kimi-Linear-48B whole model (dummy weights),
# vLLM 0.33.0.  Arms in ONE process per phase, alternating inside every rep (position bias):
#   A  'vllm'                 vLLM's own Triton KDA prefill (the default)
#   S  $F0_S                  FlashInfer KDA through our plugin (vLLM 0.33's Kimi GDN layer asserts the Triton backend), P + D off
#   O  'ours:pdall'           ours, P + D on (= the int default 'ours' with KDA_PLUGIN_PD=1; this process runs KDA_PLUGIN_PD=0 so that)
#   O- 'ours'                 ours, P + D off (layer 3 of the comparison rule: integration-only gain = O- / O)
# Phases (each its own process: one vLLM boot each; run in the order E, G, M, X = priority; a later phase's soft reserve is dropped
# before an earlier phase would be skipped; the X slot (F0_X_RESERVE) is a hard reserve):
#   E  e2e/opshare.py --eager 1: TTFT (warm-up + F0_REPS timed calls per arm) + one torch.profiler call per (scenario, arm):
#      op / LA-layer / full-attn / MoE / comm / other / gap shares.  Scenarios F0_SCEN_E (one generate call = one prefill step).
#   M  e2e/vllm_model.py eager, --chunk F0_CHUNK --sync-sched: mixed decode + prefill steps F0_SCEN_M (step time = ITL of the decodes and
#      the prefill chunk's TTFT share), same arms.
#   G  e2e/vllm_model.py --regime graph --attn-backend CUTLASS_MLA (EG's harness rules: explicit capture sizes, TileLang blocked):
#      TTFT F0_SCEN_G; arms A / S+g / O / O- (F0_MODES_G).  Void unless every timed KDA call of every arm ran inside a piecewise replay.
#   X  optional extra phase script F0_EXTRA (e.g. EG's TP2 all-reduce split), run with the remaining time minus F0_X_RESERVE.
# Validity (every phase): "Using TRITON Unquantized MoE backend" in the log (else VOID: ninja reached PATH, e2e17); exactly F0_TP GPUs
# (WRONG BOX -> exit 3 before the env); the device names and the topology (NVLink) are recorded.
# Env knobs: F0_TP, F0_S, F0_SCEN_E, F0_SCEN_M, F0_SCEN_G, F0_CHUNK, F0_REPS, F0_PHASES (E,M,G,X), F0_CACHE (tarballs rel. to $FQ),
#   F0_SMALL_H (default 1 at TP >= 8: H 4 per rank), F0_GMEM, DEADLINE_EPOCH (the job wrapper), DRY=1 (control flow only, the $0 gate),
#   rehearsal only: F0_TINY=1, F0_MODES / F0_MODES_G, F0_GPU_NAME, F0_NG_CVD=1, F0_SKIP_ENV=1 PYV=<python>.
set -u
FQ=${FQ:-/root/fq}
K=$FQ/kda-b200
OUT=${F0_OUT:-$FQ/out}; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1200 ))}
TP=${F0_TP:?F0_TP}
S=${F0_S-fi:cudnn@lb}                 # EG a124597: FlashInfer cuDNN KDA on ours' gate (lb -5 remap, fp32 state); F0_S= (empty) drops S
SCEN_E=${F0_SCEN_E:-chunk8k,chunk16k,mixu8k,chunk2k}
SCEN_M=${F0_SCEN_M:-mix_d64}
SCEN_G=${F0_SCEN_G:-chunk8k,chunk16k,chunk2k}
CHUNK=${F0_CHUNK:-8192}
REPS=${F0_REPS:-5}
PHASES=${F0_PHASES:-E,M,G}
GMEM=${F0_GMEM:-0.7}
DRY=${DRY:-0}
PYV=${PYV:-/root/vl/bin/python}
MODES=${F0_MODES:-"vllm${S:+,$S},ours,ours:pdall"}
MODES_G=${F0_MODES_G:-"vllm${S:+,$S+g},ours,ours:pdall"}
TINY=(); [ "${F0_TINY:-0}" = 1 ] && TINY=(--tiny)  # the $0 rehearsal on a 5090 node (Kimi tiny: 4 layers, 16 experts; modes vllm,ref)
NEED=${F0_GPU_NAME:-B200}                          # the rehearsal sets the node's GPU name
export KDA_PLUGIN_PD=0                               # 'ours' = P + D off, 'ours:pdall' = P + D on (no length gate, as the default)
[ "${F0_SMALL_H:-$([ "$TP" -ge 8 ] && echo 1 || echo 0)}" = 1 ] && export KDA_PLUGIN_SMALL_H=1
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] fair0 TP$TP: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
pack() { cd "$OUT" && tar czf f0_out.tgz $(ls f0_* os_* 2>/dev/null | grep -v f0_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -30; }
trap 'pack; echo "REMOTE DONE"' EXIT
nonj() {      # PATH without any ninja (remote_graphttft.sh / remote_pd2.sh): ninja on PATH flips vLLM's MoE backend (e2e17)
    local d m f out=""
    local IFS=:
    for d in $PATH; do
        [ -z "$d" ] && continue
        if [ -e "$d/ninja" ]; then
            case "$d" in
                /usr/bin|/bin|/usr/local/bin|/usr/sbin|/sbin)
                    m=/root/nonj$(echo "$d" | tr / _); rm -rf "$m"; mkdir -p "$m"
                    for f in "$d"/*; do [ "${f##*/}" = ninja ] || ln -s "$f" "$m/" 2>/dev/null; done
                    echo "   PATH: $d holds ninja -> $m (its symlink mirror without ninja)"; out="$out:$m" ;;
                *) echo "   PATH: dropped $d (ninja)" ;;
            esac
        else
            out="$out:$d"
        fi
    done
    export PATH="${out#:}"
}
run() {       # run <budget s> <log> python-args...   (torchrun x TP when TP > 1; DRY echoes)
    local T=$1 LOG=$2; shift 2
    if [ "$DRY" = 1 ]; then echo "DRY: timeout -k 20 $T $([ "$TP" -gt 1 ] && echo "torchrun x$TP") python $*"; sleep "${F0_DRY_S:-1}"; return 0; fi
    if [ "$TP" -gt 1 ]; then
        timeout -k 20 "$T" $PYV -m torch.distributed.run --standalone --nproc-per-node "$TP" "$@" > "$LOG" 2>&1
    else
        timeout -k 20 "$T" $PYV -u "$@" > "$LOG" 2>&1
    fi
}
check_log() { # check_log <log> <phase>: the validity lines every phase reports
    local LOG=$1 P=$2
    [ "$DRY" = 1 ] && return 0
    if grep -q "Using TRITON Unquantized MoE backend" "$LOG"; then echo "MoE backend: TRITON (valid)"; else
        echo "!! no 'Using TRITON Unquantized MoE backend': $P VOID"; grep -i "MoE backend" "$LOG" | head -3 | cut -c1-200; echo "VOID $P moe" >> "$OUT/f0_void.txt"; fi
    grep -h '"kind": "scen"' "$LOG" | cut -c1-900
    grep -v "base.py:3[0-9][0-9]\]" "$LOG" | grep -i -m4 -E "Traceback|Error|OOM|out of memory" | grep -v "render_chat\|Tokenizer not available" | cut -c1-300
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '; echo
    pkill -f "e2e/opshare.py|e2e/vllm_model.py" 2>/dev/null; sleep 2         # no stray rank holds GPU memory for the next phase
}

phase "0 device (need exactly $TP x B200)"
if [ "$DRY" = 1 ]; then NG=${F0_DRY_NG:-$TP}; NAME=B200; else
    nvidia-smi --query-gpu=index,name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total,pci.bus_id --format=csv | tee "$OUT/f0_smi.txt" || exit 1
    NG=$(nvidia-smi -L | grep -c "^GPU ")
    [ "${F0_NG_CVD:-0}" = 1 ] && NG=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr , '\n' | grep -c .)   # rehearsal only: a slurm node shows all its GPUs
    NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u | tr '\n' ';')
    nvidia-smi topo -m > "$OUT/f0_topo.txt" 2>&1 || true
    nvidia-smi nvlink -s > "$OUT/f0_nvlink.txt" 2>&1 || true
    { hostname; cat /proc/cpuinfo | grep -m1 "model name"; nproc; free -g | head -2; df -h / | tail -1; } > "$OUT/f0_host.txt" 2>&1
fi
echo "GPUs: $NG ($NAME)" | tee -a "$OUT/f0_smi.txt"
if [ "$NG" -ne "$TP" ] || ! echo "$NAME" | grep -q "$NEED"; then
    echo "!! WRONG BOX: $NG GPU(s) '$NAME', this round needs exactly $TP x $NEED -- stopping before the env install"
    exit 3
fi

phase "1 env /root/vl (vllm 0.33.0 + the kda_b200 pins, as remote_opshare.sh) + ninja off PATH"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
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
    [ -x /root/vl/bin/ninja ] || timeout 120 $UV pip install --python $PYV -q ninja >> "$OUT/f0_pip.log" 2>&1   # in the venv, NOT on PATH
    # S arm (fi:cudnn@lb): cudnn-frontend 1.33 / 1.34 (a fresh resolve) break FlashInfer 0.7.2.post1's cuDNN KDA adapter ("too many
    # values to unpack (expected 3)" in _build_la_graph, EG results/fair0s); 1.32.0 = the remote_e2e15-18 pin.  After vllm / flashinfer.
    timeout 180 $UV pip install --python $PYV -q "nvidia-cudnn-frontend==1.32.0" >> "$OUT/f0_pip.log" 2>&1
fi
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- the runs would be void"; exit 3; fi
echo "ninja on PATH: none" | tee "$OUT/f0_path.txt"; echo "PATH=$PATH" >> "$OUT/f0_path.txt"
[ "$DRY" != 1 ] && $PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'gpus', torch.cuda.device_count())" 2>&1 | tail -1 | tee "$OUT/f0_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$FQ/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
cd $K || { echo "!! no $K (the job wrapper copies the int snapshot there)"; exit 2; }
git rev-parse --short HEAD 2>/dev/null | tee "$OUT/f0_rev.txt"
[ "$DRY" != 1 ] && $PYV -c "import importlib.metadata as m; print('cudnn-frontend', m.version('nvidia-cudnn-frontend'))" 2>&1 | tail -1 | tee -a "$OUT/f0_env.txt"
echo "TP $TP arms E/M: $MODES | G: $MODES_G | KDA_PLUGIN_PD=$KDA_PLUGIN_PD SMALL_H=${KDA_PLUGIN_SMALL_H:-0}" | tee "$OUT/f0_arms.txt"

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
    grep -q '"installed": true' "$OUT/f0_cache.txt" || echo "!! cache NOT installed: every kernel compiles on first use (minutes each)"
fi
CA=(); [ -n "$CACHES" ] && CA=(--cache "$CACHES")
RES_M=${F0_RES_M:-150}; RES_G=${F0_RES_G:-200}     # soft reserves for the later phases (dropped before an earlier phase is skipped)
RES_X=0; [[ ",$PHASES," == *",X,"* ]] && [ -n "${F0_EXTRA:-}" ] && RES_X=${F0_X_RESERVE:-0}   # hard: EG's slot is always kept
MIN_S=${F0_MIN_S:-100}
has() { [[ ",$PHASES," == *",$1,"* ]]; }
budget() {    # budget <soft reserve s> -> seconds for this phase (priority = order E, G, M: soft reserves drop first), 0 = skip
    local t=$(( $(left) - RES_X - $1 - 20 ))
    [ "$t" -lt "$MIN_S" ] && t=$(( $(left) - RES_X - 20 ))
    [ "$t" -lt "$MIN_S" ] && t=0
    echo $t
}

if has E; then
    R=0; has G && R=$(( R + RES_G )); has M && R=$(( R + RES_M ))
    T=$(budget $R)
    if [ "$T" -eq 0 ]; then phase "E SKIPPED ($(left) s left)"; echo "SKIP E $(left)" >> "$OUT/f0_skipped.txt"; else
    phase "E eager TTFT + op share (opshare.py): $MODES, $SCEN_E, $REPS reps, budget ${T}s"
    run "$T" "$OUT/f0_E.log" e2e/opshare.py --model stage/kimi48_cfg --label kimi48 --out "$OUT/os_kimi48_tp${TP}.jsonl" --modes "$MODES" \
        --scen "$SCEN_E" --reps "$REPS" --gpu-mem "$GMEM" --deadline $(( $(date +%s) + T - 30 )) --keep-trace chunk8k "${CA[@]}" "${TINY[@]}"
    echo "rc $? (E)" | tee -a "$OUT/f0_rc.txt"; check_log "$OUT/f0_E.log" E
    fi
fi
if has G; then
    R=0; has M && R=$RES_M
    T=$(budget $R)
    if [ "$T" -eq 0 ]; then phase "G SKIPPED ($(left) s left)"; echo "SKIP G $(left)" >> "$OUT/f0_skipped.txt"; else
    phase "G graph regime TTFT (vllm_model.py --regime graph, ${F0_ATTN:-CUTLASS_MLA}): $MODES_G, $SCEN_G, budget ${T}s"
    run "$T" "$OUT/f0_G.log" e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/f0_graph.jsonl" --regime graph --modes "$MODES_G" \
        --scen "$SCEN_G" --reps "$REPS" --gpu-mem "$GMEM" --deadline $(( $(date +%s) + T - 30 )) --first-free 1 \
        --attn-backend "${F0_ATTN:-CUTLASS_MLA}" "${CA[@]}" "${TINY[@]}"
    echo "rc $? (G)" | tee -a "$OUT/f0_rc.txt"; check_log "$OUT/f0_G.log" G
    [ "$DRY" != 1 ] && grep '"kind": "meta"' "$OUT/f0_G.log" | grep -o '"graph": {.*' | cut -c1-700
    fi
fi
if has M; then
    T=$(budget 0)
    if [ "$T" -eq 0 ]; then phase "M SKIPPED ($(left) s left)"; echo "SKIP M $(left)" >> "$OUT/f0_skipped.txt"; else
    phase "M eager mixed decode + prefill steps (vllm_model.py --chunk $CHUNK --sync-sched, ${F0_ATTN:-CUTLASS_MLA}): $MODES, $SCEN_M, budget ${T}s"
    run "$T" "$OUT/f0_M.log" e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/f0_mixed.jsonl" --regime eager --modes "$MODES" \
        --scen "$SCEN_M" --reps "$REPS" --chunk "$CHUNK" --sync-sched --gpu-mem "$GMEM" --deadline $(( $(date +%s) + T - 30 )) --first-free 1 \
        --attn-backend "${F0_ATTN:-CUTLASS_MLA}" "${CA[@]}" "${TINY[@]}"      # decodes run MLA decode: FLASHINFER_MLA's JIT needs ninja (gt1)
    echo "rc $? (M)" | tee -a "$OUT/f0_rc.txt"; check_log "$OUT/f0_M.log" M
    fi
fi
if [[ ",$PHASES," == *",X,"* ]] && [ -n "${F0_EXTRA:-}" ]; then
    T=$(( $(left) - 15 ))
    if [ "$T" -lt 60 ]; then phase "X SKIPPED ($(left) s left)"; echo "SKIP X $(left)" >> "$OUT/f0_skipped.txt"; else
    phase "X extra phase $F0_EXTRA (budget ${T}s)"
    if [ "$DRY" = 1 ]; then echo "DRY: bash $F0_EXTRA"; else
        ( DEADLINE_EPOCH=$(( $(date +%s) + T )) F0_TP=$TP PYV=$PYV OUT=$OUT timeout -k 20 "$T" bash "$F0_EXTRA" ) > "$OUT/f0_X.log" 2>&1
        echo "rc $? (X)" | tee -a "$OUT/f0_rc.txt"; tail -20 "$OUT/f0_X.log"
    fi
    fi
fi

phase "report"
if [ "$DRY" != 1 ]; then
    # only opshare's files (os_*.jsonl): vllm_model.py's f0_mixed / f0_graph records have another schema (R1: KeyError 'T')
    $PYV e2e/opshare_report.py $(ls "$OUT"/os_*.jsonl 2>/dev/null | grep -v "_rows.jsonl") > "$OUT/f0_opshare_report.md" 2>&1
    echo "opshare report rc $?"; head -60 "$OUT/f0_opshare_report.md"
fi
