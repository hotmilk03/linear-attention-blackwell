#!/bin/bash
# mixs (12-05, prepared, NOT run): the plugin's mixed decode + prefill split on one B200 (ksc/plan/e2e/MIX_SPLIT.md, PREREG
# results/mixs/PREREG_MIXS.md).  KDA_PLUGIN_SPLIT=1 (default) runs a mixed call's 1-token sequences on vLLM's own recurrent op and only the
# prefill through ours; MODE 'ours:nosplit' is the old behaviour (decodes padded to 64 inside our varlen call) in the same process.
#   B  tests/mix_split.py bench: one mixed call [1] * n + [N] (vLLM-like tensors), H 32 / 16, N 8192 / 2048, n 0 / 16 / 64 / 128 / 512;
#      modes vllm / ours / ours:nosplit alternating, CUDA events around 20 back-to-back calls x 5 rounds (the per-layer model, priced)
#   M  Kimi-Linear-48B TP1 whole model (dummy weights, eager, sync scheduling), vllm_model.py mix_d16 / mix_d64 / mix_d128 / mixc_d64
#      (+ mix_d512 if time) at --chunk 8192: n decoding requests + one long prompt in 8192 - n token chunks; --check (per-call o / state
#      of ours / ours:nosplit vs vLLM's original, the split's short half on the model's exact gate), then 3 reps; per mode the median
#      mixed-step time (= the ITL of those steps); M2 the same at --chunk 2048 if time is left
# Vast hazard: with ninja on the box's default PATH, vLLM's FlashInfer is 'available' (vllm/utils/flashinfer.py:94-104: no cubin package ->
# needs nvcc + ninja on PATH) and the TRTLLM MoE is picked and JIT-built for minutes (e2e17).  Every PATH dir holding ninja is dropped
# (a system dir is replaced by a symlink mirror without ninja) before any vLLM start, and M asserts "Using TRITON Unquantized MoE backend".
# b200r6 (12-06): M / M2 died at the first decode step -- vLLM's default MLA decode backend FLASHINFER_MLA fetched trtllm-gen cubins
# (168 s) and then JIT-built with ninja (FileNotFoundError: 'ninja').  M now runs MLA on CUTLASS_MLA (compiled into vLLM's _C; same
# backend for every mode, recorded in meta; an init failure retries on TRITON_MLA), the venv gets the ninja package (not on PATH), and
# vllm_model.py --ninja-after-llm puts the venv bin on PATH right after LLM() (the MoE choice is fixed by then).
# The kda_b200 cache must come from the commit under test (MIXS_CACHE, built on a 5090 by tests/mix_split.py bench --dry --precompile).
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 900 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] mixs: $* #####"; }
pack() { cd "$OUT" && tar czf mixs_out.tgz $(ls mixs_* 2>/dev/null | grep -v mixs_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
nonj() {      # PATH without any ninja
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
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/mixs_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- M would be void"; exit 3; fi
echo "ninja on PATH: none" | tee "$OUT/mixs_path.txt"; echo "PATH=$PATH" >> "$OUT/mixs_path.txt"

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins, as cpreuse; no ninja: TP1 needs no FlashInfer JIT)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
if ! $PYV -c "import vllm, flashinfer" >/dev/null 2>&1; then
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/mixs_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/mixs_pip.log" 2>&1
fi
[ -x /root/vl/bin/ninja ] || timeout 120 uv pip install --python $PYV -q ninja >> "$OUT/mixs_pip.log" 2>&1   # in the venv, not on PATH (vllm_model --ninja-after-llm)
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/mixs_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
K=/root/fq/kda-b200; cd $K
CACHES=${MIXS_CACHE:-stage/kda_b200_mixs_cache.tgz}
$PYV - "$CACHES" <<'PY' 2>&1 | tail -2 | tee "$OUT/mixs_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:400])
PY
grep -q '"installed": true' "$OUT/mixs_cache.txt" || echo "!! cache NOT installed: every kernel compiles on first use (minutes each)"

phase "B plugin microbench: one mixed call, vllm / ours (split) / ours:nosplit"
timeout $(( $(left) > 700 ? 240 : 150 )) $PYV -u tests/mix_split.py bench --cache "$CACHES" --out "$OUT/mixs_bench.jsonl" \
    > "$OUT/mixs_bench.log" 2>&1
echo "rc $?"; cut -c1-260 "$OUT/mixs_bench.jsonl"

run_m() {     # tag chunk scenarios [attn backend]
    MT=$(( $(left) - 45 )); [ "$MT" -lt 150 ] && { echo "skip $1: $(left) s left"; return; }
    timeout $MT $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/mixs_$1.jsonl" --gpu-mem 0.7 --sync-sched \
        --modes vllm,ours,ours:nosplit --check --check-scale 1024 --reps 3 --chunk $2 --scen $3 --cache "$CACHES" \
        --attn-backend ${4:-CUTLASS_MLA} --ninja-after-llm --deadline $(( END - 50 )) > "$OUT/mixs_$1.log" 2>&1
    echo "rc $?"
    if ! grep -q '"kind": "meta"' "$OUT/mixs_$1.jsonl" 2>/dev/null && [ -z "${4:-}" ]; then
        echo "engine did not come up on CUTLASS_MLA: retry $1 on TRITON_MLA"; grep -i "error" "$OUT/mixs_$1.log" | tail -2 | cut -c1-250
        run_m $1_triton $2 $3 TRITON_MLA; return
    fi
    grep -h "attention backend" "$OUT/mixs_$1.log" | head -1 | cut -c1-200
    if grep -q "Using TRITON Unquantized MoE backend" "$OUT/mixs_$1.log"; then echo "MoE backend: TRITON (ok)";
    else echo "!! no 'Using TRITON Unquantized MoE backend' in the log: $1 VOID"; grep -i "MoE backend" "$OUT/mixs_$1.log" | head -3; fi
    grep '"kind": "scen"' "$OUT/mixs_$1.log" | cut -c1-700
}
phase "M Kimi-Linear-48B TP1, mixed steps at chunk 8192: vllm / ours / ours:nosplit"
run_m m8k 8192 mix_d64,mix_d16,mix_d128,mixc_d64,mix_d512
phase "M2 the same at chunk 2048 (if time)"
run_m m2k 2048 mix_d64,mix_d16,mix_d128,mixc_d64
