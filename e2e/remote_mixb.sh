#!/bin/bash
# mixb (12-06, prepared, NOT enqueued): bucketed v3 keys + the mixs re-run (b200r6's M was void) + the split threshold, one B200, <= 6 min
# remote (DEADLINE_EPOCH default start + 360 s; Verda spot $4.03/h -> < $1 with boot / teardown).  ksc/plan/e2e/MIX_SPLIT.md §10-§13,
# PREREG results/mixb/PREREG_MIXB.md.  Tree: branch e2e-kda at the commit named in the PREREG; stage/: kda_b200_mixs_cache.tgz (the
# 4fcd788 generator sources, unchanged since), kimi48_cfg.
#   M  Kimi-Linear-48B TP1 whole model (dummy weights, eager, sync scheduling), chunk 8192, modes vllm / ours / ours:nosplit /
#      ours:nobucket, --check (check-scale 1024), 3 reps, in this order: mixj_d64 (churn, new raw lens every rep: the bucket A / B), mix_d64, mixc_d64 (churn,
#      lens repeat across reps: bucket control), mix_d16, mix_d128 (the b200r6 M scenarios, void there).  MLA decode on CUTLASS_MLA (compiled into
#      vLLM's _C; b200r6: FLASHINFER_MLA's decode fetched trtllm-gen cubins for 168 s, then needed ninja); an init failure retries once on
#      TRITON_MLA (the 5090-validated path).  The venv bin (ninja) goes on PATH after LLM() (--ninja-after-llm; the MoE is fixed by then).
#   R  tests/bucket.py dry --real: bucketed vs raw-key calls bitwise (o, final state; eager and graph) on the real kernels, if >= 60 s left
#   B' tests/bucket.py bench: carry-over balanced microbench (vllm / ours (rule fit) / ours[min] (always split) / ours:nosplit) at the 2K
#      cells the threshold was fitted on + an n = 0 control, if >= 45 s left
# Vast hazard (e2e17): every PATH dir holding ninja is dropped before vLLM starts; M is void without "Using TRITON Unquantized MoE backend".
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 360 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] mixb: $* #####"; }
pack() { cd "$OUT" && tar czf mixb_out.tgz $(ls mixb_* 2>/dev/null | grep -v mixb_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -14; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
nonj() {      # PATH without any ninja (as remote_mixs.sh)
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
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/mixb_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
UV=$(command -v uv || echo $HOME/.local/bin/uv)
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- M would be void"; exit 3; fi
echo "ninja on PATH: none" | tee "$OUT/mixb_path.txt"; echo "PATH=$PATH" >> "$OUT/mixb_path.txt"

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins + ninja IN the venv, not on PATH)"
PYV=/root/vl/bin/python
if ! $PYV -c "import vllm, flashinfer, cutlass" >/dev/null 2>&1; then
    timeout 300 $UV venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 $UV venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 $UV pip install --python $PYV -q vllm==0.33.0 > "$OUT/mixb_pip.log" 2>&1
    timeout 400 $UV pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/mixb_pip.log" 2>&1
fi
[ -x /root/vl/bin/ninja ] || timeout 120 $UV pip install --python $PYV -q ninja >> "$OUT/mixb_pip.log" 2>&1   # an existing env without it
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/mixb_env.txt"
echo "venv ninja: $(ls /root/vl/bin/ninja 2>/dev/null || echo MISSING); PATH ninja: $(command -v ninja || echo none)" | tee -a "$OUT/mixb_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
K=/root/fq/kda-b200; cd $K
git rev-parse --short HEAD 2>/dev/null | tee "$OUT/mixb_rev.txt"
CACHES=${MIXB_CACHE:-stage/kda_b200_mixs_cache.tgz}
$PYV - "$CACHES" <<'PY' 2>&1 | tail -2 | tee "$OUT/mixb_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:400])
PY
grep -q '"installed": true' "$OUT/mixb_cache.txt" || echo "!! cache NOT installed: every kernel compiles on first use (minutes each)"

run_m() {     # tag attn_backend
    MT=$(( $(left) - 70 )); [ "$MT" -lt 120 ] && { echo "skip M $1: $(left) s left"; return 1; }
    timeout $MT $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/mixb_$1.jsonl" --gpu-mem 0.7 --sync-sched \
        --modes vllm,ours,ours:nosplit,ours:nobucket --check --check-scale 1024 --reps 3 --chunk 8192 \
        --scen ${MIXB_SCEN:-mixj_d64,mix_d64,mixc_d64,mix_d16,mix_d128} --cache "$CACHES" --attn-backend $2 --ninja-after-llm \
        --deadline $(( END - 75 )) > "$OUT/mixb_$1.log" 2>&1
    echo "rc $?"
    if grep -q "Using TRITON Unquantized MoE backend" "$OUT/mixb_$1.log"; then echo "MoE backend: TRITON (ok)";
    else echo "!! no 'Using TRITON Unquantized MoE backend' in the log: M $1 VOID"; grep -i "MoE backend" "$OUT/mixb_$1.log" | head -3; fi
    grep -h "attention backend\|Building JIT module\|cubin_loader" "$OUT/mixb_$1.log" | cut -c1-220 | head -4
    grep '"kind": "scen"' "$OUT/mixb_$1.log" | cut -c1-900
    grep -q '"kind": "meta"' "$OUT/mixb_$1.jsonl" 2>/dev/null       # 0: the engine came up
}
phase "M Kimi-Linear-48B TP1, chunk 8192: vllm / ours / ours:nosplit / ours:nobucket, MLA decode CUTLASS_MLA"
if ! run_m m8k CUTLASS_MLA; then
    grep -i "error\|Traceback" "$OUT/mixb_m8k.log" | tail -4 | cut -c1-300
    phase "M retry: the engine did not come up on CUTLASS_MLA -> TRITON_MLA"
    run_m m8k_triton TRITON_MLA || true
fi

phase "R bucketed vs raw keys bitwise on the real kernels (tests/bucket.py dry --real)"
if [ "$(left)" -ge 60 ]; then
    timeout $(( $(left) - 40 )) $PYV -u tests/bucket.py dry --real --cache "$CACHES" --out "$OUT/mixb_real.json" > "$OUT/mixb_real.log" 2>&1
    echo "rc $?"; grep "^FAIL\|^BUCKET" "$OUT/mixb_real.log" | cut -c1-250 | tail -12
else echo "skip R: $(left) s left"; fi

phase "B' balanced microbench at the threshold's cells (tests/bucket.py bench)"
if [ "$(left)" -ge 45 ]; then
    timeout $(( $(left) - 25 )) $PYV -u tests/bucket.py bench --cache "$CACHES" --cells 32:2048:0,32:2048:16,16:2048:16,16:2048:64,32:2048:64 \
        --rounds 4 --reps 20 --out "$OUT/mixb_bench.jsonl" > "$OUT/mixb_bench.log" 2>&1
    echo "rc $?"; cut -c1-400 "$OUT/mixb_bench.jsonl"
else echo "skip B': $(left) s left"; fi
