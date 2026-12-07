#!/bin/bash
# cpreuse (12-05, prepared, NOT run): the plugin keeps + graphs cp / sf / ph call objects per shape (KDA_PLUGIN_REUSE=all) instead of
# rebuilding them on every layer call.  PREREG results/cpreuse/PREREG_CPREUSE.md, design ksc/plan/e2e/CP_REUSE.md.
#   R  tests/reuse.py --real: per world (cp2SJ H16 8K / 16K, sf H8 16K / 8K, ph H4 8K / 16K, route H16 2K control, cph H4 2K negative)
#      a reused call with new inputs == a fresh call on the same inputs, BITWISE (out + final state), eager and graph replay; plugin path
#      (_ours_v3, Kimi remap gate + bounded gate) rule 'all' graph replays == rule 'route' fresh calls, bitwise
#   P  e2e/plugin_host.py: 1-GPU proxy, 20-layer loop (filler 2.4 ms/layer + plugin call) at H16 8K / 16K, H8 16K, H4 8K, H16 2K under
#      rules all / route / nocp: loop ms, host us per call, construction us
#   M  (>= 2 GPUs) Kimi-Linear-48B TP2 whole model: torchrun 2 x e2e/vllm_model.py, modes vllm,ours,ours:rebuild alternating,
#      chunk8k,chunk16k,mixu8k,chunk2k, 5 reps (TTFT)
# The kda_b200 cache must be built from the commit under test (source shas: tools/precompile.py, see the PREREG); CPR_CACHE names it.
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 720 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] cpreuse: $* #####"; }
pack() { cd "$OUT" && tar czf cpr_out.tgz $(ls cpr_* vm_* 2>/dev/null | grep -v cpr_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -14; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/cpr_smi.txt" || exit 1
NG=$(nvidia-smi -L | grep -c "^GPU ")
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH      # NOT the venv bin before LLM(): e2e17 (MoE cubin download)

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins, as e2e19)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/cpr_pip.log" 2>&1
timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
    "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
    einops ninja >> "$OUT/cpr_pip.log" 2>&1
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'gpus', torch.cuda.device_count())" 2>&1 | tail -1 | tee "$OUT/cpr_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
K=/root/fq/kda-b200; cd $K
CACHES=${CPR_CACHE:-stage/kda_b200_cpreuse_cache.tgz}
$PYV - "$CACHES" <<'PY' 2>&1 | tail -2 | tee "$OUT/cpr_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:400])
PY
grep -q '"installed": true' "$OUT/cpr_cache.txt" || echo "!! cache NOT installed: every kernel compiles on first use (minutes each)"

phase "R bitwise reuse == fresh per world (real kernels)"
timeout $(( $(left) > 600 ? 240 : 150 )) $PYV -u tests/reuse.py --real --cache "$CACHES" --out "$OUT/cpr_reuse.json" > "$OUT/cpr_reuse.log" 2>&1
echo "rc $?"; grep "^FAIL\|^REUSE" "$OUT/cpr_reuse.log" | cut -c1-220

phase "P 1-GPU proxy: plugin call cost in a 20-layer loop, rules all / route / nocp"
timeout $(( $(left) > 500 ? 200 : 120 )) $PYV -u e2e/plugin_host.py --cache "$CACHES" --out "$OUT/cpr_host.jsonl" > "$OUT/cpr_host.log" 2>&1
echo "rc $?"; cut -c1-300 "$OUT/cpr_host.jsonl"

if [ "$NG" -ge 2 ] && [ "$(left)" -gt 300 ]; then
    phase "M Kimi-Linear-48B TP2 TTFT: vllm vs ours (reuse all) vs ours:rebuild (old rule), alternating"
    MT=$(( $(left) - 60 ))
    timeout $MT $PYV -m torch.distributed.run --standalone --nproc-per-node 2 e2e/vllm_model.py --model stage/kimi48_cfg \
        --out "$OUT/vm_tp2.jsonl" --gpu-mem 0.7 --modes vllm,ours,ours:rebuild --reps 5 --scen chunk8k,chunk16k,mixu8k,chunk2k \
        --cache "$CACHES" --deadline $(( END - 70 )) > "$OUT/vm_tp2.log" 2>&1
    echo "rc $?"; grep '"kind": "scen"' "$OUT/vm_tp2.log" | cut -c1-400
else
    echo "M skipped: $NG GPU(s) or $(left) s left (needs 2 GPUs and > 300 s)"
fi
