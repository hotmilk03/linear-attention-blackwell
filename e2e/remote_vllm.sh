#!/bin/bash
# A (e2e10): vLLM 0.33.0 on a rented B200.  Layout: /root/fq/kda-b200 (this repo), /root/fq/flash-linear-attention (fla source), the Kimi-Linear
# config in /root/fq/kda-b200/stage/kimi48_cfg, outputs in /root/fq/out.
#   M: whole-model prefill of Kimi-Linear-48B TP1 (dummy weights), vLLM's Triton KDA prefill vs ours (e2e/vllm_model.py, check pass first)
#   S: KDA sublayers, sweep f: ours vs vLLM's Triton prefill and FlashKDA (e2e/run_sweep.py), until the deadline
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1500 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] vllm: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* sub* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -8; }
trap 'pack; echo "REMOTE DONE"' EXIT
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
timeout 900 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/sv_pip.log" 2>&1
# kda_b200's kernel cache is keyed on these pins (kda_b200/jit.py BOX_PINS); vLLM 0.33.0 ships cutlass-dsl 4.8.0
timeout 600 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
    "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
    einops >> "$OUT/sv_pip.log" 2>&1
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'tvm-ffi', m.version('apache-tvm-ffi'))" 2>&1 | tail -1 | tee "$OUT/vm_env.txt"
$PYV -c "import vllm._flashkda_C; print('flashkda ext ok')" 2>&1 | tail -1 | tee -a "$OUT/vm_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
K=/root/fq/kda-b200; cd $K
CACHES=$(ls stage/kda_b200_cache.tgz stage/kda_b200_e2e_cache.tgz 2>/dev/null | paste -sd,)

if [ -n "${VM_DIAG:-}" ]; then
    phase "D dump one B = 1 and one B = 8 KDA call from vLLM, then ours / k8dhs / fla vs vLLM Triton on them (e2e/vllm_diag.py)"
    KDA_DUMP=/root/kda_dump timeout 400 $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_dump.jsonl" --modes ours \
        --reps 1 --scen chunk2k,mix8k --cache "$CACHES" > "$OUT/vm_dump.log" 2>&1
    echo "rc $?"; ls -la /root/kda_dump_* 2>&1 | tail -3
    timeout $(( END - $(date +%s) - 60 )) $PYV -u e2e/vllm_diag.py /root/kda_dump_B1.pt /root/kda_dump_B8.pt --cache "$CACHES" 2>&1 \
        | grep '^{' | tee "$OUT/vm_diag.jsonl" | cut -c1-900
    exit 0
fi

phase "M whole-model prefill, Kimi-Linear-48B TP1, dummy weights"
timeout $(( END - $(date +%s) - ${VM_TAIL:-420} )) $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_model.jsonl" --modes vllm,ours --check \
    --reps 5 --cache "$CACHES" --deadline $(( END - ${VM_TAIL:-420} - 60 )) > "$OUT/vm_model.log" 2>&1
echo "rc $?"; grep '"kind"' "$OUT/vm_model.log" | tail -8

if [ -n "${VM_CHUNK:-}" ] && [ $(( END - $(date +%s) )) -gt 300 ]; then
    phase "M2 whole-model prefill with vLLM's chunked prefill (max_num_batched_tokens ${VM_CHUNK}): chunks carry an initial state"
    timeout $(( END - $(date +%s) - 90 )) $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_model_chunk.jsonl" --modes vllm,ours \
        --check --reps 5 --chunk "$VM_CHUNK" --scen chunk16k,long32k --cache "$CACHES" --deadline $(( END - 120 )) > "$OUT/vm_model_chunk.log" 2>&1
    echo "rc $?"; grep '"kind"' "$OUT/vm_model_chunk.log" | tail -5
fi
[ -n "${VM_ONLY:-}" ] && exit 0

phase "S sublayers, sweep f (ours vs vLLM Triton / FlashKDA)"
$PYV -u e2e/run_sweep.py --sweep f --out "$OUT" --cache "$CACHES" --deadline $(( END - 60 )) 2>&1 | tail -20
$PYV e2e/summarize.py "$OUT" > "$OUT/e2e_summary.txt" 2>&1; head -80 "$OUT/e2e_summary.txt"
