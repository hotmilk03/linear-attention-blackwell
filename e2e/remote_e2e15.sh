#!/bin/bash
# e2e15 (12-04): one B200 box, vLLM 0.33.0 venv /root/vl.  PREREG results/e2e15/PREREG_E2E15.md.
#   M1  whole-model Kimi-Linear-48B TP1 (dummy weights): vllm, ours (copy+graph, remap into own z), ours:eager (no copies), sota:inst
#       (FlashInfer cute-dsl-persistent, eager on vLLM's tensors); check pass per mode at q / k / v / h0 x 1024
#   H   e2e/hybrid_diag.py: the hybrid route's small-input error, lever ladder x magnitude sweeps (fla reference)
#   M2  the same with TIRx (best B = 1 SOTA at H32), TIRx env, B = 1 scenarios
#   S   sweep g (L1): unaligned batches / prompts, ours vs ours:pad64 vs the SOTA set, until the deadline
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1500 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e14: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* sub* hd_* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins) + TIRx"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
timeout 900 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/sv_pip.log" 2>&1
timeout 600 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
    "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
    einops "nvidia-cudnn-frontend==1.32.0" >> "$OUT/sv_pip.log" 2>&1     # FROST: the scoreboard's cudnn-frontend (e2e14: vLLM's own broke the adapter)
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'tvm-ffi', m.version('apache-tvm-ffi'))" 2>&1 | tail -1 | tee "$OUT/vm_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
K=/root/fq/kda-b200; cd $K
CACHES=$(ls stage/kda_b200_cache.tgz stage/kda_b200_e2e_cache.tgz stage/kda_b200_e2e2_cache.tgz 2>/dev/null | paste -sd,)
# TIRx into the same venv (apache-tvm + the vendored wheel); its prebuilt JIT cache also under the default FlashInfer base, so a TIRx
# process can keep vLLM's FlashInfer JIT dir (M2 sets only CUDA_PATH / NVRTC from tirx_env)
export PY=$PYV TIRX_HOME=/root/tirx
source sota/install_tirx.sh
( tirx_install 2>&1 | tail -2 ) || echo "   TIRx install failed"
tar xzf sota/vendor/tirx_jitcache_sm100a_ffi115.tar.gz -C /root 2>/dev/null || true
unset CUDA_PATH FLASHINFER_WORKSPACE_BASE FLASHINFER_CUDA_ARCH_LIST FI_NVRTC13

ALL=chunk2k,chunk8k,chunk16k,long32k,pack16x1k,mix8k,one2000,one8100,one16100,one32700,mixu8k,pack16u
phase "M1 whole-model prefill TP1: vllm / ours (v3: fused pack + pad64) / ours:nopad / every SOTA arm with the same copy + graph (+g)"
timeout $(( $(left) - 660 )) $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_model.jsonl" \
    --modes vllm,ours,ours:nopad,sota:frost+g,sota:auto+g,sota:smallbh_fp32+g,sota:inst+g,fi:cake/pool16+g \
    --check --check-scale 1024 --reps 5 --scen $ALL --cache "$CACHES" --deadline $(( END - 720 )) > "$OUT/vm_model.log" 2>&1
echo "rc $?"; grep '"kind": "scen"' "$OUT/vm_model.log" | cut -c1-400

if [ "$(left)" -gt 400 ]; then
    phase "M2 whole-model prefill TP1 with TIRx (+g), B = 1 scenarios"
    ( export CUDA_PATH=$TIRX_HOME/cuda FLASHINFER_CUDA_ARCH_LIST=10.0a FI_NVRTC13=1
      site=$($PYV -c "import site; print(site.getsitepackages()[0])"); export LD_LIBRARY_PATH=$site/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
      timeout $(( $(left) - 200 )) $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_model_tirx.jsonl" --modes vllm,ours,sota:tirx+g \
        --check --check-scale 1024 --reps 5 --scen chunk2k,chunk8k,chunk16k,long32k,one2000,one8100,one16100,one32700 --cache "$CACHES" \
        --deadline $(( END - 230 )) > "$OUT/vm_model_tirx.log" 2>&1
      echo "rc $?" )
    grep '"kind": "scen"' "$OUT/vm_model_tirx.log" | cut -c1-400
fi

phase "S sweep g2 (L1 cells: ours:pad64 with the fused layout, FROST, Cake CP, k32 arms), until the deadline"
$PYV -u e2e/run_sweep.py --sweep g2 --out "$OUT" --cache "$CACHES" --deadline $(( END - 45 )) 2>&1 | tail -12
$PYV e2e/summarize.py "$OUT" > "$OUT/e2e_summary.txt" 2>&1; head -60 "$OUT/e2e_summary.txt"
