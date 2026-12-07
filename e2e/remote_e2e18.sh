#!/bin/bash
# e2e18 (ready, not run): one B200 box, vLLM 0.33.0 venv /root/vl.  PREREG results/e2e15/PREREG_E2E18.md.
#   M1  whole-model Kimi-Linear-48B TP1 (dummy weights): vllm, ours (copy+graph, remap into own z), ours:eager (no copies), sota:inst
#       (FlashInfer cute-dsl-persistent, eager on vLLM's tensors); check pass per mode at q / k / v / h0 x 1024
#   H   e2e/hybrid_diag.py: the hybrid route's small-input error, lever ladder x magnitude sweeps (fla reference)
#   M2  the same with TIRx (best B = 1 SOTA at H32), TIRx env, B = 1 scenarios
#   S   sweep g (L1): unaligned batches / prompts, ours vs ours:pad64 vs the SOTA set, until the deadline
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1200 ))}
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
    einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/sv_pip.log" 2>&1     # FROST: the scoreboard's cudnn-frontend (e2e14: vLLM's own broke the adapter)
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'tvm-ffi', m.version('apache-tvm-ffi'))" 2>&1 | tail -1 | tee "$OUT/vm_env.txt"
# ninja stays OFF the global PATH: on PATH from the start, vLLM's FlashInfer MoE downloads cubins (e2e17: 13 min).  The plugin puts
# /root/vl/bin on PATH at its first Cake call (vllm_kda._ninja_on_path); the C warm and the sweep get it explicitly below.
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

phase "C Cake JIT warm (one small exact-gate call; its build time and error, if any)"
PATH=/root/vl/bin:$PATH timeout 600 $PYV -u - <<'PY' 2>&1 | tail -5
import time, torch, sys
sys.path.insert(0, "e2e"); sys.path.insert(0, ".")
from ops import _FI
T, H, D = 2048, 32, 128
mk = lambda *s: torch.randn(*s, device="cuda").bfloat16()
q, k, v, g = (mk(1, T, H, D) for _ in range(4)); beta = mk(1, T, H)
A = torch.log(torch.empty(H, device="cuda").uniform_(1, 16)); dt = torch.zeros(H * D, device="cuda")
st = torch.zeros(1, H, D, D, device="cuda")
t = time.time()
for be in ("cake/pool16",):
    try:
        a = _FI(be, q, k, v, g, beta, A, dt, st, [T], "softplus"); torch.cuda.synchronize(); print("cake ok", be, round(time.time() - t, 1), "s")
    except Exception as ex:
        print("cake FAIL", be, type(ex).__name__, str(ex)[:400])
PY

phase "M1 whole-model prefill TP1: vllm / ours / Cake on the model's exact unbounded gate (+g)"
timeout $(( $(left) - 300 )) $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_model.jsonl" --gpu-mem 0.7 \
    --modes vllm,ours,fi:cake/pool16+g --check --check-scale 1024 --reps 5 \
    --scen chunk2k,chunk8k,chunk16k,one2000,one8100,one16100,mixu8k,pack16u,long32k --cache "$CACHES" \
    --deadline $(( END - 330 )) > "$OUT/vm_model.log" 2>&1
echo "rc $?"; grep '"kind": "scen"' "$OUT/vm_model.log" | cut -c1-400

phase "S sweep g4 (B = 1 unaligned cells: Cake CP / k32 vs pad64k), until the deadline"
PATH=/root/vl/bin:$PATH $PYV -u e2e/run_sweep.py --sweep g4 --out "$OUT" --cache "$CACHES" --deadline $(( END - 45 )) 2>&1 | tail -12
$PYV e2e/summarize.py "$OUT" > "$OUT/e2e_summary.txt" 2>&1; head -60 "$OUT/e2e_summary.txt"
