#!/bin/bash
# ptx1 (12-05): FlashInfer backend="ptx" (NVlabs kda-for-kda static PTX; FlashInfer ships it SM103a-only, sota/ptx_b200.py retargets it
#   to sm_100a at run time) vs our routed arm vs inst (+ frost at 1x8K) on one B200; PREREG results/ptx1/PREREG_PTX1.md.
#   bench/ptx_cmp.py over bench/ptx1.json: H96 / H64 x {1x8192, 8x1024, mix64 (INT21 lengths rounded to 64), INT21 mixed} + 1x16384 H64;
#   same inputs, same rounds, CUDA graphs, FP64 precision.  Three processes (a crash or hang in one leaves the others), deadline-aware.
#   Runs from the repo copy PX_REPO (default /root/fq/kda-px: a copy of .wt/kda-e2e with the px cache, see below); env
#   /root/vl as axes1 / e2e20 (made here if missing), so it can run alone or after another phase of the same box.  ~5 min.
#   Job wrapper (bundle: .wt/kda-e2e/{kda_b200,e2e,bench,tests,sota} + .wt/kda-e2e/runs/px1/kda_b200_px_cache.tgz, or else
#   kda-b200/stage/kda_b200_ax_{ab,c,de}_cache.tgz):
#     mkdir -p /root/fq/kda-px/stage && cp -r /root/fq/.wt/kda-e2e/. /root/fq/kda-px/
#     PX_REPO=/root/fq/kda-px DEADLINE_EPOCH=$(( $(date +%s) + 360 )) bash /root/fq/kda-px/e2e/remote_ptx1.sh
set -u
K=${PX_REPO:-/root/fq/kda-px}
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 360 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] ptx1: $* #####"; }
trap 'cd "$OUT" && tar czf px_out.tgz px_* 2>/dev/null; ls -la "$OUT" | tail -12; echo "PTX1 DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/px_smi.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
PYV=/root/vl/bin/python
if ! $PYV -c "import torch, flashinfer, cutlass" >/dev/null 2>&1; then
    phase "0 env /root/vl (as axes1 / e2e20: vllm 0.33.0 + the kda_b200 pins)"
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/px_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/px_pip.log" 2>&1
fi
$PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'tvm-ffi', m.version('apache-tvm-ffi'))" 2>&1 | tail -1 | tee "$OUT/px_env.txt"
# own JIT dirs: the ptx cubins (FLASHINFER_KDA_PTX_CACHE_DIR defaults under the JIT dir), the tvm-ffi host shims and our cache install
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache_px PYTHONUNBUFFERED=1 FLASHINFER_WORKSPACE_BASE=/root/fiws_px \
    TVM_FFI_CACHE_DIR=/root/fiws_px/tvm_ffi
mkdir -p /root/fiws_px
phase "ptx toolchain: ptxas >= 13.2, c++, ninja, libcuda to link the host shim"
# ptxas: FlashInfer's own lookup (FLASHINFER_KDA_PTXAS, then the env's nvidia/cu13/bin/ptxas: humming-kernels[cu13] pulls nvidia-cuda-nvcc,
# 13.5.37 in our local copy of this env); else the 13.5.37 wheel into /root/px_nvcc, outside the env
PTXAS=$($PYV -c "import flashinfer.kda_kernels.ptx.static_runtime as SR
try: print(SR._ptxas()[0])
except RuntimeError: print('')" 2>/dev/null | tail -1)
if [ -z "$PTXAS" ]; then
    timeout 180 uv pip install --python $PYV --target /root/px_nvcc -q --no-deps "nvidia-cuda-nvcc==13.5.37" >> "$OUT/px_pip.log" 2>&1
    export FLASHINFER_KDA_PTXAS=/root/px_nvcc/nvidia/cu13/bin/ptxas
    PTXAS=$FLASHINFER_KDA_PTXAS
fi
echo "ptxas $PTXAS: $($PTXAS --version 2>&1 | grep -o 'release [0-9.]*')" | tee "$OUT/px_tools.txt"
# ninja alone on PATH (not the whole env bin: e2e17), for tvm-ffi's shim build
mkdir -p /root/px_bin
[ -x /root/vl/bin/ninja ] || timeout 120 uv pip install --python $PYV -q ninja >> "$OUT/px_pip.log" 2>&1
ln -sf /root/vl/bin/ninja /root/px_bin/ninja
export PATH=/root/px_bin:$PATH
command -v c++ >/dev/null 2>&1 || { timeout 180 apt-get install -y -q g++ > /dev/null 2>&1 || true; }
ldconfig -p | grep -q "libcuda.so " || export LIBRARY_PATH=/usr/local/cuda/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}
echo "c++ $(command -v c++) ninja $(command -v ninja) LIBRARY_PATH ${LIBRARY_PATH:-}" | tee -a "$OUT/px_tools.txt"
cd "$K" || exit 1
# kda_b200_px_cache.tgz = the ax caches + the k8 / k8dhs / k8bet kernels of these rows (5090 spoofed B200, tools/precompile.py --cells=abl
# --ladders=bench/ptx1.json); without it the missing kernels compile on the box (minutes)
PXC=$(ls stage/kda_b200_px_cache.tgz runs/px1/kda_b200_px_cache.tgz 2>/dev/null | head -1)
CACHES=${PXC:-stage/kda_b200_ax_ab_cache.tgz,stage/kda_b200_ax_c_cache.tgz,stage/kda_b200_ax_de_cache.tgz}
echo "caches: $CACHES"
phase "offline gate on the box's ptxas (4 programs, sm_100a vs sm_103a: registers, spills, SASS opcodes)"
timeout 60 $PYV sota/ptx_b200.py --gate > "$OUT/px_gate.jsonl" 2>&1
cut -c1-300 "$OUT/px_gate.jsonl"
# P1 the headline cells; P2 the B > 1 cells (8x1K: INT21 canonical, mix64: generic plan); P3 16K + the INT21 mixed lengths
i=0
for rows in "1x8192:96,1x8192:64" "8x1024:96,8x1024:64,mix64:96,mix64:64" "1x16384:64,int21mix:96,int21mix:64"; do
    i=$(( i + 1 ))
    [ "$(left)" -lt 50 ] && { echo "deadline: skip P$i ($rows)"; continue; }
    phase "P$i $rows"
    timeout $(( $(left) - 15 )) $PYV -u bench/ptx_cmp.py --rows "$rows" --cache "$CACHES" --rounds 15 --reps 20 --deadline $(( END - 40 )) \
        --out "$OUT/px_p$i.jsonl" > "$OUT/px_p$i.log" 2>&1
    echo "P$i rc $?"
    grep -E "^\| |^## |^ROW |^truth|Error|error|Traceback" "$OUT/px_p$i.log" | grep -v "cute_dsl_core" | head -60
done
