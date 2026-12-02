#!/bin/bash
# TIRx (FlashInfer backend="tirx") on a B200 box, on top of the kda_b200 environment (torch 2.9.1, flashinfer 0.7.2.post1,
# apache-tvm-ffi 0.1.15.post1).  Adds apache-tvm 0.27.0 and tirx-kernels 0.1.0 (vendor/ wheel = mlc-ai/tirx-kernels @ c4b700e,
# Apache-2.0 / BSD-3 / MIT, licenses inside the wheel), and a prebuilt JIT cache (sm_100a, tvm-ffi 0.1.15, CUDA 13.0.48 headers).
#   source sota/install_tirx.sh; tirx_install   (once)   then   tirx_env   (in every shell that runs backend="tirx")
# Env: PY (python of the environment, default /root/fib/bin/python), TIRX_HOME (default /root/tirx).
TIRX_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-/root/fib/bin/python}
TIRX_HOME=${TIRX_HOME:-/root/tirx}
TIRX_EXPECT_FP=75f9e4b6f7fce921                                  # compiler fingerprint of the prebuilt cache

tirx_env() {
    local site
    site=$("$PY" -c "import site; print(site.getsitepackages()[0])")
    export CUDA_PATH=$TIRX_HOME/cuda                             # TVM: version.txt + include dirs (NVRTC mode)
    export FLASHINFER_WORKSPACE_BASE=$TIRX_HOME/jit              # FlashInfer JIT dir -> .cache/flashinfer/0.7.2.post1/100a
    export FLASHINFER_CUDA_ARCH_LIST=10.0a FI_NVRTC13=1
    export LD_LIBRARY_PATH=$site/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
    unset TVM_CUDA_COMPILE_MODE TVM_CUDA_PTXAS_REG_LEVEL TVM_CUDA_PTXAS_EXTRA_OPTS TVM_CUDA_NVRTC_EXTRA_OPTS 2>/dev/null || true
}

tirx_install() {
    command -v uv >/dev/null 2>&1 || { echo "tirx: needs uv"; return 1; }
    timeout 600 uv pip install --python "$PY" -q "apache-tvm==0.27.0" "apache-tvm-ffi==0.1.15.post1" "nvidia-cuda-cccl==13.0.50" \
        || { echo "tirx: apache-tvm install failed"; return 1; }
    uv pip install --python "$PY" -q --no-deps "$TIRX_DIR/vendor/tirx_kernels-0.1.0-py3-none-any.whl" || return 1
    local site inc cu
    site=$("$PY" -c "import site; print(site.getsitepackages()[0])")
    inc=$site/nvidia/cu13/include; cu=$TIRX_HOME/cuda
    [ -f "$inc/cuda_runtime.h" ] && [ -f "$inc/cccl/cuda/std/cstdint" ] || { echo "tirx: pip CUDA headers missing under $inc"; return 1; }
    mkdir -p "$cu/targets/$(uname -m)-linux" "$TIRX_HOME/jit"
    ln -sfn "$inc" "$cu/include"
    ln -sfn "$inc" "$cu/targets/$(uname -m)-linux/include"
    echo "CUDA Version 13.0.48" > "$cu/version.txt"              # the prebuilt cache's toolkit (part of its key)
    tar xzf "$TIRX_DIR/vendor/tirx_jitcache_sm100a_ffi115.tar.gz" -C "$TIRX_HOME/jit"
    tirx_env
    "$PY" - "$TIRX_EXPECT_FP" <<'PYEOF'
import sys, tvm
from flashinfer.kda_kernels.tirx import cache
fp = cache._compiler_fingerprint()[:16]
print("tirx: tvm cuda", tvm.runtime.enabled("cuda"), "| fingerprint", fp, "(prebuilt cache hit)" if fp == sys.argv[1] else "(cache miss: compiles on first use)")
sys.exit(0 if tvm.runtime.enabled("cuda") else 3)
PYEOF
}
