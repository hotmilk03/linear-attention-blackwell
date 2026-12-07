#!/bin/bash
# GLM-5.3-Flash boot environment on a vast B200 box (12-06; results/mtpab/PREREG_MTPAB.md, boxes mtpG1 / mtpG2 / mtpG1b / mtpG2b): `source`
# it AFTER the venv install and BEFORE LLM().  Needs PYV (the venv's python), UV, OUT (log dir), K (the kda-b200 tree holding
# stage/fi_cubins_glm.tgz); TAG (log name) and phase() are optional.  It exits the sourcing script (5 / 6 / 7) when the environment is
# not usable, so a box never boots GLM into a known failure.  Knobs: MTPAB_FIJC=0 / MTPAB_DGNVCC=0 skip a block.
# Kimi boxes do not need it (dense MLA -> --attn-backend CUTLASS_MLA; no DSA indexer).
TAG=${TAG:-glm}
# TO N cmd...: the caller's deadline-clipped `timeout -k 5` (remote_mtpab.sh), else timeout -k 5 N (clipped to END - 10 s when END is set)
command -v TO >/dev/null 2>&1 || TO() { local n=$1 l; shift; if [ -n "${END:-}" ]; then l=$(( END - $(date +%s) - 10 )); [ "$l" -lt 5 ] && l=5; [ "$n" -gt "$l" ] && n=$l; fi; timeout -k 5 "$n" "$@"; }
command -v phase >/dev/null 2>&1 || phase() { echo; echo "##### $(date -u +%H:%M:%S) glm_env: $* #####"; }
# FlashInfer AOT (12-06, boxes mtpG1 / mtpG2 void): GLM5Next (NoPE head 512) has one SM100 sparse-MLA backend, FLASHINFER_MLA_SPARSE
# (FLASHMLA_SPARSE takes head 512 on SM90 only, FA4 sparse needs rope 64), and its decode runs FlashInfer's trtllm-gen FMHA module
# fmha_gen, which JIT-builds with ninja -- kept off PATH (the MoE oracle above) -> FileNotFoundError 'ninja' in vLLM's decode-graph
# profiling.  Fix: the prebuilt fmha_gen from flashinfer-jit-cache + its sm100a provider (0.7.2.post1+cu130, sha256-pinned; part of what
# `vllm download-kernels` installs) and the FMHA cubins it loads (H512 / Qk576 *TokenSparse*, 191 files / 41.6 MiB, sha-checked by
# FlashInfer against its checksums.txt) from the bundle (stage/fi_cubins_glm.tgz -> FLASHINFER_CUBIN_DIR; a missing cubin is still
# fetched from NVIDIA's artifactory and logged as "Fetching").  No flashinfer-cubin and no ninja -> vLLM's has_flashinfer() stays False, so
# the Fp8 MoE stays TRITON as in the PREREG.  $0 check on a 5090: results/mtpab/fijc/ (job 952355: AOT .so resolved and loaded, no ninja,
# FLASHINFER_NO_DOWNLOAD=1).  MTPAB_FIJC=0 skips this (the void configuration).
if [ "${MTPAB_FIJC:-1}" = 1 ]; then
    phase "0b FlashInfer AOT fmha_gen (flashinfer-jit-cache sm100a) + staged FMHA cubins"
    W=/root/fijc; mkdir -p $W
    GH=https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.2.post1
    for fh in flashinfer_jit_cache-0.7.2.post1+cu130-cp39-abi3-manylinux_2_28_x86_64.whl:5a0a92ce56e11c19cec31948a4828b245314377eb587fe17307730b096225500 \
              flashinfer_jit_cache_sm100a-0.7.2.post1+cu130-cp39-abi3-manylinux_2_28_x86_64.whl:2d118fdb9a4a403ae22c08192830885eb27aba6d363ffa9c88758c7a51d1c126; do
        f=${fh%%:*}; h=${fh##*:}
        if ! { [ -s "$W/$f" ] && echo "$h  $W/$f" | sha256sum -c --quiet >/dev/null 2>&1; }; then
            TO 150 curl -sL --retry 2 -o "$W/$f" "$GH/$f"
            echo "$h  $W/$f" | sha256sum -c --quiet || { echo "!! $f: sha256 mismatch / download failed -- no run"; exit 5; }
        fi
    done
    TO 120 $UV pip install --python $PYV -q --no-deps "$W"/*.whl >> "$OUT/mtpab_${TAG}_pip.log" 2>&1
    mkdir -p /root/fi_cubins && tar xzf $K/stage/fi_cubins_glm.tgz -C /root/fi_cubins || { echo "!! no stage/fi_cubins_glm.tgz -- no run"; exit 5; }
    export FLASHINFER_CUBIN_DIR=/root/fi_cubins
    fichk() { TO 90 $PYV -c "
from flashinfer.jit import env
p = env.get_aot_path('fmha_gen'); n = len(list(env.FLASHINFER_CUBIN_DIR.rglob('*.cubin')))
from vllm.utils.flashinfer import has_flashinfer
h = has_flashinfer()
print('fmha_gen AOT', p, p.exists(), '| cubins', n, '| vllm has_flashinfer', h)
raise SystemExit(0 if p.exists() and n > 0 and not h else 1)" 2>&1 | grep -v "^W[0-9]\|disabled" | tail -2; return ${PIPESTATUS[0]}; }
    if ! fichk; then
        export FLASHINFER_CUDA_ARCH_LIST=10.0a; echo "   retry with FLASHINFER_CUDA_ARCH_LIST=10.0a"
        fichk || { echo "!! FlashInfer AOT fmha_gen not usable -- no run (the decode would JIT-build with ninja)"; exit 6; }
    fi
fi
# DeepGEMM nvcc (12-06, boxes mtpG1b / mtpG2b void): the DSA indexer's metadata builder (vllm/v1/attention/backends/mla/indexer.py:1747)
# JIT-compiles DeepGEMM's paged-MQA-logits scheduler whatever VLLM_USE_DEEP_GEMM says; DeepGEMM takes <CUDA_HOME>/bin/nvcc and asserts
# >= 12.9 (the image's /usr/local/cuda is 12.8).  The venv's pip nvcc (nvidia-cuda-nvcc 13.5.37, a vLLM / FlashInfer dependency) does not
# match its own runtime headers (nvidia-cuda-runtime 13.0.96: "CUDA compiler and CUDA toolkit headers are incompatible"), so nvcc / crt /
# nvvm are pinned to 13.0.88 in place and CUDA_HOME points at the venv's nvidia/cu13.  $0 check on a 5090: results/mtpab/fijc
# (job 952402: the same file set compiled and ran get_paged_mqa_logits_metadata; 952391: pip 13.5 fails, 952400: a symlinked tree fails).
# vLLM's has_flashinfer() still needs ninja, so it stays False.  MTPAB_DGNVCC=0 skips this.
if [ "${MTPAB_DGNVCC:-1}" = 1 ]; then
    phase "0c DeepGEMM nvcc: pip CUDA 13.0.88 nvcc / crt / nvvm, CUDA_HOME = the venv's nvidia/cu13"
    TO 150 $UV pip install --python $PYV -q --no-deps "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" "nvidia-nvvm==13.0.88" \
        >> "$OUT/mtpab_${TAG}_pip.log" 2>&1
    CUH=$(TO 30 $PYV -c "import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], 'cu13'))")
    NVV=$(TO 20 "$CUH/bin/nvcc" --version 2>/dev/null | grep -o "release [0-9.]*")
    echo "   CUDA_HOME $CUH: nvcc $NVV, cuda_runtime.h $([ -f "$CUH/include/cuda_runtime.h" ] && echo yes || echo NO)"
    if [ "$NVV" != "release 13.0" ] || [ ! -f "$CUH/include/cuda_runtime.h" ]; then
        echo "!! no usable nvcc 13.0 tree -- no run (DeepGEMM would assert)"; exit 7
    fi
    export CUDA_HOME=$CUH
fi
