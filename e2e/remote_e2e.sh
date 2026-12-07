#!/bin/bash
# The e2e sweep on a rented B200 (rentq / Verda session.sh or vast compat). Layout on the box: /root/fq/kda-b200 (this repo),
# /root/fq/flash-linear-attention (fla, imported from source), outputs in /root/fq/out.
#   R: gate remap self-test (e2e/gate_remap.py)
#   G: G0 GDN timing points (e2e/gdn_point.py, shapes e2e/sweep.py G0): ours (broadcast gate) vs FlashInfer auto / native / cuDNN
#   L: KDA sublayers at every model x TP x call of e2e/sweep.py SWEEPS[$SWEEP] (default a) (e2e/sublayer.py, random weights of the real dimensions)
# Caches: kda-b200/stage/kda_b200_cache.tgz (routed arms) + kda-b200/stage/kda_b200_e2e_cache.tgz (e2e/precompile.py), both optional.
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1800 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* sv_* g0* sub* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -8; }
trap 'pack; echo "REMOTE DONE"' EXIT
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,clocks.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/fib"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYF=/root/fib/bin/python
envok() {
    [ -x $PYF ] && $PYF - <<'PYEOF' 2>/dev/null
import sys, importlib.metadata as m
import torch
want = {"flashinfer-python": "0.7.2.post1", "nvidia-cudnn-frontend": "1.32.0", "nvidia-cutlass-dsl": "4.8.1", "apache-tvm-ffi": "0.1.15.post1"}
ok = torch.__version__.startswith("2.9.1") and "cu130" in torch.__version__ and all(m.version(k) == v for k, v in want.items())
import transformers, safetensors  # noqa: F401  (fla.layers imports transformers)
sys.exit(0 if ok else 1)
PYEOF
}
if envok; then
    echo "   /root/fib has the pins"
else
    [ -x $PYF ] || timeout 300 uv venv /root/fib --python 3.11 --python-preference only-managed >/dev/null 2>&1 \
        || timeout 300 uv venv /root/fib --python 3.11 >/dev/null 2>&1
    timeout 900 uv pip install --python $PYF -q "torch==2.9.1+cu130" numpy --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match > "$OUT/sv_pip.log" 2>&1
    timeout 900 uv pip install --python $PYF -q flashinfer-python==0.7.2.post1 nvidia-cudnn-frontend==1.32.0 "nvidia-cutlass-dsl[cu13]==4.8.1" \
        "cuda-python>=13,<14" "apache-tvm-ffi==0.1.15.post1" ninja einops setuptools wheel filelock transformers safetensors \
        >> "$OUT/sv_pip.log" 2>&1
    envok || { echo "FATAL: env check after install"; tail -5 "$OUT/sv_pip.log"; exit 1; }
fi
CU13LIB=$($PYF -c "import site,glob; print(':'.join(glob.glob(site.getsitepackages()[0]+'/nvidia/cu13/lib')))")
export PATH=/root/fib/bin:$PATH
export FI_NVRTC13=1 LD_LIBRARY_PATH=$CU13LIB:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-} PYTHONUNBUFFERED=1
K=/root/fq/kda-b200; cd $K
CACHES=$(ls stage/kda_b200_cache.tgz stage/kda_b200_e2e_cache.tgz 2>/dev/null | paste -sd,)
$PYF -c "import fla, flashinfer, torch; print('fla', fla.__version__, 'flashinfer', flashinfer.__version__, 'torch', torch.__version__)"

phase "R gate remap self-test"
$PYF e2e/gate_remap.py 2>&1 | tail -2 | tee "$OUT/e2e_remap.txt"

if [ "${SWEEP:-a}" = e ]; then               # the scoreboard's TIRx arm: apache-tvm + the vendored wheel and JIT cache (sota/)
    phase "T TIRx install (sota/install_tirx.sh)"
    export PY=$PYF
    source sota/install_tirx.sh
    tirx_install 2>&1 | tail -3 || echo "   TIRx install failed: the tirx arms will record errors"
    tirx_env
    command -v g++ >/dev/null || echo "   no g++: TIRx cache misses (H24) cannot compile"
fi

phase "L sublayers"
$PYF -u e2e/run_sweep.py --sweep "${SWEEP:-a}" --out "$OUT" --cache "$CACHES" --deadline $(( END - 90 )) 2>&1 | tail -40

phase "C summary"
$PYF e2e/summarize.py "$OUT" > "$OUT/e2e_summary.txt" 2>&1
cat "$OUT/e2e_summary.txt"
