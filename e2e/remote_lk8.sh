#!/bin/bash
# lk8 (12-05): lambda = k8 (RA off) and LK8 (RA off + lz on) on the shipped persistent generator vs the persistent_cph arms, same rounds;
#   ksc/plan/axes/LK8_PORT.md, PREREG results/lk8/PREREG_LK8.md.  bench/lk8.json rows (groups R = route pairs H48 / H64 / H96 8K,
#   L = LK8 at H32 / H16 8K, C = the CP-H cells H4 2K / 4K vs PH on the k8 chain, D = B > 1 mix8k H16), CUDA graphs, FP64 vs the
#   reference (O / S medians and maxima, also / the k8 denominator) and outputs / states vs the denominator (--vs-den).
#   Runs from the repo copy LK8_REPO (default /root/fq/kda-lk8, branch lk8 sources: the cache is checked against them); env /root/vl as
#   e2e20 / axes1 (made here if it is missing), so it runs alone or as a phase after another one on the same box.
set -u
K=${LK8_REPO:-/root/fq/kda-lk8}
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 720 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] lk8: $* #####"; }
trap 'cd "$OUT" && tar czf lk8_out.tgz lk8_* 2>/dev/null; ls -la "$OUT" | tail -12; echo "LK8 DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/lk8_smi.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
PYV=/root/vl/bin/python
if ! $PYV -c "import torch, flashinfer, cutlass" >/dev/null 2>&1; then
    phase "0 env /root/vl (as e2e20 / axes1: vllm 0.33.0 + the kda_b200 pins)"
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/lk8_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/lk8_pip.log" 2>&1
fi
$PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/lk8_env.txt"
# own flashinfer JIT dir and DSL cache: cache_install stamps each module dir's meta.json with its sources, so another phase's sources
# (e2e-kda / gdn-port) in the same dir would force rebuilds
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache_lk8 PYTHONUNBUFFERED=1 FLASHINFER_WORKSPACE_BASE=/root/fiws_lk8
mkdir -p /root/fiws_lk8
cd "$K" || exit 1
CACHES=${LK8_CACHES:-stage/kda_b200_lk8_cache.tgz}
ROWS() { $PYV -c "import json,sys; print(','.join(r['row'] for r in json.load(open('bench/lk8.json'))['rows'] if r['group'] in sys.argv[1]))" "$1"; }
# R (the route pairs: the +-1 % prediction) and L (LK8) first, then C (the CP-H cells) and D (B > 1); LK8_GROUPS picks groups
for grp in ${LK8_GROUPS:-R L C D}; do
    [ "$(left)" -lt 90 ] && { echo "deadline: skip group $grp"; continue; }
    phase "group $grp"
    timeout $(( $(left) - 30 )) $PYV -u bench/ablation.py --ladders bench/lk8.json --rows "$(ROWS $grp)" --no-sota --vs-den \
        --rounds 9 --reps 20 --cache "$CACHES" --deadline $(( END - 60 )) --out "$OUT/lk8_$grp.jsonl" > "$OUT/lk8_$grp.log" 2>&1
    echo "group $grp rc $?"
    grep -E "^\| |^## |ROW |Error|error" "$OUT/lk8_$grp.log" | grep -v "cute_dsl_core" | head -80
done
