#!/bin/bash
# axes1 (12-05): the 3-axis (f / lambda / N) minimal sweep, ksc/plan/axes/AXES_SWEEP.md section 4.3; PREREG results/axes1/PREREG_AXES1.md.
#   bench/axes.json rows A-E: arms at different axis points and on both generator modules (persistent / persistent_cph), same rounds,
#   CUDA graphs, output / state checked against the row's denominator (--vs-den).  e2e-kda sources (caches kda_b200_ax_{ab,c,de}).
#   Runs from the repo copy AX_REPO (default /root/fq/kda-ax); env /root/vl as e2e20 / e2e21 (made here if it is missing), so it can run
#   alone or after another phase of the same box.
set -u
K=${AX_REPO:-/root/fq/kda-ax}
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 720 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] axes1: $* #####"; }
trap 'cd "$OUT" && tar czf ax_out.tgz ax_* 2>/dev/null; ls -la "$OUT" | tail -12; echo "AXES DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/ax_smi.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
PYV=/root/vl/bin/python
if ! $PYV -c "import torch, flashinfer, cutlass" >/dev/null 2>&1; then
    phase "0 env /root/vl (as e2e20 / e2e21: vllm 0.33.0 + the kda_b200 pins)"
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/ax_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/ax_pip.log" 2>&1
fi
$PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/ax_env.txt"
# own flashinfer JIT dir: cache_install stamps each module dir's meta.json with its sources, so another phase's sources (gdn-port)
# in the same dir would force rebuilds
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache_ax PYTHONUNBUFFERED=1 FLASHINFER_WORKSPACE_BASE=/root/fiws_ax
mkdir -p /root/fiws_ax
cd "$K" || exit 1
CACHES=${AX_CACHES:-stage/kda_b200_ax_ab_cache.tgz,stage/kda_b200_ax_c_cache.tgz,stage/kda_b200_ax_de_cache.tgz}
ROWS() { $PYV -c "import json,sys; print(','.join(r['row'] for r in json.load(open('bench/axes.json'))['rows'] if r['group'] in sys.argv[1]))" "$1"; }
# A (module constants), B (large H), C (short pieces) answer the question; D (B > 1) and E (h0 absent) follow;
# AX_GROUPS picks groups (axes2: F = the boundary cells at other T)
for grp in ${AX_GROUPS:-A B C D E}; do
    [ "$(left)" -lt 90 ] && { echo "deadline: skip group $grp"; continue; }
    phase "group $grp"
    timeout $(( $(left) - 30 )) $PYV -u bench/ablation.py --ladders bench/axes.json --rows "$(ROWS $grp)" --no-sota --no-prec --vs-den \
        --rounds 9 --reps 20 --cache "$CACHES" --deadline $(( END - 60 )) --out "$OUT/ax_$grp.jsonl" > "$OUT/ax_$grp.log" 2>&1
    echo "group $grp rc $?"
    grep -E "^\| |^## |ROW |Error|error" "$OUT/ax_$grp.log" | grep -v "cute_dsl_core" | head -80
done
