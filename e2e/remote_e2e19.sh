#!/bin/bash
# e2e19 (12-05): verify the rah RAH u-scale fix (kernel.py RAH_US, both chain modules) on one B200.  PREREG results/e2e19/PREREG_E2E19.md.
#   H   e2e/hybrid_diag.py: every shipped RAH B = 1 arm on its (H, T) cell (H32 route, H16 route / cp2SJ, H8 sf, H4 ph) + the k8 / non-RA
#       controls, v RMS 1e-6 .. 1 (fla reference): the fix must put every RAH arm at the k8 control's error at every v
#   M   vLLM 0.33.0 whole model (Kimi-Linear-48B TP1, dummy weights) with the check at the dummy weights' OWN scale (no --check-scale):
#       e2e12-e2e14's failing B = 1 case
#   S   sweep g5: pad64k one8100 at H32 / 16 / 8 (timing unchanged vs e2e16: 250.1 / 171.2 / 116.8 us), if time is left
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 540 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e19: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* sub* hd_* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/sv_pip.log" 2>&1
timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
    "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
    einops >> "$OUT/sv_pip.log" 2>&1
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/vm_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
K=/root/fq/kda-b200; cd $K
CACHES=stage/kda_b200_fix_cache.tgz        # the fixed sources: every older pack is rejected by its source sha

phase "H hybrid_diag: RAH arms vs controls, v RMS 1e-6 .. 1"
CASES=dummy,v_sweep_-6,v_sweep_-5,v_sweep_-4,v_sweep_-3,v_sweep_0
run_hd() {   # H T arms
    timeout $(( $(left) > 400 ? 150 : 90 )) $PYV -u e2e/hybrid_diag.py --H $1 --T $2 --cases $CASES --cache "$CACHES" --arms "$3" 2>&1 \
        | grep '"kind": "case"' >> "$OUT/hd_diag.jsonl"
}
run_hd 32 2048 route:SRQH_lzf5dx_rahWTME_x5rnq1_w4,route:rah_x5rnq1_w3,route:x5rnq1_w3,route:k8dhs
run_hd 32 8192 route:SRQH_lzf5dx_rahWTME_x5rnq1_w4
run_hd 16 2048 route:lzf5dx_rahWTME_x5rnq1_w4
run_hd 16 8192 cp:cp2SJ_lzf5dx_rahWTME_x5rnq1_w4,route:k8dhs
run_hd 8 2048 sf:3:onF:base
run_hd 8 8192 sf:4:onF:p3x,route:k8dhs
run_hd 4 8192 ph:6u:1:2:1:il
$PYV - "$OUT/hd_diag.jsonl" <<'PY'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    print(f"H{r['H']} T{r['T']} {r['case']:12s} v {r['s_v']:.0e} | " + " | ".join(f"{a.split(':', 1)[1][:22]} {x.get('o', x.get('error', '?'))}" for a, x in r["res"].items()))
PY

phase "M vLLM whole model, check at the dummy weights' own scale (e2e12-e2e14's failing B = 1 case)"
MT=$(( $(left) - 150 )); [ "$MT" -lt 120 ] && MT=120     # e2e19: a long H phase made this negative (timeout rc 125, M never ran)
timeout $MT $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_model.jsonl" --gpu-mem 0.7 \
    --modes vllm,ours --check --reps 2 --scen chunk2k,chunk8k,one8100,mixu8k --cache "$CACHES" \
    --deadline $(( END - 160 )) > "$OUT/vm_model.log" 2>&1
echo "rc $?"; grep '"kind": "scen"' "$OUT/vm_model.log" | cut -c1-330

if [ "$(left)" -gt 120 ]; then
    phase "S sweep g5 (pad64k one8100 at H32 / 16 / 8: timing vs e2e16)"
    $PYV -u e2e/run_sweep.py --sweep g5 --out "$OUT" --cache "$CACHES" --deadline $(( END - 30 )) 2>&1 | tail -6
    $PYV e2e/summarize.py "$OUT" > "$OUT/e2e_summary.txt" 2>&1; head -20 "$OUT/e2e_summary.txt"
fi
