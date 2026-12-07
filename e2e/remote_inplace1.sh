#!/bin/bash
# inplace1 (12-05): pack lever (i) on a B200 -- Kimi-Linear-48B TP1 whole model (dummy weights, eager), plugin modes vllm / ours /
#   ours:inplace alternating, --check (each mode's per-call o / state vs vLLM's kernel at real-activation scale) then TTFT reps.
#   PREREG results/inplace1/PREREG_INPLACE1.md; design ksc/plan/e2e/PACK_LEVER.md.  Runs from the repo copy IP_REPO (default
#   /root/fq/kda-b200, e2e-kda sources) on an env /root/vl that a previous phase made (as e2e19); caches IP_CACHES.
set -u
K=${IP_REPO:-/root/fq/kda-b200}
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 600 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] inplace1: $* #####"; }
trap 'cd "$OUT" && tar czf ip_out.tgz ip_* 2>/dev/null; ls -la "$OUT" | tail -6; echo "INPLACE1 DONE"' EXIT
PYV=/root/vl/bin/python
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH      # NOT the venv bin before LLM(): e2e17 (MoE cubin download)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
cd "$K" || exit 1
CACHES=${IP_CACHES:-stage/kda_b200_cpr_routes_cache.tgz,stage/kda_b200_cpr_verify_cache.tgz}
phase "M Kimi-Linear-48B TP1: vllm / ours / ours:inplace, check + TTFT"
MT=$(( END - $(date +%s) - 30 )); [ "$MT" -lt 120 ] && MT=120
timeout $MT $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/ip_model.jsonl" --gpu-mem 0.7 \
    --modes vllm,ours,ours:inplace --check --reps 3 --scen chunk8k,chunk16k,mixu8k,chunk2k --cache "$CACHES" \
    --deadline $(( END - 40 )) > "$OUT/ip_model.log" 2>&1
echo "rc $?"; grep '"kind": "scen"' "$OUT/ip_model.log" | cut -c1-400
grep -E "zc_|errors|fallback" "$OUT/ip_model.log" | tail -8
