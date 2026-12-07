#!/bin/bash
# corrk (12-06, ksc/plan/e2e/CORR_KERNEL.md; PREREG results/corrk/PREREG_CORRK.md): the CP correction kernel cpx (csrc/cpx_corr.cu).
#   (0) probe, JIT-free (raw-CUDA cubins only), bitwise gates first: e2e/corrk_probe.py --check -> /root/fq/out/corrk_probe.jsonl
#       ph   H4 2K / 4K PH layout: back=cp2's cp_compose2 + fused3x n_comp 0 vs cpx s1x1 / s2x1 / s4x2 vs CP-H's cp_correct3h
#       sf2  cp2SJ rows (H16 4K / 8K / 16K / 32K, H8 8K / 16K): cp2_correct with slabs (shipped) / rows only vs cpx rows only
#       sf   the sf:4 back end (r5a fused3x_s1 p3 + xh, compose inside) at H8 8K / 16K / 32K
#   (i) prof + (ii) ablation = e2e/remote_phc.sh with PHC_ROWS=bench/corrk.json, PHC_TAG=corrk: H4 2K / 4K full calls, PH back=cp2 vs
#       cp2x / cp2x2 / cp2x4 vs the CP-H routes (10 prof arms; 2 rows / 14 steps, FP64 + --vs-den) -> /root/fq/out/corrk_{prof,A}.jsonl
#   Persistent kernels: the phc cache (stage/kda_b200_phc_cache.tgz; no generator change); cpx = the committed cubins.
#   PATH dirs that hold ninja are dropped (PHC_NONINJA=1): no JIT build and no vLLM in this phase (vast images carry ninja on PATH).
#   Box: PHC_REPO (default /root/fq/kda-corrk) = a copy of e2e-kda at this commit with stage/kda_b200_phc_cache.tgz; DEADLINE_EPOCH
#   (default now + 240 s); ~2.5 min as a phase after another one on a box with /root/vl (the env is made by remote_phc.sh if missing,
#   then the probe runs after it).
# $0 (RTX 5090): PHC_MODE=dry PHC_PY=<venv python> [PHC_OUT=<dir>] bash e2e/remote_corrk.sh   (quick probe + the dry prof / ablation flow)
set -u
export PHC_ROWS=${PHC_ROWS:-bench/corrk.json} PHC_TAG=${PHC_TAG:-corrk} PHC_REPO=${PHC_REPO:-/root/fq/kda-corrk} PHC_NONINJA=${PHC_NONINJA:-1}
MODE=${PHC_MODE:-box}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "$MODE" = dry ]; then
    K=$(cd "$HERE/.." && pwd)
    OUTL=${PHC_OUT:-$(mktemp -d /tmp/corrk_dry.XXXXXX)}
    export PHC_OUT=$OUTL
    (cd "$K" && ${PHC_PY:-python} e2e/corrk_probe.py --check --rounds 2 --reps 5 --max-t 8192 --out "$OUTL/corrk_probe_dry.jsonl" \
        > "$OUTL/corrk_probe_dry.log" 2>&1)
    echo "CORRK DRY probe rc $? ($(grep -c '^PASS' "$OUTL/corrk_probe_dry.log") PASS, $(grep -c '^FAIL' "$OUTL/corrk_probe_dry.log") FAIL," \
         "$(grep -c '"group"' "$OUTL/corrk_probe_dry.jsonl") records)"
    exec bash "$HERE/remote_phc.sh"
fi
[ "$MODE" = box ] || exec bash "$HERE/remote_phc.sh"          # precompile: the phc flow (the cache is the phc one)
export DEADLINE_EPOCH=${DEADLINE_EPOCH:-$(( $(date +%s) + 240 ))}
OUT=/root/fq/out; mkdir -p "$OUT"
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | while read -r d; do [ -n "$d" ] && [ ! -x "$d/ninja" ] && echo "$d"; done | paste -sd: -)
export PATH
PYV=/root/vl/bin/python
probe() {
    echo "##### $(date -u +%H:%M:%S) corrk: (0) probe (timeout $1 s) #####"
    (cd "$PHC_REPO" && timeout "$1" $PYV -u e2e/corrk_probe.py --check --out "$OUT/corrk_probe.jsonl" > "$OUT/corrk_probe.log" 2>&1)
    echo "probe rc $?"
    grep -E "^(FAIL|SKIP|CORRK)" "$OUT/corrk_probe.log" | head -20
    grep -E "^(ph|sf2|sf) " "$OUT/corrk_probe.log" | sed 's/  */ /g' | head -60
}
DONE=0
if $PYV -c "import torch" >/dev/null 2>&1; then
    probe 80
    DONE=1
fi
bash "$HERE/remote_phc.sh"
if [ $DONE = 0 ] && [ $(( DEADLINE_EPOCH - $(date +%s) )) -ge 50 ]; then
    probe $(( DEADLINE_EPOCH - $(date +%s) - 10 ))
fi
cd "$OUT" && tar czf corrk_out.tgz corrk_* 2>/dev/null
echo "CORRK DONE"
