#!/bin/bash
# corr2 (12-06, ksc/plan/e2e/CORR_KERNEL.md section 6; PREREG results/corr2/PREREG_CORR2.md): the CP world's correction back ends on cpx.
#   (0) probe, JIT-free (raw-CUDA cubins only), bitwise gates first: e2e/corrk_probe.py --groups sf2x,sfx --check -> corr2_probe.jsonl
#       sf2x cp2SJ: the shipped cp2_correct (rows + slabs) vs the full cp2x (corr.Cp2xCorr: cp2x_s1x1 / s2x1, slab weight w 0.75 / 0 / 1.5),
#            H16 4K-32K, H8 8K-32K; check: out_ext and st bitwise == cp2_correct (default grid and grid 7)
#       sfx  the sf:4 p3x back end (r5a fused3x_s1) vs sfx (cp_compose2 on the SF layout + cpx s1x1 / s2x1), H8 8K-32K; check: rows of
#            pieces 0 / 1 bitwise (pieces >= 2: the TF32 compose class, reported)
#   (i) prof + (ii) ablation = e2e/remote_phc.sh with PHC_ROWS=bench/corr2.json, PHC_TAG=corr2: full calls, cp2SJ H16 8K / 16K / 4K shipped
#       vs back=cp2x2 / cp2x, H8 16K / 8K sf:4 routes vs back=sfx2 / sfx (+ cp2SJ / cp2x2 at H8 16K), FP64 + --vs-den (6 prof arms;
#       5 rows / 17 steps) -> /root/fq/out/corr2_{prof,A}.jsonl
#   Persistent kernels: PHC_CACHES (default stage/kda_b200_corr2_cache.tgz; no generator change); cp2x / cpx / cp_compose2 = the
#   committed cubins.  PATH dirs that hold ninja are dropped (PHC_NONINJA=1): no JIT build and no vLLM in this phase.
#   Box: PHC_REPO (default /root/fq/kda-corr2) = a copy of e2e-kda at the commit with the cache next to it; DEADLINE_EPOCH (default now +
#   300 s); ~3 min as a phase on a box with /root/vl, ~6 min standalone (remote_phc.sh makes the env when it is missing).
# $0 (RTX 5090): PHC_MODE=dry PHC_PY=<venv python> [PHC_OUT=<dir>] bash e2e/remote_corr2.sh   (quick probe + the dry prof / ablation flow)
set -u
export PHC_ROWS=${PHC_ROWS:-bench/corr2.json} PHC_TAG=${PHC_TAG:-corr2} PHC_REPO=${PHC_REPO:-/root/fq/kda-corr2} PHC_NONINJA=${PHC_NONINJA:-1}
export PHC_CACHES=${PHC_CACHES:-stage/kda_b200_corr2_cache.tgz}
MODE=${PHC_MODE:-box}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "$MODE" = dry ]; then
    K=$(cd "$HERE/.." && pwd)
    OUTL=${PHC_OUT:-$(mktemp -d /tmp/corr2_dry.XXXXXX)}
    export PHC_OUT=$OUTL
    (cd "$K" && ${PHC_PY:-python} e2e/corrk_probe.py --groups sf2x,sfx --check --rounds 2 --reps 5 --max-t 8192 \
        --out "$OUTL/corr2_probe_dry.jsonl" > "$OUTL/corr2_probe_dry.log" 2>&1)
    echo "CORR2 DRY probe rc $? ($(grep -c '^PASS' "$OUTL/corr2_probe_dry.log") PASS, $(grep -c '^FAIL' "$OUTL/corr2_probe_dry.log") FAIL," \
         "$(grep -c '"group"' "$OUTL/corr2_probe_dry.jsonl") records)"
    exec bash "$HERE/remote_phc.sh"
fi
[ "$MODE" = box ] || exec bash "$HERE/remote_phc.sh"          # precompile: the phc flow with this phase's rows and cache name
export DEADLINE_EPOCH=${DEADLINE_EPOCH:-$(( $(date +%s) + 300 ))}
OUT=/root/fq/out; mkdir -p "$OUT"
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | while read -r d; do [ -n "$d" ] && [ ! -x "$d/ninja" ] && echo "$d"; done | paste -sd: -)
export PATH
PYV=/root/vl/bin/python
probe() {
    echo "##### $(date -u +%H:%M:%S) corr2: (0) probe (timeout $1 s) #####"
    (cd "$PHC_REPO" && timeout "$1" $PYV -u e2e/corrk_probe.py --groups sf2x,sfx --check --rounds 5 --reps 20 \
        --out "$OUT/corr2_probe.jsonl" > "$OUT/corr2_probe.log" 2>&1)
    echo "probe rc $?"
    grep -E "^(FAIL|SKIP|CORRK)" "$OUT/corr2_probe.log" | head -20
    grep -E "^(sf2x|sfx) " "$OUT/corr2_probe.log" | sed 's/  */ /g' | head -60
}
DONE=0
if $PYV -c "import torch" >/dev/null 2>&1; then
    probe 100
    DONE=1
fi
bash "$HERE/remote_phc.sh"
if [ $DONE = 0 ] && [ $(( DEADLINE_EPOCH - $(date +%s) )) -ge 60 ]; then
    probe $(( DEADLINE_EPOCH - $(date +%s) - 10 ))
fi
cd "$OUT" && tar czf corr2_out.tgz corr2_* 2>/dev/null
echo "CORR2 DONE"
