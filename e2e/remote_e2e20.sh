#!/bin/bash
# e2e20 (12-05): one B200 box, gdn-port worktree (= e2e-kda + GDN).  PREREG results/e2e20/PREREG_E2E20.md.
#   P   G0-prec: FP64 accuracy of the 13 G0 GDN points (e2e/gdn_prec.py): ours (post-fix kernel) vs FlashInfer native / cuDNN / auto
#   K   G1b: the scalar-gate diet's upper bound at the KDA router's point -- ours vs ours:ko vs ours:koL (server knock-outs), G0 cells
#   H   KDA: the RAH cells e2e19 did not reach (H16 2K route, H8 2K sf:3, H4 8K ph), v RMS 1e-6 .. 1 vs fla (e2e/hybrid_diag.py)
#   M   KDA: vLLM 0.33.0 whole model (Kimi-Linear-48B TP1, dummy weights), check at the dummy weights' own scale (e2e12-e2e14's failure)
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 960 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e20: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* sub* hd_* g0* gp_* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -14; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
tmo() { local t=$(( $(left) - $1 )); [ "$t" -lt "$2" ] && t=$2; echo $t; }      # timeout = left - reserve, floored
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins + cudnn-frontend 1.32.0)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/sv_pip.log" 2>&1
timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
    "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
    einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/sv_pip.log" 2>&1
$PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'cudnn-fe', m.version('nvidia-cudnn-frontend'))" 2>&1 | tail -1 | tee "$OUT/vm_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
K=/root/fq/kda-b200; cd $K
CACHES=stage/kda_b200_fix_cache.tgz,stage/kda_b200_gdn_cache.tgz,stage/kda_b200_gdn2_cache.tgz     # post-fix sources only (older packs are rejected by source sha)
G0ALL=16/32:16384,16/32:8192,16/32:2048,16/32:1024x16,8/16:16384,8/16:8192,8/16:2048,4/16:16384,4/16:8192,2/8:16384,2/8:8192,16/64:8192,16/48:8192

phase "P G0-prec: FP64 accuracy, 13 GDN points (venv bin on PATH: FlashInfer's GDN JIT; no vLLM in this process)"
PATH=/root/vl/bin:$PATH timeout $(tmo 600 200) $PYV -u e2e/gdn_prec.py --shapes $G0ALL --backends ours,fi:flashinfer,fi:cudnn,fi:auto \
    --cache "$CACHES" --out "$OUT/g0_prec.jsonl" > "$OUT/g0_prec.log" 2>&1
echo "rc $?"
$PYV - "$OUT/g0_prec.jsonl" <<'PY'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    print(f"{r['shape']:14s} ref {r['ref_s']}s | " + " | ".join(
        f"{b} o {x.get('o_rel')} ({x.get('o_ratio_native')}x) st {x.get('st_rel')} ({x.get('st_ratio_native')}x)" if 'o_rel' in x
        else f"{b} {x.get('error', '?')[:60]}" for b, x in r["res"].items()))
PY

phase "K G1b: ours vs ours:ko vs ours:koL (server knock-outs), G0 cells on the persistent module"
for sh in 16/32:16384 16/32:8192 8/16:16384 8/16:8192 4/16:16384 2/8:16384; do     # 2/8:8192 (sf:4:onF, frame off): the knock-outs assert (srv needs the window frame)
    [ "$(left)" -lt 420 ] && { echo "deadline: skip $sh"; continue; }
    PATH=/root/vl/bin:$PATH timeout 150 $PYV -u e2e/gdn_point.py --shapes $sh --backends ours,ours:ko,ours:koL --rounds 5 --reps 10 \
        --cache "$CACHES" --out "$OUT/g0_ko.jsonl" >> "$OUT/g0_ko.log" 2>&1
    echo "$sh rc $?"
done
# 2/8 8K: the routed sf:4:onF:p3x (frame off) cannot take the knock-outs; its frame-on sibling sf:4:on:p3x (the 16K route) can -- the
# diet bound at this cell is read on that arm (base and knock-out paired on the same arm), next to the routed arm's own time
if [ "$(left)" -ge 420 ]; then
    PATH=/root/vl/bin:$PATH timeout 150 $PYV -u e2e/gdn_point.py --shapes 2/8:8192 \
        --backends "ours,ours=sf:4:on:p3x,ours:ko=sf:4:on:p3x,ours:koL=sf:4:on:p3x" --rounds 5 --reps 10 \
        --cache "$CACHES" --out "$OUT/g0_ko.jsonl" >> "$OUT/g0_ko.log" 2>&1
    echo "2/8:8192 (sf:4:on proxy) rc $?"
fi
$PYV - "$OUT/g0_ko.jsonl" <<'PY'
import json, sys, collections
d = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    r = json.loads(l)
    d[r["shape"]][r["backend"]] = r.get("us", r.get("error", "?")[:60])
for s, x in d.items():
    o = x.get("ours=sf:4:on:p3x", x.get("ours"))         # the proxy cell pairs on the forced arm
    ko = x.get("ours:ko=sf:4:on:p3x", x.get("ours:ko"))
    kl = x.get("ours:koL=sf:4:on:p3x", x.get("ours:koL"))
    print(s, x, "| ko/base", round(ko / o, 3) if isinstance(ko, float) and isinstance(o, float) else "-",
          "koL/base", round(kl / o, 3) if isinstance(kl, float) and isinstance(o, float) else "-")
PY

phase "H KDA hybrid_diag: the RAH cells e2e19 did not reach"
CASES=dummy,v_sweep_-6,v_sweep_-4,v_sweep_0
for cell in "16 2048 route:lzf5dx_rahWTME_x5rnq1_w4" "8 2048 sf:3:onF:base" "4 8192 ph:6u:1:2:1:il"; do
    set -- $cell
    [ "$(left)" -lt 330 ] && { echo "deadline: skip H$1 T$2"; continue; }
    timeout 150 $PYV -u e2e/hybrid_diag.py --H $1 --T $2 --cases $CASES --cache "$CACHES" --arms "$3" 2>&1 | grep '"kind": "case"' >> "$OUT/hd_diag.jsonl"
done
$PYV - "$OUT/hd_diag.jsonl" <<'PY'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    print(f"H{r['H']} T{r['T']} {r['case']:12s} v {r['s_v']:.0e} | " + " | ".join(f"{a} {x.get('o', x.get('error', '?'))}" for a, x in r["res"].items()))
PY

phase "M vLLM whole model, check at the dummy weights' own scale"
timeout $(tmo 40 150) $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/vm_model.jsonl" --gpu-mem 0.7 \
    --modes vllm,ours --check --reps 1 --scen chunk2k,one8100,mixu8k --cache "$CACHES" --deadline $(( END - 45 )) > "$OUT/vm_model.log" 2>&1
echo "rc $?"; grep '"kind": "scen"' "$OUT/vm_model.log" | cut -c1-330
