#!/bin/bash
# e2e21 (12-05): one B200 box, gdn-port.  PREREG results/e2e21/PREREG_E2E21.md.
#   K2  G1c: the raw-load knock-out split per tensor and the G2a / GVA bounds, paired with FlashInfer native / cuDNN on the same box,
#       at the three losing G0 cells (8/16, 4/16, 2/8 at 16K) and one H32 control (16/32 8K)
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 600 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e21: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* g0* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -8; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (as e2e20: vllm 0.33.0 + the kda_b200 pins + cudnn-frontend 1.32.0)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/sv_pip.log" 2>&1
timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
    "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
    einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/sv_pip.log" 2>&1
$PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'cudnn-fe', m.version('nvidia-cudnn-frontend'))" 2>&1 | tail -1 | tee "$OUT/vm_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 PATH=/root/vl/bin:$PATH
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
K=/root/fq/kda-b200; cd $K
CACHES=stage/kda_b200_g1c_cache.tgz,stage/kda_b200_g1c2_cache.tgz       # the gdn-port sources with the G1c bits (every other pack is rejected by source sha)

phase "K2 G1c: per-tensor raw-load knock-outs + G2a / GVA bounds + FlashInfer native / cuDNN, same box"
ARMS=ours,ours:ko,ours:koL,ours:koG,ours:koQ,ours:koV,ours:koB,ours:koDG,ours:koDGQ,fi:flashinfer,fi:cudnn
for sh in 8/16:16384 4/16:16384 2/8:16384 16/32:8192; do
    [ "$(left)" -lt 100 ] && { echo "deadline: skip $sh"; continue; }
    timeout 200 $PYV -u e2e/gdn_point.py --shapes $sh --backends $ARMS --rounds 5 --reps 10 --cache "$CACHES" \
        --out "$OUT/g0_g1c.jsonl" >> "$OUT/g0_g1c.log" 2>&1
    echo "$sh rc $?"
done
$PYV - "$OUT/g0_g1c.jsonl" <<'PY'
import json, sys, collections
d = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    r = json.loads(l)
    d[r["shape"]][r["backend"]] = r.get("us", "ERR " + r.get("error", "?")[:50])
for s, x in d.items():
    o = x.get("ours")
    best = min([v for k, v in x.items() if k.startswith("fi:") and isinstance(v, float)] or [float("nan")])
    print(s, "ours", o, "best fi", best, "ours/best", round(o / best, 3) if isinstance(o, float) else "-")
    for k, v in x.items():
        if k.startswith("ours:") and isinstance(v, float) and isinstance(o, float):
            print(f"   {k:12s} {v:8.2f}  /ours {v / o:.3f}  /best {v / best:.3f}")
        elif k.startswith("ours:"):
            print(f"   {k:12s} {v}")
PY
