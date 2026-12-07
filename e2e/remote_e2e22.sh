#!/bin/bash
# e2e22 (12-05): one B200 box, gdn-port.  PREREG results/e2e22/PREREG_E2E22.md.
#   B   G2a v0 bitwise gate: ours:sg (scalar gate z [1, T, H_v], P44_ SG) vs ours (z broadcast to [1, T, H_v, 128]) on the same arm and
#       inputs -- torch.equal of o and of the final state (e2e/gdn_prec.py bitwise_vs_ours), + the FP64 errors vs FlashInfer native
#   T   timing: ours vs ours:sg vs FlashInfer native / cuDNN, same box, the seven G0 cells the SG arms cover
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 720 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e22: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* g0* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -8; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
tmo() { local t=$(( $(left) - $1 )); [ "$t" -lt "$2" ] && t=$2; echo $t; }      # timeout = left - reserve, floored
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (as e2e21: vllm 0.33.0 + the kda_b200 pins + cudnn-frontend 1.32.0)"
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
CACHES=stage/kda_b200_g2a0_cache.tgz       # the gdn-port sources with P44_ SG (every older pack is rejected by source sha)
CELLS=8/16:16384,4/16:16384,2/8:16384,2/8:8192,16/32:8192,16/32:2048,8/16:2048

phase "B G2a v0 bitwise: ours:sg vs ours (o + final state, torch.equal) + FP64 errors vs FlashInfer native"
timeout $(tmo 420 150) $PYV -u e2e/gdn_prec.py --shapes $CELLS --backends ours,ours:sg,fi:flashinfer \
    --cache "$CACHES" --out "$OUT/g0_sg_prec.jsonl" > "$OUT/g0_sg_prec.log" 2>&1
echo "rc $?"
$PYV - "$OUT/g0_sg_prec.jsonl" <<'PY'
import json, sys
npass = n = 0
for l in open(sys.argv[1]):
    r = json.loads(l)
    s = r["res"].get("ours:sg", {})
    bw = s.get("bitwise_vs_ours")
    n += 1
    ok = bool(bw and bw["sg"] and bw["o"] and bw["st"])
    npass += ok
    print(f"{r['shape']:14s} {'PASS' if ok else 'FAIL'} bitwise {bw} | ours o {r['res'].get('ours', {}).get('o_rel')} "
          f"sg o {s.get('o_rel')} ({s.get('o_ratio_native')}x native) st {s.get('st_rel')} ({s.get('st_ratio_native')}x)"
          + (f" | sg error {s.get('error')}" if 'error' in s else "") + (f" | ours error {r['res']['ours'].get('error')}" if 'error' in r['res'].get('ours', {}) else ""))
print(f"BITWISE {npass}/{n} cells")
PY

phase "T timing: ours vs ours:sg vs FlashInfer native / cuDNN, same box"
ARMS=ours,ours:sg,fi:flashinfer,fi:cudnn
for sh in ${CELLS//,/ }; do
    [ "$(left)" -lt 60 ] && { echo "deadline: skip $sh"; continue; }
    timeout 150 $PYV -u e2e/gdn_point.py --shapes $sh --backends $ARMS --rounds 5 --reps 10 --cache "$CACHES" \
        --out "$OUT/g0_sg.jsonl" >> "$OUT/g0_sg.log" 2>&1
    echo "$sh rc $?"
done
$PYV - "$OUT/g0_sg.jsonl" <<'PY'
import json, sys, collections
d, sg = collections.defaultdict(dict), {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    d[r["shape"]][r["backend"]] = r.get("us", "ERR " + r.get("error", "?")[:60])
    if r["backend"] == "ours:sg":
        sg[r["shape"]] = (r.get("spec"), r.get("sg"))
for s, x in d.items():
    o, g = x.get("ours"), x.get("ours:sg")
    best = min([v for k, v in x.items() if k.startswith("fi:") and isinstance(v, float)] or [float("nan")])
    if isinstance(o, float) and isinstance(g, float):
        print(f"{s:14s} ours {o:8.2f}  sg {g:8.2f}  sg/ours {g / o:.3f}  ours/best {o / best:.3f}  sg/best {g / best:.3f}  {sg.get(s)}")
    else:
        print(s, x)
PY
