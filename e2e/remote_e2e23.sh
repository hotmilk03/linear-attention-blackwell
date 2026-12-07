#!/bin/bash
# e2e23 (12-05): one B200 box, gdn-port.  PREREG results/e2e23/PREREG_E2E23.md.
#   B   G2a v1 bitwise gate, before any timing: ours:sg (v1a: P44_ SG, the scan reads z [1, T, H_v] from the 512 B tile, no smem
#       broadcast) and ours:sgs (v1: P44_ SG | SGS, scan once per row + row-scalar decoration) vs ours (z broadcast to [1, T, H_v, 128])
#       on the same arm and inputs -- torch.equal of o and of the final state (e2e/gdn_prec.py bitwise_vs_ours), + FP64 errors
#   T   timing: ours vs ours:sg vs ours:sgs vs FlashInfer native / cuDNN, same box, the seven G0 cells of e2e22
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 720 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e23: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* g0* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -8; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
tmo() { local t=$(( $(left) - $1 )); [ "$t" -lt "$2" ] && t=$2; echo $t; }      # timeout = left - reserve, floored
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (as e2e22: vllm 0.33.0 + the kda_b200 pins + cudnn-frontend 1.32.0)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
if ! $PYV -c "import flashinfer, cudnn" >/dev/null 2>&1; then
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/sv_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/sv_pip.log" 2>&1
fi
$PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'cudnn-fe', m.version('nvidia-cudnn-frontend'))" 2>&1 | tail -1 | tee "$OUT/vm_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 PATH=/root/vl/bin:$PATH
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
K=/root/fq/kda-b200; cd $K
CACHES=stage/kda_b200_g2a1_cache.tgz       # the gdn-port sources with P44_ SG v1a + SGS (every older pack is rejected by source sha)
CELLS=8/16:16384,4/16:16384,2/8:16384,2/8:8192,16/32:8192,16/32:2048,8/16:2048

phase "B G2a v1 bitwise: ours:sg (v1a) and ours:sgs (v1) vs ours (o + final state, torch.equal) + FP64 errors vs FlashInfer native"
timeout $(tmo 420 150) $PYV -u e2e/gdn_prec.py --shapes $CELLS --backends ours,ours:sg,ours:sgs,fi:flashinfer \
    --cache "$CACHES" --out "$OUT/g0_v1_prec.jsonl" > "$OUT/g0_v1_prec.log" 2>&1
echo "rc $?"
$PYV - "$OUT/g0_v1_prec.jsonl" <<'PY'
import json, sys
npass = {"ours:sg": 0, "ours:sgs": 0}
n = 0
for l in open(sys.argv[1]):
    r = json.loads(l)
    n += 1
    for be in npass:
        s = r["res"].get(be, {})
        bw = s.get("bitwise_vs_ours")
        ok = bool(bw and bw["sg"] and bw["o"] and bw["st"])
        npass[be] += ok
        print(f"{r['shape']:14s} {be:9s} {'PASS' if ok else 'FAIL'} bitwise {bw} | o {s.get('o_rel')} ({s.get('o_ratio_native')}x native) "
              f"st {s.get('st_rel')} ({s.get('st_ratio_native')}x)" + (f" | error {s.get('error')}" if 'error' in s else ""))
    if "error" in r["res"].get("ours", {}):
        print(f"{r['shape']:14s} ours error {r['res']['ours']['error']}")
print("BITWISE " + "  ".join(f"{be} {v}/{n}" for be, v in npass.items()))
PY

phase "T timing: ours vs ours:sg vs ours:sgs vs FlashInfer native / cuDNN, same box"
ARMS=ours,ours:sg,ours:sgs,fi:flashinfer,fi:cudnn
for sh in ${CELLS//,/ }; do
    [ "$(left)" -lt 60 ] && { echo "deadline: skip $sh"; continue; }
    timeout 180 $PYV -u e2e/gdn_point.py --shapes $sh --backends $ARMS --rounds 5 --reps 10 --cache "$CACHES" \
        --out "$OUT/g0_v1.jsonl" >> "$OUT/g0_v1.log" 2>&1
    echo "$sh rc $?"
done
$PYV - "$OUT/g0_v1.jsonl" <<'PY'
import json, sys, collections
d, sg = collections.defaultdict(dict), {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    d[r["shape"]][r["backend"]] = r.get("us", "ERR " + r.get("error", "?")[:60])
    if r["backend"].startswith("ours:sg"):
        sg[(r["shape"], r["backend"])] = (r.get("spec"), r.get("sg"))
for s, x in d.items():
    o, g, h = x.get("ours"), x.get("ours:sg"), x.get("ours:sgs")
    best = min([v for k, v in x.items() if k.startswith("fi:") and isinstance(v, float)] or [float("nan")])
    if all(isinstance(v, float) for v in (o, g, h)):
        print(f"{s:14s} ours {o:8.2f}  sg {g:8.2f}  sgs {h:8.2f}  sg/ours {g / o:.3f}  sgs/ours {h / o:.3f}  sgs/sg {h / g:.3f}  "
              f"ours/best {o / best:.3f}  sgs/best {h / best:.3f}  {sg.get((s, 'ours:sgs'))}")
    else:
        print(s, x)
PY
