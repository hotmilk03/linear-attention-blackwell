#!/bin/bash
# e2e24 (12-06): one B200 box, branch g2a2 (G2b GVM).  PREREG results/e2e24/PREREG_E2E24.md.  Three parts, in this order, each deadline-aware:
#   i    the G2A_SGS_SPILL section 4 no-build test (G2B_DESIGN section 6.3 rows): sgs / sg at the 8K cp2SJ cells and on the forced sf arms
#        (sf:4:on at 2/8 8K, sf:4:onF at 2/8 16K), the routed anchors, + ours at the 8K cp2SJ cells and FlashInfer / cuDNN at 8K
#   ii   G2b bitwise gate, before any G2b timing: ours:gva (P44_ GVM: q / k passed at H_qk, the kernel's TMA reads k-head h // rep) vs
#        ours:gdn (q / k repeated on the host, same arm and per-arm P44_ default) -- torch.equal of o and of the final state
#        (e2e/gdn_prec.py bitwise_vs_gdn), 9 cells, + FP64 errors vs FlashInfer native
#   iii  G2b timing: ours:gdn, ours:gva, FlashInfer native, cuDNN, rounds 5 reps 10, same box; at the three 16K cells also the timing-only
#        bounds ours:gva:qkf (follower q / k TMA skipped: option (b)'s ideal) and ours:sgkoQ (the q / k knock-out: Q_now), time allowing
# PATH / ninja: kept (no strip).  This phase starts no vLLM process (gdn_point / gdn_prec import flashinfer, cudnn and our kernels only), so
# the vast-image trap (ninja on PATH at vLLM engine start flips its MoE backend) cannot fire; FlashInfer's GDN JIT wants the venv's ninja
# (e2e20: "venv bin on PATH: FlashInfer's GDN JIT").  `command -v ninja` is logged to vm_env.txt.
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 600 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e24: $* #####"; }
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* vm_* sv_* g2* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -10; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
tmo() { local t=$(( $(left) - $1 )); [ "$t" -lt "$2" ] && t=$2; echo $t; }      # timeout = left - reserve, floored
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/vl (as e2e23: vllm 0.33.0 + the kda_b200 pins + cudnn-frontend 1.32.0)"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYV=/root/vl/bin/python
if ! $PYV -c "import flashinfer, cudnn" >/dev/null 2>&1; then
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/sv_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/sv_pip.log" 2>&1
fi
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 PATH=/root/vl/bin:$PATH
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-}
{ $PYV -c "import torch, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'), 'cudnn-fe', m.version('nvidia-cudnn-frontend'))" 2>&1 | tail -1
  echo "ninja on PATH: $(command -v ninja || echo none) (kept: no vLLM in this phase)"; } | tee "$OUT/vm_env.txt"
K=/root/fq/kda-b200; cd $K
CACHES=stage/kda_b200_e2e24_cache.tgz      # g2a2 @ the G2b commit: ours / sg / sgs of the 5 arms + the GVM / QKF / sgkoQ kernels
CELLS=8/16:16384,4/16:16384,2/8:16384,2/8:8192,16/32:8192,16/32:2048,8/16:2048,4/16:8192,8/16:8192

phase "i G2A_SGS_SPILL section 4: sgs / sg by cell vs by arm (no new kernel; the same SG / SGS cubins as results/g2a3/run1.tgz)"
for spec in \
  "8/16:8192,4/16:8192|ours,ours:sg,ours:sgs,fi:flashinfer,fi:cudnn" \
  "2/8:8192|ours:sg=sf:4:on:p3x,ours:sgs=sf:4:on:p3x,ours:sg,ours:sgs,fi:flashinfer,fi:cudnn" \
  "2/8:16384|ours:sg=sf:4:onF:p3x,ours:sgs=sf:4:onF:p3x,ours:sg,ours:sgs" \
  "8/16:16384|ours:sg,ours:sgs"; do
    sh=${spec%%|*}; be=${spec#*|}
    [ "$(left)" -lt 300 ] && { echo "deadline: skip $sh (ii + iii keep their time)"; continue; }
    timeout $(tmo 260 60) $PYV -u e2e/gdn_point.py --shapes $sh --backends $be --rounds 5 --reps 10 --cache "$CACHES" \
        --out "$OUT/g2a3_s4.jsonl" >> "$OUT/g2a3_s4.log" 2>&1
    echo "$sh rc $?"
done
$PYV - "$OUT/g2a3_s4.jsonl" <<'PY'
import json, sys, collections
d = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    r = json.loads(l)
    d[r["shape"]][r["backend"]] = (r.get("us"), r.get("spec"), r.get("error", "")[:80])
for s, x in d.items():
    us = {k: v[0] for k, v in x.items() if isinstance(v[0], float)}
    best = min([v for k, v in us.items() if k.startswith("fi:")] or [float("nan")])
    print(s, {k: (v[0], v[1]) if v[0] else v[2] for k, v in x.items()})
    for sg, sgs in (("ours:sg", "ours:sgs"), ("ours:sg=sf:4:on:p3x", "ours:sgs=sf:4:on:p3x"), ("ours:sg=sf:4:onF:p3x", "ours:sgs=sf:4:onF:p3x")):
        if sg in us and sgs in us:
            print(f"   {sgs:22s} / {sg:22s} {us[sgs] / us[sg]:.3f}" + (f"   sg / ours {us[sg] / us['ours']:.3f}" if "ours" in us and "=" not in sg else "")
                  + (f"   sgs / best {us[sgs] / best:.3f}" if best == best else ""))
PY

phase "ii G2b bitwise: ours:gva (P44_ GVM, q / k at H_qk) vs ours:gdn (host-repeated q / k), o + final state torch.equal, + FP64 errors"
if [ "$(left)" -ge 200 ]; then
    timeout $(tmo 180 60) $PYV -u e2e/gdn_prec.py --shapes $CELLS --backends ours:gdn,ours:gva,fi:flashinfer \
        --cache "$CACHES" --out "$OUT/g2b_prec.jsonl" > "$OUT/g2b_prec.log" 2>&1
    echo "rc $?"
else
    echo "deadline: skip ii (and iii: no timing claim without the bitwise gate)"
fi
NPASS=$($PYV - "$OUT/g2b_prec.jsonl" <<'PY'
import json, sys
n = npass = 0
try:
    lines = open(sys.argv[1]).read().splitlines()
except OSError:
    lines = []
for l in lines:
    r = json.loads(l)
    n += 1
    s = r["res"].get("ours:gva", {})
    bw = s.get("bitwise_vs_gdn")
    ok = bool(bw and bw["sg"] and bw["gvm"] and bw["o"] and bw["st"])
    npass += ok
    g = r["res"].get("ours:gdn", {})
    print(f"{r['shape']:14s} {'PASS' if ok else 'FAIL'} bitwise {bw} | gva o {s.get('o_rel')} ({s.get('o_ratio_native')}x native) "
          f"st {s.get('st_rel')} ({s.get('st_ratio_native')}x) | gdn o {g.get('o_ratio_native')}x st {g.get('st_ratio_native')}x"
          + (f" | gva error {s.get('error')}" if "error" in s else "") + (f" | gdn error {g.get('error')}" if "error" in g else ""), file=sys.stderr)
print(f"{npass} {n}")
PY
)
echo "BITWISE ours:gva vs ours:gdn ${NPASS% *}/${NPASS#* }"

phase "iii G2b timing: ours:gdn vs ours:gva vs FlashInfer native / cuDNN (+ bounds ours:gva:qkf, ours:sgkoQ at 16K), same box"
ARMS=ours:gdn,ours:gva,fi:flashinfer,fi:cudnn
if [ "${NPASS% *}" = "0" ] || [ -z "${NPASS% *}" ]; then
    echo "bitwise: no PASS cell -> no G2b timing (decision rule: localise first)"
else
    B16=$ARMS
    [ "$(left)" -ge 260 ] && B16=$ARMS,ours:gva:qkf,ours:sgkoQ || echo "deadline: the 16K cells without the bounds"
    for spec in "8/16:16384,4/16:16384,2/8:16384|$B16" "4/16:8192,8/16:8192,16/32:8192,2/8:8192,16/32:2048,8/16:2048|$ARMS"; do
        sh=${spec%%|*}; be=${spec#*|}
        [ "$(left)" -lt 45 ] && { echo "deadline: skip $sh"; continue; }
        timeout $(tmo 15 30) $PYV -u e2e/gdn_point.py --shapes $sh --backends $be --rounds 5 --reps 10 --cache "$CACHES" \
            --out "$OUT/g2b_t.jsonl" >> "$OUT/g2b_t.log" 2>&1
        echo "$sh rc $?"
    done
fi
[ -f "$OUT/g2b_t.jsonl" ] && $PYV - "$OUT/g2b_t.jsonl" <<'PY'
import json, sys, collections
d, info = collections.defaultdict(dict), {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    d[r["shape"]][r["backend"]] = r.get("us", "ERR " + r.get("error", "?")[:60])
    info[(r["shape"], r["backend"])] = (r.get("spec"), r.get("sg"), r.get("gvm"))
for s, x in d.items():
    g, v = x.get("ours:gdn"), x.get("ours:gva")
    best = min([u for k, u in x.items() if k.startswith("fi:") and isinstance(u, float)] or [float("nan")])
    if isinstance(g, float) and isinstance(v, float):
        extra = "".join(f"  {k[5:]}/gdn {x[k] / g:.3f}" for k in ("ours:gva:qkf", "ours:sgkoQ") if isinstance(x.get(k), float))
        print(f"{s:12s} gdn {g:8.2f}  gva {v:8.2f}  gva/gdn {v / g:.4f}  gdn/best {g / best:.3f}  gva/best {v / best:.3f}{extra}  "
              f"{info.get((s, 'ours:gva'))}")
    else:
        print(s, x)
PY
