#!/bin/bash
# pd round 2 (12-06, prepared, NOT enqueued): ONE vast B200 box under $1 ($7.50/h, cap 0.95 -> ~4.4 min remote incl. the ~50-60 s env;
# DEADLINE_EPOCH default start + 260 s).  ksc/plan/e2e/PD_LEVER.md sections 8-9, PREREG results/pd/PREREG_PD.md "Round 2".  Tree: branch
# e2e-kda at the commit named there; stage/: kda_b200_mixs_cache.tgz (no CuTe kernel change), kimi48_cfg.
#   U  short tests/pd_conv.py bench (graph-timed): vLLM's conv x 3, _pack, the new _pack_conv2 tiles and the first _pack_conv
#      (16,256,4) at H32 8K / 16K only, bitwise per tile on this B200 -> PD_BEST_CFG (fastest bitwise _pack_conv2 tile over 8K + 16K);
#      runs if >= 140 s are left, capped at 55 s
#   M  Kimi-Linear-48B TP1 whole model (dummy weights, eager), modes ours / ours:pd (length gate T_max 4096: P + D at chunk2k only) /
#      ours:pdall (P + D at every length: the new kernel at chunk8k), KDA_PLUGIN_PD_CFG = U's pick, --check x1024, chunk2k + chunk8k,
#      3 reps alternating
# Vast / image hazard (e2e17): every PATH dir holding ninja is dropped before vLLM starts; M is void without "Using TRITON Unquantized MoE
# backend".
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 260 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] pd2: $* #####"; }
pack() { cd "$OUT" && tar czf pd2_out.tgz $(ls pd2_* 2>/dev/null | grep -v pd2_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
nonj() {      # PATH without any ninja (as remote_mixb.sh)
    local d m f out=""
    local IFS=:
    for d in $PATH; do
        [ -z "$d" ] && continue
        if [ -e "$d/ninja" ]; then
            case "$d" in
                /usr/bin|/bin|/usr/local/bin|/usr/sbin|/sbin)
                    m=/root/nonj$(echo "$d" | tr / _); rm -rf "$m"; mkdir -p "$m"
                    for f in "$d"/*; do [ "${f##*/}" = ninja ] || ln -s "$f" "$m/" 2>/dev/null; done
                    echo "   PATH: $d holds ninja -> $m (its symlink mirror without ninja)"; out="$out:$m" ;;
                *) echo "   PATH: dropped $d (ninja)" ;;
            esac
        else
            out="$out:$d"
        fi
    done
    export PATH="${out#:}"
}
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/pd2_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
UV=$(command -v uv || echo $HOME/.local/bin/uv)
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- M would be void"; exit 3; fi
echo "ninja on PATH: none" | tee "$OUT/pd2_path.txt"; echo "PATH=$PATH" >> "$OUT/pd2_path.txt"

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins + ninja IN the venv, not on PATH)"
PYV=/root/vl/bin/python
if ! $PYV -c "import vllm, flashinfer, cutlass" >/dev/null 2>&1; then
    timeout 300 $UV venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 $UV venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 $UV pip install --python $PYV -q vllm==0.33.0 > "$OUT/pd2_pip.log" 2>&1
    timeout 400 $UV pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/pd2_pip.log" 2>&1
fi
[ -x /root/vl/bin/ninja ] || timeout 120 $UV pip install --python $PYV -q ninja >> "$OUT/pd2_pip.log" 2>&1   # an existing env without it
$PYV -c "import torch, vllm, flashinfer, triton, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'triton', triton.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/pd2_env.txt"
echo "venv ninja: $(ls /root/vl/bin/ninja 2>/dev/null || echo MISSING); PATH ninja: $(command -v ninja || echo none)" | tee -a "$OUT/pd2_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
K=/root/fq/kda-b200; cd $K
git rev-parse --short HEAD 2>/dev/null | tee "$OUT/pd2_rev.txt"
CACHES=${PD_CACHE:-stage/kda_b200_mixs_cache.tgz}
$PYV - "$CACHES" <<'PY' 2>&1 | tail -2 | tee "$OUT/pd2_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:400])
PY
grep -q '"installed": true' "$OUT/pd2_cache.txt" || echo "!! cache NOT installed: every kernel compiles on first use (minutes each)"

phase "U (short) _pack_conv2 tiles vs the first _pack_conv vs _pack vs vLLM's conv x 3, H32 8K / 16K, bitwise per tile"
CFG=${PD_CFG:-16,512,4,2}
if [ "$(left)" -ge 140 ]; then
    timeout 55 $PYV -u tests/pd_conv.py bench --reps 10 --cells "H32 8192,H32 16384" \
        --cfgs "16,512,4,2;32,512,4,2;64,512,4,2;32,512,4,4;16,256,4" --out "$OUT/pd2_bench.json" > "$OUT/pd2_bench.log" 2>&1
    echo "rc $?"; grep '^{' "$OUT/pd2_bench.log" | cut -c1-900; grep "^FAIL\|^PDCONV\|PD_BEST_CFG" "$OUT/pd2_bench.log"
    B=$(grep -o "PD_BEST_CFG=[0-9,]*" "$OUT/pd2_bench.log" | tail -1 | cut -d= -f2)
    if [ -n "$B" ] && ! grep -q "^FAIL" "$OUT/pd2_bench.log"; then CFG=$B; fi
else echo "skip U: $(left) s left"; fi
echo "KDA_PLUGIN_PD_CFG=$CFG" | tee "$OUT/pd2_cfg.txt"

phase "M Kimi-Linear-48B TP1: ours / ours:pd (T_max 4096) / ours:pdall, --check x1024, chunk2k + chunk8k, 3 reps"
MT=$(( $(left) - 15 )); [ "$MT" -lt 90 ] && MT=90
KDA_PLUGIN_PD_CFG=$CFG timeout $MT $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/pd2_model.jsonl" --gpu-mem 0.7 \
    --modes ours,ours:pd,ours:pdall --check --check-scale 1024 --reps ${PD_REPS:-3} --scen ${PD_SCEN:-chunk2k,chunk8k} --cache "$CACHES" \
    --deadline $(( END - 20 )) > "$OUT/pd2_model.log" 2>&1
echo "rc $?"
if grep -q "Using TRITON Unquantized MoE backend" "$OUT/pd2_model.log"; then echo "MoE backend: TRITON (ok)";
else echo "!! no 'Using TRITON Unquantized MoE backend' in the log: M VOID"; grep -i "MoE backend" "$OUT/pd2_model.log" | head -3; fi
grep '"kind": "meta"' "$OUT/pd2_model.log" | cut -c1-700
grep '"kind": "scen"' "$OUT/pd2_model.log" | cut -c1-1600
grep -i "Traceback\|Error" "$OUT/pd2_model.log" | grep -v "render_chat\|warmup" | head -4 | cut -c1-300
$PYV - "$OUT/pd2_model.jsonl" <<'PY' 2>&1 | tee "$OUT/pd2_summary.txt"
import json, sys
for ln in open(sys.argv[1]):
    r = json.loads(ln)
    if r.get("kind") != "scen":
        continue
    o, p, a = r.get("ms_ours"), r.get("ms_ours:pd"), r.get("ms_ours:pdall")
    q = lambda x, y: f"{x / y:.4f}" if x and y else "n/a"   # noqa: E731
    c = r.get("counters", {})
    print(f"{r['scen']:9s} ours {o} ours:pd {p} ours:pdall {a}  pd/ours {q(p, o)}  pdall/ours {q(a, o)}"
          f"  pd_calls pd {c.get('ours:pd', {}).get('pd_calls', 0)} pdall {c.get('ours:pdall', {}).get('pd_calls', 0)}"
          f"  tmax_skip {c.get('ours:pd', {}).get('pd_tmax_skip', 0)}  check o_rel ours {r.get('check_o_rel_max')}"
          f" pd {r.get('check_o_rel_max_ours_pd')} pdall {r.get('check_o_rel_max_ours_pdall')}"
          f"  ndiff pd {r.get('check_pd_qkv_ndiff_ours_pd')}/{r.get('check_pd_state_ndiff_ours_pd')}"
          f" pdall {r.get('check_pd_qkv_ndiff_ours_pdall')}/{r.get('check_pd_state_ndiff_ours_pdall')}"
          f"  fallbacks {r.get('fallbacks')} errors {r.get('errors')}")
PY
