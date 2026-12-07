#!/bin/bash
# pd (12-06, prepared, NOT enqueued): the plugin's P + D lever on one B200, <= 6 min remote (DEADLINE_EPOCH default start + 360 s; Verda
# spot $4.03/h -> < $1 with boot / teardown).  ksc/plan/e2e/PD_LEVER.md, PREREG results/pd/PREREG_PD.md.  Tree: branch e2e-kda at the
# commit named in the PREREG; stage/: kda_b200_mixs_cache.tgz (no kernel / forward.py / router change since its 4fcd788 sources),
# kimi48_cfg.
#   U  tests/pd_conv.py bench: per-layer GPU times of vLLM's conv x 3, _pack, _pack_conv per tile config (bitwise vs vLLM's conv on this
#      B200 for every config), H32 8K / 16K / mixu8k, H16 8K, H32 2K -> PD_BEST_CFG (the fastest bitwise config over H32 8K + 16K)
#   M  Kimi-Linear-48B TP1 whole model (dummy weights, eager), modes vllm / ours / ours:pd (KDA_PLUGIN_PD_CFG = U's pick), --check
#      x1024 (o / state vs vLLM's kernel + P + D's own bitwise check of the conv'd rows / conv states the call consumed), chunk8k /
#      chunk16k / mixu8k (+ chunk2k last, if the deadline allows: the host-bound row), 7 reps alternating
# Vast / image hazard (e2e17): every PATH dir holding ninja is dropped before vLLM starts; M is void without "Using TRITON Unquantized MoE
# backend".
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 360 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] pd: $* #####"; }
pack() { cd "$OUT" && tar czf pd_out.tgz $(ls pd_* 2>/dev/null | grep -v pd_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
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
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/pd_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
UV=$(command -v uv || echo $HOME/.local/bin/uv)
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- M would be void"; exit 3; fi
echo "ninja on PATH: none" | tee "$OUT/pd_path.txt"; echo "PATH=$PATH" >> "$OUT/pd_path.txt"

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins + ninja IN the venv, not on PATH)"
PYV=/root/vl/bin/python
if ! $PYV -c "import vllm, flashinfer, cutlass" >/dev/null 2>&1; then
    timeout 300 $UV venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 $UV venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 $UV pip install --python $PYV -q vllm==0.33.0 > "$OUT/pd_pip.log" 2>&1
    timeout 400 $UV pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/pd_pip.log" 2>&1
fi
[ -x /root/vl/bin/ninja ] || timeout 120 $UV pip install --python $PYV -q ninja >> "$OUT/pd_pip.log" 2>&1   # an existing env without it
$PYV -c "import torch, vllm, flashinfer, triton, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'triton', triton.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/pd_env.txt"
echo "venv ninja: $(ls /root/vl/bin/ninja 2>/dev/null || echo MISSING); PATH ninja: $(command -v ninja || echo none)" | tee -a "$OUT/pd_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
K=/root/fq/kda-b200; cd $K
git rev-parse --short HEAD 2>/dev/null | tee "$OUT/pd_rev.txt"
CACHES=${PD_CACHE:-stage/kda_b200_mixs_cache.tgz}
$PYV - "$CACHES" <<'PY' 2>&1 | tail -2 | tee "$OUT/pd_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:400])
PY
grep -q '"installed": true' "$OUT/pd_cache.txt" || echo "!! cache NOT installed: every kernel compiles on first use (minutes each)"

phase "U _pack_conv vs _pack vs vLLM's conv x 3 on this B200 (+ bitwise per tile config)"
CFG=${PD_CFG:-16,256,4}
if [ "$(left)" -ge 200 ]; then
    timeout 75 $PYV -u tests/pd_conv.py bench --reps 10 --cfgs "16,256,4;8,256,4;32,256,4;16,512,8;32,512,8;64,256,8" \
        --out "$OUT/pd_bench.json" > "$OUT/pd_bench.log" 2>&1
    echo "rc $?"; grep '^{' "$OUT/pd_bench.log" | cut -c1-700; grep "^FAIL\|^PDCONV\|PD_BEST_CFG" "$OUT/pd_bench.log"
    B=$(grep -o "PD_BEST_CFG=[0-9,]*" "$OUT/pd_bench.log" | tail -1 | cut -d= -f2)
    if [ -n "$B" ] && ! grep -q "^FAIL" "$OUT/pd_bench.log"; then CFG=$B; fi
else echo "skip U: $(left) s left"; fi
echo "KDA_PLUGIN_PD_CFG=$CFG" | tee "$OUT/pd_cfg.txt"

phase "M Kimi-Linear-48B TP1: vllm / ours / ours:pd, --check x1024, chunk8k / chunk16k / mixu8k (+ chunk2k if time), 7 reps"
MT=$(( $(left) - 25 )); [ "$MT" -lt 120 ] && MT=120
KDA_PLUGIN_PD_CFG=$CFG timeout $MT $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/pd_model.jsonl" --gpu-mem 0.7 \
    --modes vllm,ours,ours:pd --check --check-scale 1024 --reps ${PD_REPS:-7} --scen ${PD_SCEN:-chunk8k,chunk16k,mixu8k,chunk2k} --cache "$CACHES" \
    --deadline $(( END - 30 )) > "$OUT/pd_model.log" 2>&1
echo "rc $?"
if grep -q "Using TRITON Unquantized MoE backend" "$OUT/pd_model.log"; then echo "MoE backend: TRITON (ok)";
else echo "!! no 'Using TRITON Unquantized MoE backend' in the log: M VOID"; grep -i "MoE backend" "$OUT/pd_model.log" | head -3; fi
grep '"kind": "meta"' "$OUT/pd_model.log" | cut -c1-600
grep '"kind": "scen"' "$OUT/pd_model.log" | cut -c1-1400
grep -i "Traceback\|Error" "$OUT/pd_model.log" | grep -v "render_chat\|warmup" | head -4 | cut -c1-300
$PYV - "$OUT/pd_model.jsonl" <<'PY' 2>&1 | tee "$OUT/pd_summary.txt"
import json, sys
for ln in open(sys.argv[1]):
    r = json.loads(ln)
    if r.get("kind") != "scen":
        continue
    v, o, p = r.get("ms_vllm"), r.get("ms_ours"), r.get("ms_ours:pd")
    q = lambda a, b: f"{a / b:.4f}" if a and b else "n/a"   # noqa: E731
    print(f"{r['scen']:9s} vllm {v} ours {o} ours:pd {p}  pd/ours {q(p, o)}  ours/vllm {q(o, v)}"
          f"  check o_rel ours {r.get('check_o_rel_max')} pd {r.get('check_o_rel_max_ours_pd')}  pd_qkv_ndiff {r.get('check_pd_qkv_ndiff_ours_pd')}"
          f" pd_state_ndiff {r.get('check_pd_state_ndiff_ours_pd')} cover {r.get('check_pd_cover_ours_pd')} fallbacks {r.get('fallbacks')}"
          f" errors {r.get('errors')}")
PY
