#!/bin/bash
# graph-regime TTFT (12-06, prepared, NOT enqueued): ONE vast B200 box under $1 ($7.50/h host 379418, cap 0.95 -> ~4.4 min remote incl.
# the ~50 s env; DEADLINE_EPOCH default start + 260 s).  ksc/plan/e2e/GRAPH_TTFT.md, PREREG results/graphttft/PREREG_GRAPHTTFT.md.
# Tree: branch e2e-kda at the commit named there; stage/: kda_b200_mixs_cache.tgz (the chunk2k / 8k / 16k arms of pd4-pd6), kimi48_cfg.
#   G  Kimi-Linear-48B TP1 whole model (dummy weights), --regime graph: enforce_eager=False -> vLLM 0.33's breakable CUDA graphs (auto-on
#      for KimiLinearForCausalLM, no torch.compile), capture sizes = the steps (2048, 8192, 16384: each prefill step replays its graph,
#      KDA _forward incl. our op and MLA attention run as eager breaks); modes vllm / ours (P + D default), --check x1024, chunk8k,
#      chunk16k, chunk2k (deadline-skipped in that order), GT_REPS (5) reps alternating
#   E  the same model, --regime eager (every earlier box), vllm / ours, the same scenarios, no check (G checked the same calls), if >= 75 s
#      are left: the same-box regime contrast
#   GT_PHASES=G,E (default) | G | E (a second box for E if G's boot -- FA4 MLA-prefill JIT warmup, unmeasurable off SM100 -- left < 75 s);
#   GT_SCEN, GT_REPS (5), GT_E_RESERVE (95), GT_CACHE.  The graph regime blocks TileLang (vllm_model.py: tvm-ffi clash in vLLM's JIT monitor)
# Vast / image hazard (e2e17): every PATH dir holding ninja is dropped before vLLM starts; a run is void without "Using TRITON Unquantized
# MoE backend".  A graph run is void unless every timed KDA call of both modes ran inside a piecewise replay (counters cg_pw == calls).
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 260 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] gt: $* #####"; }
pack() { cd "$OUT" && tar czf gt_out.tgz $(ls gt_* 2>/dev/null | grep -v gt_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
trap 'pack; echo "REMOTE DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
nonj() {      # PATH without any ninja (as remote_pd2.sh)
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
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/gt_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
UV=$(command -v uv || echo $HOME/.local/bin/uv)
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- the runs would be void"; exit 3; fi
echo "ninja on PATH: none" | tee "$OUT/gt_path.txt"; echo "PATH=$PATH" >> "$OUT/gt_path.txt"

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins + ninja IN the venv, not on PATH)"
PYV=/root/vl/bin/python
if ! $PYV -c "import vllm, flashinfer, cutlass" >/dev/null 2>&1; then
    timeout 300 $UV venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 $UV venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 $UV pip install --python $PYV -q vllm==0.33.0 > "$OUT/gt_pip.log" 2>&1
    timeout 400 $UV pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/gt_pip.log" 2>&1
fi
[ -x /root/vl/bin/ninja ] || timeout 120 $UV pip install --python $PYV -q ninja >> "$OUT/gt_pip.log" 2>&1   # an existing env without it
$PYV -c "import torch, vllm, flashinfer, triton, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'triton', triton.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/gt_env.txt"
echo "venv ninja: $(ls /root/vl/bin/ninja 2>/dev/null || echo MISSING); PATH ninja: $(command -v ninja || echo none)" | tee -a "$OUT/gt_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
K=/root/fq/kda-b200; cd $K
git rev-parse --short HEAD 2>/dev/null | tee "$OUT/gt_rev.txt"
CACHES=${GT_CACHE:-stage/kda_b200_mixs_cache.tgz}
$PYV - "$CACHES" <<'PY' 2>&1 | tail -2 | tee "$OUT/gt_cache.txt"
import json, sys
sys.path.insert(0, ".")
from kda_b200 import jit
for c in sys.argv[1].split(","):
    r = jit.cache_install(c)
    print(json.dumps({k: v for k, v in r.items() if k != "versions"})[:400])
PY
grep -q '"installed": true' "$OUT/gt_cache.txt" || echo "!! cache NOT installed: every kernel compiles on first use (minutes each)"
SCEN=${GT_SCEN:-chunk8k,chunk16k,chunk2k}
REPS=${GT_REPS:-5}
PHASES=${GT_PHASES:-G,E}                      # G,E (default) | G (graph only) | E (eager only: the split's second box)

phase "G Kimi-Linear-48B TP1, --regime graph (capture = the steps): vllm / ours, --check x1024, $SCEN, $REPS reps"
if [[ ",$PHASES," == *",G,"* ]]; then
RES=${GT_E_RESERVE:-95}                       # G starts no scenario after the first with < RES s left (one runs ~10-25 s): E keeps >= 75 s
GT=$(( $(left) - 10 )); [ "$GT" -lt 90 ] && GT=90
# gt1 (12-06): graph capture runs vLLM's dummy decode batches through MLA decode; the default FLASHINFER_MLA JIT-builds its trtllm fmha module
# and needs ninja (kept off PATH for the MoE choice) -> FileNotFoundError.  CUTLASS_MLA is compiled into vLLM (mixb used it); both modes share it.
timeout $GT $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/gt_graph.jsonl" --gpu-mem 0.7 --regime graph \
    --modes vllm,ours --check --check-scale 1024 --reps $REPS --scen $SCEN --cache "$CACHES" --deadline $(( END - RES )) --first-free 1 \
    --attn-backend ${GT_ATTN:-CUTLASS_MLA} > "$OUT/gt_graph.log" 2>&1
echo "rc $?"
grep -h "Using TRITON Unquantized MoE backend" "$OUT/gt_graph.log" | head -1 | cut -c1-160 || true
grep -q "Using TRITON Unquantized MoE backend" "$OUT/gt_graph.log" || { echo "!! no 'Using TRITON Unquantized MoE backend': G VOID"; grep -i "MoE backend" "$OUT/gt_graph.log" | head -3; }
grep -h "BREAKABLE\|Breakable CUDA graph\|Graph capturing finished\|Estimated CUDA graph memory\|Capturing CUDA graphs" "$OUT/gt_graph.log" | cut -c1-200 | sort | uniq -c | head -8
grep '"kind": "meta"' "$OUT/gt_graph.log" | cut -c1-400
grep '"kind": "meta"' "$OUT/gt_graph.log" | grep -o '"graph": {.*' | cut -c1-700
grep '"kind": "scen"' "$OUT/gt_graph.log" | cut -c1-1200
grep -i "Traceback\|Error" "$OUT/gt_graph.log" | grep -v "render_chat\|warmup\|Tokenizer not available" | head -4 | cut -c1-300
grep -h "JIT kernel warmup finished\|init engine (profile" "$OUT/gt_graph.log" | cut -c1-160      # the graph boot's JIT warmup (FA4 MLA prefill compiles)
else echo "skip G (GT_PHASES=$PHASES)"; fi

phase "E the same model, --regime eager: vllm / ours, $SCEN, $REPS reps (same-box contrast)"
if [[ ",$PHASES," != *",E,"* ]]; then echo "skip E (GT_PHASES=$PHASES)"
elif [ "$(left)" -ge 75 ]; then
    ET=$(( $(left) - 8 ))
    timeout $ET $PYV -u e2e/vllm_model.py --model stage/kimi48_cfg --out "$OUT/gt_eager.jsonl" --gpu-mem 0.7 --regime eager \
        --modes vllm,ours --reps $REPS --scen $SCEN --cache "$CACHES" --deadline $(( END - 15 )) > "$OUT/gt_eager.log" 2>&1
    echo "rc $?"
    grep -q "Using TRITON Unquantized MoE backend" "$OUT/gt_eager.log" && echo "MoE backend: TRITON (ok)" || echo "!! E: no TRITON MoE line: E VOID"
    grep '"kind": "scen"' "$OUT/gt_eager.log" | cut -c1-700
else echo "skip E: $(left) s left"; fi

phase "summary"
$PYV - "$OUT/gt_graph.jsonl" "$OUT/gt_eager.jsonl" "$OUT/gt_graph.log" <<'PY' 2>&1 | tee "$OUT/gt_summary.txt"
import json, os, re, sys
def load(p):
    meta, sc = {}, {}
    if os.path.exists(p):
        for ln in open(p):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("kind") == "meta":
                meta = r
            elif r.get("kind") == "scen":
                sc[r["scen"]] = r
    return meta, sc
mg, g = load(sys.argv[1])
me, e = load(sys.argv[2])
gi = mg.get("graph", {})
cap = re.findall(r"Graph capturing finished in (\d+) secs, took ([0-9.]+) GiB", open(sys.argv[3]).read()) if os.path.exists(sys.argv[3]) else []
print(f"boot s: graph {mg.get('boot_s')} eager {me.get('boot_s')}; capture {cap}; breakable {gi.get('breakable_env')} cc_mode {gi.get('cc_mode')} "
      f"cudagraph_mode {gi.get('cudagraph_mode')} sizes {gi.get('capture_sizes')}")
print("breakable entries:", [(x["num_tokens"], x["graphs"], x["eager_breaks"]) for x in gi.get("breakable_entries", [])])
q = lambda x, y: f"{x / y:.4f}" if x and y else "n/a"   # noqa: E731
for s in sorted(set(g) | set(e), key=lambda s: ["chunk8k", "chunk16k", "chunk2k"].index(s) if s in ("chunk8k", "chunk16k", "chunk2k") else 9):
    G, E = g.get(s, {}), e.get(s, {})
    cg = {m: (d.get("calls", 0), d.get("cg_pw", 0), d.get("cg_none", 0), d.get("cg_cap", 0)) for m, d in G.get("counters", {}).items()}
    valid = bool(cg) and all(c > 0 and pw == c and not n and not k for c, pw, n, k in cg.values()) and not G.get("fallbacks") and not G.get("errors")
    print(f"{s:9s} GRAPH vllm {G.get('ms_vllm')} ours {G.get('ms_ours')} ours/vllm {q(G.get('ms_ours'), G.get('ms_vllm'))} valid {valid} "
          f"(calls, cg_pw, cg_none, cg_cap) {cg} | EAGER vllm {E.get('ms_vllm')} ours {E.get('ms_ours')} ours/vllm {q(E.get('ms_ours'), E.get('ms_vllm'))}"
          f" | graph/eager vllm {q(G.get('ms_vllm'), E.get('ms_vllm'))} ours {q(G.get('ms_ours'), E.get('ms_ours'))}"
          f" | check o {G.get('check_o_rel_max')} state {G.get('check_state_rel_max')} pd ndiff {G.get('check_pd_qkv_ndiff')}/{G.get('check_pd_state_ndiff')}"
          f" paths {G.get('check_by_path')} plugin {G.get('counters', {}).get('ours', {})}")
PY
