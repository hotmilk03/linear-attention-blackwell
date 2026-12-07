#!/bin/bash
# gdne2e (12-06): our GDN kernel inside vLLM 0.33 on one B200 -- Qwen3.5-4B TP1 whole model (dummy weights, eager), plugin modes
#   vllm / ours / ours:copy alternating, --check x1024 (each mode's per-call o / state vs vLLM's FlashInfer GDN on the same clamped gate;
#   fp64 sequential reference on the first chunk2k calls) then TTFT reps; then Qwen3.5-9B (vllm / ours) only if the deadline allows.
#   Model + decision rules: ksc/plan/gdn/GDN_E2E.md, results/gdne2e/PREREG_GDNE2E.md.  Branch gdn-e2e.
# Box: vast host 379418 (Verda closed 12-06), <= 4 min remote incl. the ~50-60 s env install (DEADLINE_EPOCH default start + 240 s).
# PATH / ninja (vast images carry one on the default PATH: b200r4's FlashInfer-TRTLLM MoE JIT ate the run; e2e17's cubin downloads):
#   every PATH dir holding ninja is dropped (system dirs: a symlink mirror without it, as e2e-kda remote_pd.sh nonj) before python starts,
#   the run aborts if one survives; vllm_gdn_model.py strips again in-process and the plugin puts the venv bin back at the first GDN op
#   call (after the engine is built: FlashInfer's GDN JIT).  MoE configs: a run whose log lacks 'Using TRITON Unquantized MoE backend'
#   is VOID (both models here are dense -- vLLM prints no MoE backend line for them; the rule is coded for a 35B-A3B swap).
set -u
FQ=${FQ:-/root/fq}
K=$FQ/kda-b200
OUT=${GE_OUT:-$FQ/out}; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 240 ))}
PYV=${PYV:-/root/vl/bin/python}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] gdne2e: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
pack() { cd "$OUT" && tar czf ge_out.tgz $(ls ge_* 2>/dev/null | grep -v ge_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -12; }
trap 'pack; echo "REMOTE DONE"' EXIT
nonj() {      # PATH without any ninja (e2e-kda remote_pd.sh / remote_mixb.sh)
    local d m f out=""
    local IFS=:
    for d in $PATH; do
        [ -z "$d" ] && continue
        if [ -e "$d/ninja" ]; then
            case "$d" in
                /usr/bin|/bin|/usr/local/bin|/usr/sbin|/sbin)
                    m=${GE_NONJ:-/root}/nonj$(echo "$d" | tr / _); rm -rf "$m"; mkdir -p "$m"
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
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/ge_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

[ "${GE_SKIP_ENV:-0}" = 1 ] || command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
UV=$(command -v uv || echo $HOME/.local/bin/uv)
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- the vLLM runs would be void"; exit 3; fi
echo "ninja on PATH: none" | tee "$OUT/ge_path.txt"; echo "PATH=$PATH" >> "$OUT/ge_path.txt"

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins + ninja IN the venv, not on PATH)"
if [ "${GE_SKIP_ENV:-0}" != 1 ] && ! $PYV -c "import vllm, flashinfer, cutlass" >/dev/null 2>&1; then
    timeout 300 $UV venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 $UV venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 $UV pip install --python $PYV -q vllm==0.33.0 > "$OUT/ge_pip.log" 2>&1
    timeout 400 $UV pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/ge_pip.log" 2>&1
fi
[ "${GE_SKIP_ENV:-0}" = 1 ] || [ -x /root/vl/bin/ninja ] || timeout 120 $UV pip install --python $PYV -q ninja >> "$OUT/ge_pip.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_ENABLE_V1_MULTIPROCESSING=0
{ $PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1
  echo "venv ninja: $(ls /root/vl/bin/ninja 2>/dev/null || echo MISSING); PATH ninja: $(command -v ninja || echo none)"; } | tee "$OUT/ge_env.txt"
cd "$K" || { echo "!! no $K (the job wrapper copies .wt/gdn-e2e there)"; exit 2; }
CACHE=${GE_CACHE:-stage/kda_b200_gdne2e_cache.tgz}
CFG=${GE_CFG:-$FQ/results/gdne2e/cfg}

if [ "${GE_L2BITWISE:-0}" = 1 ]; then     # GDN L2 box (results/gdnl2/BOX_PLAN.md): the kernel A / B before the model runs
    phase "0b GDN L2 kernel bitwise: ours vs ours:l2 (8K / 2K / 16K, 4 layers each: fresh / captured / graphed)"
    timeout -k 10 60 $PYV -u e2e/vllm_gdn.py l2bitwise --cache "$CACHE" --no-check > "$OUT/ge_l2bitwise.log" 2>&1
    echo "rc $? (l2bitwise)" | tee -a "$OUT/ge_rc.txt"; grep "^L2BITWISE\|GDN_L2" "$OUT/ge_l2bitwise.log" | cut -c1-700
fi

run_model() {      # label cfg modes scen reps extra...
    local L=$1 C=$2 M=$3 S=$4 N=$5; shift 5
    local T=$(( $(left) - 15 ))
    if [ "$T" -lt 50 ]; then echo "deadline: skip $L ($(left) s left)"; return; fi
    timeout -k 10 $T $PYV -u e2e/vllm_gdn_model.py --model "$C" --out "$OUT/ge_$L.jsonl" --modes "$M" --scen "$S" --reps $N \
        --gpu-mem 0.7 --cache "$CACHE" --deadline $(( $(date +%s) + T - 20 )) "$@" > "$OUT/ge_$L.log" 2>&1
    echo "rc $? ($L)" | tee -a "$OUT/ge_rc.txt"
    grep '"kind": "meta"' "$OUT/ge_$L.log" | cut -c1-700
    grep '"kind": "scen"' "$OUT/ge_$L.log" | cut -c1-900
    grep -m3 -E "Traceback|Error|OOM|out of memory" "$OUT/ge_$L.log" | grep -v "chat template\|base.py:3[0-9][0-9]\]" | cut -c1-300
    if $PYV -c "import json,sys; c=json.load(open(sys.argv[1]+'/config.json')); sys.exit(0 if (c.get('num_experts') or c.get('text_config',{}).get('num_experts')) else 1)" "$C"; then
        grep -q "Using TRITON Unquantized MoE backend" "$OUT/ge_$L.log" && echo "MoE backend TRITON ($L)" || echo "VOID $L: MoE backend not TRITON" | tee -a "$OUT/ge_rc.txt"
    fi
    pkill -f "e2e/vllm_gdn_model.py" 2>/dev/null; sleep 1
}

phase "1 Qwen3.5-4B TP1 (16/32): vllm / ours / ours:copy, check (x1024, fp64 on 2 chunk2k calls) + 7 reps"
# GE_MODES1 / GE_MODES2 / GE_EXTRA: the $0 rehearsal on a 5090 (ref modes, --gdn-backend triton); the box uses the defaults
# shellcheck disable=SC2086
run_model qwen35_4b "$CFG/qwen35_4b" ${GE_MODES1:-vllm,ours,ours:copy} ${GE_SCEN:-chunk8k,chunk16k,chunk2k} ${GE_REPS:-7} --check --check-scale 1024 --check-fp32 2 ${GE_EXTRA:-}

phase "2 Qwen3.5-9B TP1 (16/32): vllm / ours, 5 reps (only with >= 75 s left)"
# shellcheck disable=SC2086
if [ "$(left)" -ge 75 ]; then run_model qwen35_9b "$CFG/qwen35_9b" ${GE_MODES2:-vllm,ours} chunk8k,chunk16k 5 --check --check-scale 1024 ${GE_EXTRA:-}; else echo "deadline: 9B skipped ($(left) s left)"; fi

phase "summary (PREREG_GDNE2E decision rules)"
$PYV - "$OUT" <<'PY'
import json, sys, glob, os
out = sys.argv[1]
PRED = {("qwen35_4b", "chunk8k", "ours"): (0.9891, 0.9966), ("qwen35_4b", "chunk16k", "ours"): (0.9874, 0.9970),     # GDN_E2E.md
        ("qwen35_4b", "chunk8k", "ours:copy"): (1.0012, 1.0147), ("qwen35_4b", "chunk16k", "ours:copy"): (0.9996, 1.0154),
        ("qwen35_4b", "chunk2k", "ours"): (0.97, 1.02), ("qwen35_4b", "chunk2k", "ours:copy"): (0.97, 1.03),
        ("qwen35_9b", "chunk8k", "ours"): (0.9916, 0.9965), ("qwen35_9b", "chunk16k", "ours"): (0.9899, 0.9963)}
L2PRED = {"chunk8k": (0.9877, 0.9908), "chunk16k": (0.9885, 0.9908), "chunk2k": (0.985, 1.01)}   # ours:l2 / ours (results/gdnl2/BOX_PLAN.md)
for f in sorted(glob.glob(os.path.join(out, "ge_*.jsonl"))):
    lab = os.path.basename(f)[3:-6]
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "meta":
            print(lab, "meta", {k: r.get(k) for k in ("arch", "desc", "ninja_at_start", "path_stripped", "ninja_after", "prep_sha_ok")})
        if r["kind"] != "scen":
            continue
        void = []
        for m in ("ours", "ours:copy", "ours:l2"):
            if f"ratio_{m}_vllm" not in r:
                continue
            sfx = "_" + m.replace(":", "_")
            o, s_ = r.get("check_o_rel_max" + sfx), r.get("check_state_rel_max" + sfx)
            if o is None or o > 2e-2 or (s_ or 0) > 2e-2:
                void.append(f"{m} check o {o} st {s_}")
        if r.get("errors"):
            void.append(f"errors {r['errors'][:1]}")
        tc = r.get("timed_counts", {}).get("ours", {})
        # GO shapes: every timed GDN call of MODE ours in place and graphed, none falls back
        if tc and (tc.get("copied") or tc.get("fallback") or tc.get("ours") != tc.get("graphed")):
            void.append(f"MODE ours timed calls not all in place + graphed: {tc}")
        t2 = r.get("timed_counts", {}).get("ours:l2", {})
        # GDN L2: every timed call of MODE ours:l2 skips the prep (l2) and replays the conv-pointer graph; no miss, no fallback
        if t2 and (t2.get("fallback") or t2.get("l2_miss") or t2.get("copied") or not (t2.get("ours") == t2.get("l2") == t2.get("graphed"))):
            void.append(f"MODE ours:l2 timed calls not all L2 + graphed: {t2} l2fb {r.get('d_l2fb')} l2_ptrs {r.get('l2_ptrs')}")
        line = f"{lab:10s} {r['scen']:9s} vllm {r.get('ms_vllm')} ms"
        if "ratio_ours:l2_ours" in r:
            x = r["ratio_ours:l2_ours"]
            lo, hi = L2PRED.get(r["scen"], (None, None))
            tag = "" if lo is None else ("IN" if lo - 0.003 <= x <= hi + 0.003 else ("BETTER" if x < lo else "WORSE"))
            line += f" | ours:l2 / ours {x:.4f} pred [{lo}, {hi}] {tag} (l2 calls {t2.get('l2')} graphed {t2.get('graphed')})"
        for m in ("ours", "ours:copy", "ours:l2"):
            x = r.get(f"ratio_{m}_vllm")
            if x is None:
                continue
            lo, hi = PRED.get((lab, r["scen"], m), (None, None))
            tag = "" if lo is None else ("IN" if lo - 0.003 <= x <= hi + 0.003 else ("BETTER" if x < lo else "WORSE"))
            line += f" | {m} {x:.4f} pred [{lo}, {hi}] {tag}"
        line += (f" | ours calls {r.get('d_ours')} inplace {r.get('d_inplace')} copied {r.get('d_copied')} graphed {r.get('d_graphed')}"
                 f" fb {r.get('d_fb')} arm {r.get('arm')} sg {r.get('sg')} gvm {r.get('gvm')}")
        line += "" if not void else "  VOID: " + "; ".join(void)
        print(line)
        for k in r:
            if k.startswith("check_fp32"):
                print("   ", k, r[k])
PY
