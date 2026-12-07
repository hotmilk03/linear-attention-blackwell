#!/bin/bash
# mtpab (12-06, prepared, NOT enqueued): ONE vast B200 box of the 2x2 {vllm, ours} x {MTP off, MTP on} ablation on a GLM-5.3-Flash
# stand-in.  vast host 379418, $7.50/h, cap 0.95 -> ~4.4 min remote incl. the ~50-60 s env; DEADLINE_EPOCH default start + 260 s.
# Plan ksc/plan/e2e_share/MTP_ABLATION.md (section 6 = the box list), PREREG results/mtpab/PREREG_MTPAB.md, model e2e/mtpab_model.py.
# One box = one engine = one MTP setting x one prefill regime; both kernel modes alternate inside it (vllm = FlashKDA, ours = kda_b200 via
# e2e/glm_kda.py).  Knobs (env):
#   MTPAB_MTP     off | on                    MTPAB_K / MTPAB_ALPHA  3 / 3.0 (synthetic acceptance length; MTP on only)
#   MTPAB_REGIME  graph | eager               graph: capture sizes + 2048,4096,8192 (prefill steps replay breakable piecewise graphs; only
#                                             KDA _forward / DSA attention run eagerly); eager: decode sizes only (vLLM's default ceiling
#                                             1024 on SM100 leaves 2K / 8K prefill steps eager)
#   MTPAB_CELLS   default c1:p8192:n64:r3,c1:p8192:n512:r2,c16:p2048:n256:r32 (priority order; a cell is skipped when < 40 s are left)
#   MTPAB_LAYERS  16 (12 KDA + 4 DSA + 16 MoE; target s16 of the model) -- 8 if an earlier box showed boot > 150 s
#   MTPAB_REPS 2, MTPAB_TAG (file names), MTPAB_CACHE stage/kda_b200_mtpab_cache.tgz (gate results/mtpab/gate/covP.sh),
#   MTPAB_DEEPGEMM 0 (VLLM_USE_DEEP_GEMM: its boot JIT does not fit the box)
# Stand-in = one TP4 rank (KDA H16, DSA 16 heads, MoE 288 x 512 FP8 dummy weights, vocab / 4), no mHC, no all-reduce.  The driver keeps
# TileLang unloaded (its tvm-ffi 0.1.11 ABI aborts against the CuTe-DSL pin 0.1.15.post1 at GLM boot).  P + D (KDA_PLUGIN_PD, default on
# since 1357c94) patches only Kimi's KDA layer: it does not apply to GLM.  5090 smoke of the same flow: results/mtpab/smoke5090/ (951708).
# Vast / image hazard (e2e17): every PATH dir holding ninja is dropped before vLLM starts (FlashInfer JIT MoE); the log must name a non-
# FlashInfer Fp8 MoE backend, else the run is void.
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 260 ))}
MTP=${MTPAB_MTP:-off}; RG=${MTPAB_REGIME:-graph}; L=${MTPAB_LAYERS:-16}; REPS=${MTPAB_REPS:-2}
TAG=${MTPAB_TAG:-${MTP}_${RG}_l${L}}
CELLS=${MTPAB_CELLS:-c1:p8192:n64:r3,c1:p8192:n512:r2,c16:p2048:n256:r32}
CAP=1,2,4,8,16,32,64,128; [ "$RG" = graph ] && CAP=$CAP,2048,4096,8192
# Time limits (user, 12-06: strict limits, no hung phase on a paid box): TO N cmd... = timeout -k 5 (SIGKILL 5 s after SIGTERM) with N
# clipped to the box deadline END - 10 s (never below 5 s), so no phase can outlive the deadline.
tl() { local l=$(( END - $(date +%s) - 10 )); [ "$l" -lt 5 ] && l=5; [ "$1" -lt "$l" ] && echo "$1" || echo "$l"; }
TO() { local n=$1; shift; timeout -k 5 "$(tl "$n")" "$@"; }
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] mtpab $TAG: $* #####"; }
pack() { cd "$OUT" && tar czf mtpab_${TAG}_out.tgz $(ls mtpab_${TAG}* 2>/dev/null | grep -v _out.tgz) 2>/dev/null; ls -la "$OUT" | tail -10; }
trap 'pack; echo "REMOTE DONE"' EXIT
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
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/mtpab_${TAG}_smi.txt" || exit 1
nproc > "$OUT/mtpab_${TAG}_cpu.txt"; grep -m1 "model name" /proc/cpuinfo >> "$OUT/mtpab_${TAG}_cpu.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
UV=$(command -v uv || echo $HOME/.local/bin/uv)
nonj
if command -v ninja >/dev/null 2>&1; then echo "!! ninja still on PATH: $(command -v ninja) -- void"; exit 3; fi

phase "0 env /root/vl (vllm 0.33.0 + the kda_b200 pins + ninja IN the venv, not on PATH)"
PYV=/root/vl/bin/python
if ! $PYV -c "import vllm, flashinfer, cutlass" >/dev/null 2>&1; then
    TO 300 $UV venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || TO 300 $UV venv /root/vl --python 3.11 >/dev/null 2>&1
    TO 600 $UV pip install --python $PYV -q vllm==0.33.0 > "$OUT/mtpab_${TAG}_pip.log" 2>&1
    TO 400 $UV pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja >> "$OUT/mtpab_${TAG}_pip.log" 2>&1
fi
TO 90 $PYV -c "import torch, vllm, flashinfer, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/mtpab_${TAG}_env.txt"
export PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/fq/flash-linear-attention:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
# DeepGEMM (vendored in vLLM 0.33) JIT-warms ~240 kernels at boot (5090 smoke: ~1 min) -> off by default on a 4.4-min box; the FP8
# GEMMs / MoE then use vLLM's prebuilt CUTLASS (or Triton) in both kernel modes alike.  MTPAB_DEEPGEMM=1 restores vLLM's default.
export VLLM_USE_DEEP_GEMM=${MTPAB_DEEPGEMM:-0}
K=/root/fq/kda-b200; cd $K
CACHES=${MTPAB_CACHE:-stage/kda_b200_mtpab_cache.tgz}

# GLM boot environment: FlashInfer's AOT fmha_gen + FMHA cubins (0b) and a CUDA 13.0 nvcc for DeepGEMM (0c), see e2e/glm_env.sh
source $K/e2e/glm_env.sh

phase "1 stand-in config (rank-of 4, $L layers, FP8 MoE, no mHC)"
TO 60 $PYV e2e/mtp_ablation.py build-cfg --out "$OUT/mtpab_${TAG}_cfg" --rank-of 4 --layers $L --mlp-sparse 1 --quant fp8 --mhc 0 \
    | tee "$OUT/mtpab_${TAG}_standin.json"

phase "2 run: MTP $MTP (k ${MTPAB_K:-3}, alpha ${MTPAB_ALPHA:-3.0}), prefill $RG (capture $CAP), modes vllm / ours, cells $CELLS"
MT=$(( END - $(date +%s) - 12 ))
[ "$MT" -lt 60 ] && { echo "!! ${MT}s left: no run"; exit 4; }
timeout -k 10 $MT $PYV -u e2e/mtp_ablation.py run --model "$OUT/mtpab_${TAG}_cfg" --out "$OUT/mtpab_${TAG}.jsonl" --mtp $MTP \
    --k ${MTPAB_K:-3} --alpha ${MTPAB_ALPHA:-3.0} --modes vllm,ours --cells $CELLS --reps $REPS --chunk 8192 --gpu-mem 0.85 \
    --capture $CAP --check --check-scale 1024 --cache "$CACHES" --deadline $(( END - 15 )) > "$OUT/mtpab_${TAG}.log" 2>&1
echo "rc $?"
grep -h "Fp8 MoE backend\|attention backend\|Using .*MLA\|Breakable CUDA graph\|Graph capturing finished\|DeepGEMM\|Traceback\|Fetching\|Building JIT module\|Failed to load AOT\|Error" "$OUT/mtpab_${TAG}.log" | cut -c1-220 | sort | uniq -c | head -14
if grep -q "Using FLASHINFER[A-Z_]* Fp8 MoE backend" "$OUT/mtpab_${TAG}.log"; then echo "!! FlashInfer MoE backend (JIT): $TAG VOID"; fi
grep -h '"kind": "meta"\|"kind": "check"\|"kind": "cell"\|"kind": "skip"' "$OUT/mtpab_${TAG}.log" | cut -c1-1200
