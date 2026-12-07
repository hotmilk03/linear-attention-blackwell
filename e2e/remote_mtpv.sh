#!/bin/bash
# mtpv (12-05): lever (c) "MTP / speculative verify" on a B200 -- PREPARED, NOT RUN.  Design + cost model
#   ksc/plan/e2e_share/MTP_VERIFY.md; PREREG results/mtpv/PREREG_MTPV.md.
#   K  vLLM 0.33's GDN verify-path kernels (fused CUDA MTP op, Triton fallback, conv update, non-spec decode) at the Qwen3.5-27B /
#      35B-A3B / Qwen3-Next-80B / 397B per-GPU shapes, B 16..256, k 1..8: achieved bandwidth vs the state-traffic roofline; FlashInfer
#      0.7.2.post1's per-position / frozen / ReplaySSM verify + commit on the 35B-A3B and 27B rows; a small cross-check per row.
#   S  (if >= MV_STEP_S seconds are left) a whole MTP decode step of Qwen3.5-4B (dummy weights, eager): kernel-time share per category.
#   Budget: <= 6 min of box time after the env exists (DEADLINE_EPOCH; default now + 360 s; an install of /root/vl, if needed, is
#   not counted: END moves by the install time unless MV_STRICT=1).  Outputs /root/fq/out/mtpv_* (+ mtpv_out.tgz).
#   Runs e2e/mtp_verify_bench.py from MV_REPO (default /root/fq/kda-b200, e2e-kda sources); needs only torch / vllm / flashinfer.
set -u
K=${MV_REPO:-/root/fq/kda-b200}
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 360 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] mtpv: $* #####"; }
trap 'cd "$OUT" && tar czf mtpv_out.tgz mtpv_* 2>/dev/null; ls -la "$OUT" | grep mtpv | tail -12; echo "MTPV DONE"' EXIT
left() { echo $(( END - $(date +%s) )); }
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,power.limit,memory.total --format=csv | tee "$OUT/mtpv_smi.txt"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH     # NOT the venv bin before LLM(): e2e17 (MoE backend)
PYV=/root/vl/bin/python
if ! $PYV -c "import torch, flashinfer, cutlass, vllm" >/dev/null 2>&1; then
    phase "0 env /root/vl (as e2e20 / e2e21 / axes1: vllm 0.33.0 + flashinfer-python 0.7.2.post1 + cutlass-dsl 4.8.1)"
    T0=$(date +%s)
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    timeout 300 uv venv /root/vl --python 3.11 --python-preference only-managed >/dev/null 2>&1 || timeout 300 uv venv /root/vl --python 3.11 >/dev/null 2>&1
    timeout 600 uv pip install --python $PYV -q vllm==0.33.0 > "$OUT/mtpv_pip.log" 2>&1
    timeout 400 uv pip install --python $PYV -q "nvidia-cutlass-dsl[cu13]==4.8.1" "nvidia-cutlass-dsl-libs-base==4.8.1" \
        "nvidia-cutlass-dsl-libs-core==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" "apache-tvm-ffi==0.1.15.post1" "flashinfer-python==0.7.2.post1" \
        einops ninja "nvidia-cudnn-frontend==1.32.0" >> "$OUT/mtpv_pip.log" 2>&1
    [ "${MV_STRICT:-0}" = 1 ] || END=$(( END + $(date +%s) - T0 ))
fi
$PYV -c "import torch, flashinfer, vllm, importlib.metadata as m; print('torch', torch.__version__, 'vllm', vllm.__version__, 'flashinfer', flashinfer.__version__, 'cutlass-dsl', m.version('nvidia-cutlass-dsl'))" 2>&1 | tail -1 | tee "$OUT/mtpv_env.txt"
# own FlashInfer / CuTe-DSL cache dirs (another phase's module dirs would force rebuilds, axes1's note); HF offline (dummy weights,
# the step's config.json is written by the script)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLASHINFER_WORKSPACE_BASE=/root/fiws_mtpv CUTE_DSL_CACHE_DIR=/root/dsl_cache_mtpv
mkdir -p /root/fiws_mtpv
cd "$K" || exit 1
$PYV e2e/mtp_verify_bench.py --model --out "$OUT/mtpv" > "$OUT/mtpv_model.md" 2>&1
STEP_S=${MV_STEP_S:-150}
KEND=$(( END - STEP_S ))
KT=$(( KEND - $(date +%s) + 30 )); [ "$KT" -lt 60 ] && KT=60
phase "K verify kernels (until $(( KEND - $(date +%s) ))s from now)"
timeout $KT $PYV -u e2e/mtp_verify_bench.py --kernels --out "$OUT/mtpv" --deadline $KEND \
    ${MV_KARGS:-} > "$OUT/mtpv_kernels.log" 2>&1
echo "kernels rc $?"
$PYV - "$OUT/mtpv_kernels.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
for r in rows:
    if r["kind"] == "device":
        print(f"device {r['name']} sms {r['sms']} copy {r['bw_copy'] / 1e12:.2f} TB/s read {r['bw_read'] / 1e12:.2f} TB/s notes {r['notes']}")
    elif r["kind"] == "check":
        print("check", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k not in ("kind", "t")})
print("| arm | model | TP | B | T | us | GB/s | frac copy | roof us | mode |")
for r in rows:
    if r["kind"] == "arm":
        if r.get("status") == "ok":
            print(f"| {r['arm']} | {r['model']} | {r['tp']} | {r['B']} | {r['T']} | {r['us']} | {r['gbps']} | {r['frac_copy']} | {r['roof_us']} | {r['mode']} |")
        else:
            print(f"| {r['arm']} | {r['model']} | {r['tp']} | {r['B']} | {r['T']} | {r['status']}: {r.get('why', '')[:80]} |")
print("skipped:", sum(r["kind"] == "skip" for r in rows))
EOF
if [ "$(left)" -ge "${MV_STEP_NEED:-120}" ]; then
    phase "S whole MTP decode step (${MV_STEP_MODEL:-q35_4b}, B ${MV_STEP_B:-64}, k ${MV_STEP_K:-3,0})"
    timeout $(( $(left) + 10 )) $PYV -u e2e/mtp_verify_bench.py --step --step-model ${MV_STEP_MODEL:-q35_4b} --step-B ${MV_STEP_B:-64} \
        --step-k ${MV_STEP_K:-3,0} --step-need 75 --gpu-mem 0.6 --out "$OUT/mtpv" --deadline $(( END - 5 )) > "$OUT/mtpv_step.log" 2>&1
    echo "step rc $?"
    grep '"kind": "step"' "$OUT/mtpv_step.log" | cut -c1-600
else
    echo "deadline: skip the whole-step section ($(left)s left)"
fi
