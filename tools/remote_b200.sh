#!/bin/bash
# End-to-end check on a rented B200 (rentq / Verda session.sh or vast compat). Layout on the box: /root/fq/kda-b200, outputs in /root/fq/out.
#   A: time + output digest of all routed cells (bench/run.py --no-prec), smallest first;
#   B: the same with FP64 precision and prec_match against the scoreboard runs (bench/reference_prec.json), until the deadline.
# Precompiled CuTe cache expected at kda-b200/stage/kda_b200_cache.tgz (tools/precompile.py on any GPU with CUTE_DSL_ARCH=sm_100a).
set -u
cd /root/fq
OUT=/root/fq/out; mkdir -p "$OUT"
END=${DEADLINE_EPOCH:-$(( $(date +%s) + 1500 ))}
phase() { echo; echo "##### $(date -u +%H:%M:%S) [${SECONDS}s, $(( END - $(date +%s) ))s left] e2e: $* #####"; }
left() { echo $(( END - $(date +%s) )); }
grp_timeout() {   # grp_timeout <sec> <logfile> cmd...: own process group, kill -9 of the group on expiry
    local t=$1 log=$2; shift 2
    setsid "$@" > "$log" 2>&1 &
    local p=$! i=0
    while kill -0 $p 2>/dev/null; do
        sleep 1; i=$(( i + 1 ))
        if [ $i -ge $t ]; then echo "   !! watchdog ${t}s: kill -9 group $p ($(basename "$log"))"; kill -9 -- -$p 2>/dev/null; break; fi
    done
    wait $p; return $?
}
pack() { cd "$OUT" && tar czf e2e_out.tgz $(ls e2e_* sv_* 2>/dev/null | grep -v e2e_out.tgz) 2>/dev/null; ls -la "$OUT" | tail -8; }
trap 'pack; echo "REMOTE DONE"' EXIT
phase "device"
nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm,clocks.sm,power.limit,memory.total --format=csv | tee "$OUT/e2e_smi.txt" || exit 1
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH

phase "0 env /root/fib"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
PYF=/root/fib/bin/python
envok() {
    [ -x $PYF ] && $PYF - <<'PYEOF' 2>/dev/null
import sys, importlib.metadata as m
import torch
want = {"flashinfer-python": "0.7.2.post1", "nvidia-cudnn-frontend": "1.32.0", "nvidia-cutlass-dsl": "4.8.1", "apache-tvm-ffi": "0.1.15.post1"}
ok = torch.__version__.startswith("2.9.1") and "cu130" in torch.__version__ and all(m.version(k) == v for k, v in want.items())
sys.exit(0 if ok else 1)
PYEOF
}
if envok; then
    echo "   /root/fib has the pins"
else
    [ -x $PYF ] || timeout 300 uv venv /root/fib --python 3.11 --python-preference only-managed >/dev/null 2>&1 \
        || timeout 300 uv venv /root/fib --python 3.11 >/dev/null 2>&1
    timeout 900 uv pip install --python $PYF -q "torch==2.9.1+cu130" numpy --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match > "$OUT/sv_pip.log" 2>&1
    timeout 900 uv pip install --python $PYF -q flashinfer-python==0.7.2.post1 nvidia-cudnn-frontend==1.32.0 "nvidia-cutlass-dsl[cu13]==4.8.1" \
        "cuda-python>=13,<14" "apache-tvm-ffi==0.1.15.post1" ninja einops setuptools wheel filelock >> "$OUT/sv_pip.log" 2>&1
    envok || { echo "FATAL: env check after install"; tail -5 "$OUT/sv_pip.log"; exit 1; }
fi
CU13LIB=$($PYF -c "import site,glob; print(':'.join(glob.glob(site.getsitepackages()[0]+'/nvidia/cu13/lib')))")
export FI_NVRTC13=1 LD_LIBRARY_PATH=$CU13LIB:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_CACHE_DIR=/root/dsl_cache
K=/root/fq/kda-b200; C=$K/stage/kda_b200_cache.tgz
cd $K
phase "A time + digest, all cells (no precision)"
grp_timeout $(( $(left) > 500 ? 420 : $(left) / 2 )) "$OUT/e2e_time.log" $PYF -u bench/run.py --cache $C --order cost --no-prec --out "$OUT/e2e_time.jsonl" --deadline $(( END - 300 ))
tail -3 "$OUT/e2e_time.log"
phase "B FP64 precision + prec_match, smallest first, until the deadline"
grp_timeout $(( $(left) - 40 )) "$OUT/e2e_prec.log" $PYF -u bench/run.py --cache $C --order cost --out "$OUT/e2e_prec.jsonl" --deadline $(( END - 120 ))
phase "C summary"
$PYF - "$OUT/e2e_time.jsonl" "$OUT/e2e_prec.jsonl" > "$OUT/e2e_summary.txt" 2>&1 <<'PYEOF'
import json, sys
def rows(p):
    try: return [json.loads(l) for l in open(p) if l.startswith("{") and '"H"' in l]
    except FileNotFoundError: return []
A, B = rows(sys.argv[1]), rows(sys.argv[2])
for lab, R in (("A", A), ("B", B)):
    done = [r for r in R if "us" in r]; err = [r for r in R if "error" in r]
    ve = sorted(r["vs_expected"] for r in done if r.get("vs_expected"))
    print(f"{lab}: {len(done)} timed, {len(err)} errors, {sum('skipped' in r for r in R)} skipped; vs_expected min/med/max",
          (ve[0], ve[len(ve) // 2], ve[-1]) if ve else None, "; compiled", sum(r.get("compiled", 0) for r in R))
    for r in err: print("  ERR", r["H"], r["T"], r["error"][:200])
pm = [r for r in B if "prec_match" in r]
print(f"prec_match: {sum(r['prec_match'] for r in pm)}/{len(pm)}; finite all:", all(r["prec"]["finite"] for r in B if "prec" in r))
for r in pm:
    if not r["prec_match"]: print("  MISMATCH", r["H"], r["T"], r["spec"], r["prec"])
dA = {(r["H"], r["T"]): r.get("digest") for r in A}
print("digest A==B:", sum(dA.get((r["H"], r["T"])) == r.get("digest") for r in B if "digest" in r), "/", sum("digest" in r for r in B),
      "; digest stable over replays:", sum(r.get("digest") == r.get("digest_after") for r in A + B if "digest_after" in r), "/", sum("digest_after" in r for r in A + B))
PYEOF
cat "$OUT/e2e_summary.txt"
