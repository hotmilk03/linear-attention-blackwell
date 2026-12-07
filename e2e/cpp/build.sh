#!/bin/bash
# Build e2e/cpp/kda_cpp.so (the KDA plugin's C++ dispatch op, KDA_PLUGIN_CPP; results/cpp/CPP.md) against a Python's torch.
#   PY=<python with torch> [CXX=g++] [OUT=<so>] e2e/cpp/build.sh        (default PY: the repo's ext/vl033venv; OUT: e2e/cpp/kda_cpp.so)
# Plain C++ (no device code): torch / c10 / c10_cuda headers + CUDA driver / runtime headers for types only (torch's pip CUDA headers,
# nvidia/cu1x/include, else CUDA_HOME/include).  The driver API is resolved at run time (dlopen libcuda.so.1), so DT_NEEDED holds only
# torch's libs, libstdc++, libgcc_s, libc.  The box (Ubuntu 22.04: glibc 2.35, GLIBCXX 3.4.30) loads what this prints as
# "max GLIBC / GLIBCXX" when both are <= those (checked below: CHECK_MAX=0 skips).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=${PY:-}
if [ -z "$PY" ]; then
  for c in "$ROOT/ext/vl033venv/bin/python" "$ROOT/../../ext/vl033venv/bin/python" python3; do
    if [ -x "$c" ] || command -v "$c" > /dev/null 2>&1; then PY=$c; break; fi
  done
fi
CXX=${CXX:-g++}
OUT=${OUT:-$HERE/kda_cpp.so}
eval "$("$PY" - <<'PYEOF'
import os, torch
t = os.path.dirname(torch.__file__)
inc = ""
for c in ("cu13", "cu12", "cuda_runtime"):
    p = os.path.join(os.path.dirname(t), "nvidia", c, "include")
    if os.path.exists(os.path.join(p, "cuda.h")):
        inc = p
        break
if not inc:
    h = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    inc = os.path.join(h, "include")
print(f"TORCH_DIR={t}")
print(f"CUDA_INC={inc}")
print(f"ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}")
print(f"TV={torch.__version__}")
PYEOF
)"
echo "kda_cpp build: torch $TV ($TORCH_DIR) cxx11abi $ABI cuda headers $CUDA_INC cxx $($CXX --version | head -1)"
SRC=$HERE/kda_cpp.cpp
TMP=$OUT.tmp.$$
$CXX -O2 -std=c++20 -fPIC -shared -fvisibility=hidden -D_GLIBCXX_USE_CXX11_ABI=$ABI \
  -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" -I"$CUDA_INC" \
  "$SRC" -o "$TMP" -L"$TORCH_DIR/lib" -lc10 -lc10_cuda -ltorch_cpu -ldl -Wl,--no-undefined -Wl,--as-needed
mv -f "$TMP" "$OUT"
echo "built $OUT ($(stat -c %s "$OUT") bytes, sha256 $(sha256sum "$OUT" | cut -c1-16))"
echo "DT_NEEDED: $(readelf -d "$OUT" | grep NEEDED | sed 's/.*\[\(.*\)\]/\1/' | tr '\n' ' ')"
MG=$(objdump -T "$OUT" | grep -oE 'GLIBC_[0-9.]+' | sort -uV | tail -1)
MX=$(objdump -T "$OUT" | grep -oE 'GLIBCXX_[0-9.]+' | sort -uV | tail -1)
echo "max $MG $MX"
if [ "${CHECK_MAX:-1}" = 1 ]; then
  ok=1
  [ "$(printf '%s\n%s\n' "${MG#GLIBC_}" 2.35 | sort -V | tail -1)" = 2.35 ] || ok=0
  [ -z "$MX" ] || [ "$(printf '%s\n%s\n' "${MX#GLIBCXX_}" 3.4.30 | sort -V | tail -1)" = 3.4.30 ] || ok=0
  if [ $ok != 1 ]; then echo "ABI CHECK FAIL: $MG / $MX above the box's GLIBC_2.35 / GLIBCXX_3.4.30"; exit 2; fi
  echo "ABI CHECK OK (<= GLIBC_2.35 / GLIBCXX_3.4.30)"
fi
