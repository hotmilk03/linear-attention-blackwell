"""Rebuild the raw-CUDA cubins in kda_b200/cubin from kda_b200/csrc (the repo ships the cubins the scoreboard runs loaded).
  python tools/build_cubins.py [--arch sm_100a,sm_120a] [--check] [--only cpx_corr]   (--check: build into a temp dir and compare with
  the shipped ones; --only: cubin name prefixes)
nvcc: $CP_NVCC or /usr/local/cuda-13.0/bin/nvcc.  The two cp38 cubins (CP-H v0, an ablation-only world) were built with CUDA 12.8:
$CP_NVCC_12_8 or /usr/local/cuda-12.8/bin/nvcc reproduces them to the same SASS.  Without a 12.8 nvcc they are built with CUDA 13.0,
which differs only in integer / control instructions (address arithmetic, branch sync: 1-7 % fewer); the MMA, memory, conversion and
barrier instruction counts are the same.  --check then reports "integer/control-only SASS difference" for them.
Flags as the original builds.
nvcc runs in a fixed staging dir ($KDA_BUILD_DIR, default /tmp/kda_b200_build) on copies of the sources: -lineinfo embeds the build
directory, so the cubins carry that neutral path and the same bytes on every machine."""
import argparse
import shutil
import hashlib
import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1] / "kda_b200"
SRC, OUT = ROOT / "csrc", ROOT / "cubin"
NVCC = os.environ.get("CP_NVCC", "/usr/local/cuda-13.0/bin/nvcc")
NVCC128 = os.environ.get("CP_NVCC_12_8", "/usr/local/cuda-12.8/bin/nvcc")
STAGE = pathlib.Path(os.environ.get("KDA_BUILD_DIR", "/tmp/kda_b200_build"))
BASE = ["-cubin", "-O3", "-std=c++17"]
LINE = ["-lineinfo", "-Xptxas=-v"]
CPK = {"n2s1x0": dict(NST=2, SPLIT=1, XMODE=0, TMAP=1, CNST=4, XBUF=2), "n2s3x0": dict(NST=2, SPLIT=3, XMODE=0, TMAP=1, CNST=4, XBUF=2),
       "n1s1x0": dict(NST=1, SPLIT=1, XMODE=0, TMAP=1, CNST=1, XBUF=1)}
TAGS = {"sm_100a": ("n2s1x0", "n2s3x0"), "sm_120a": ("n1s1x0",)}


def jobs(arch):
    yield f"r5a_corr_{arch}.cubin", [SRC / "r5a_corr.cu"], LINE, []
    yield f"cp2_corr_{arch}.cubin", [SRC / "cp2_corr.cu"], LINE, []
    yield f"cpx_corr_{arch}.cubin", [SRC / "cpx_corr.cu"], LINE, []       # CORR_KERNEL.md (12-06): the TMA correction over a segment table
    # CORR_KERNEL.md section 6 (12-06): the full cp2x back end of the cp2SJ world, on cpx_corr.cu's helpers (its kernels left out)
    yield f"cp2x_corr_{arch}.cubin", [SRC / "cpx_corr.cu", SRC / "cp2x_corr.cu"], LINE, ["-DCPX_NO_KERNELS=1"]
    yield f"ph_prep_{arch}.cubin", [SRC / "ph_prep.cu"], [], []
    yield f"ph_prep_u_{arch}.cubin", [SRC / "ph_prep_u.cu"], [], []
    for t in TAGS[arch]:
        d = [f"-D{k}={v}" for k, v in CPK[t].items()]
        yield f"cp2_{t}_{arch}.cubin", [SRC / "cp_kernels2.cu"], LINE, d
        yield f"cp21_{t}_{arch}.cubin", [SRC / "cp_kernels2.cu", SRC / "cp21_new.cu"], LINE, d
        if t in ("n2s1x0", "n1s1x0"):
            yield f"cp38_{t}_{arch}.cubin", [SRC / "cp_kernels38.cu"], LINE, d     # CP-H v0 (world cph0): + cp_correct3f (CUDA 12.8)


def sass(path):
    cuobjdump = pathlib.Path(NVCC).parent / "cuobjdump"
    r = subprocess.run([str(cuobjdump), "-sass", str(path)], capture_output=True, text=True)
    return "\n".join(l for l in r.stdout.splitlines() if "code for" not in l and "Function :" not in l or "Function :" in l)


def nvcc_of(name):
    if name.startswith("cp38_"):
        return NVCC128 if pathlib.Path(NVCC128).exists() else NVCC
    return NVCC


# instructions that carry the arithmetic, memory traffic and synchronisation; everything else is integer / control
WORK_OPS = ("HMMA", "IMMA", "HGMMA", "UTCMMA", "FFMA", "FADD", "FMUL", "HFMA2", "HADD2", "HMUL2", "MUFU", "F2FP", "F2F", "I2F", "F2I",
            "LDG", "STG", "LDS", "STS", "LDSM", "STSM", "LDGSTS", "LDGDEPBAR", "DEPBAR", "UBLKCP", "UTMALDG", "UTMASTG", "ATOM", "ATOMS",
            "RED", "BAR", "MEMBAR", "SHFL", "SYNCS")


def work_counts(path):
    """per kernel: counts of the WORK_OPS opcodes in the SASS"""
    import collections
    import re
    cuobjdump = pathlib.Path(NVCC).parent / "cuobjdump"
    out, k = {}, None
    for l in subprocess.run([str(cuobjdump), "-sass", str(path)], capture_output=True, text=True).stdout.splitlines():
        if "Function :" in l:
            k = l.split("Function :")[1].strip()
            out[k] = collections.Counter()
            continue
        m = re.match(r"\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z0-9_]+)", l)
        if m and k is not None:
            op = m.group(1)
            if op in WORK_OPS:
                out[k][op] += 1
    return out


def build(arch, out, only=None):
    res = {}
    STAGE.mkdir(parents=True, exist_ok=True)
    for name, srcs, extra, defs in jobs(arch):
        if only and not any(name.startswith(o) for o in only):
            continue
        if not pathlib.Path(nvcc_of(name)).exists():
            res[name] = None
            continue
        src = srcs[0].name
        if len(srcs) > 1:                                  # cp21: cp_kernels2.cu + cp21_new.cu concatenated
            src = name.replace(".cubin", ".cu")
            (STAGE / src).write_text("".join(s.read_text() for s in srcs))
        else:
            shutil.copyfile(srcs[0], STAGE / src)
        cmd = [nvcc_of(name), *BASE[:1], f"-arch={arch}", *BASE[1:], *extra, *defs, "-o", str((out / name).resolve()), src]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=STAGE)
        if r.returncode:
            raise RuntimeError(f"{name}: {r.stderr[-2000:]}")
        res[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_100a,sm_120a")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", default="", help="comma list of cubin name prefixes (e.g. cpx_corr): build / check only those")
    a = ap.parse_args()
    only = [o for o in a.only.split(",") if o]
    for arch in a.arch.split(","):
        if a.check:
            with tempfile.TemporaryDirectory() as d:
                for name, sha in build(arch, pathlib.Path(d), only).items():
                    if sha is None:
                        print(f"{name}: SKIPPED (no {nvcc_of(name)})")
                        continue
                    old = hashlib.sha256((OUT / name).read_bytes()).hexdigest() if (OUT / name).exists() else None
                    if sha == old:
                        print(f"{name}: same bytes")
                        continue
                    sa, sb = sass(OUT / name), sass(pathlib.Path(d) / name)       # -lineinfo embeds the source path: compare SASS
                    if sa == sb and sa:
                        print(f"{name}: same SASS")
                    elif name.startswith("cp38_") and work_counts(OUT / name) == work_counts(pathlib.Path(d) / name):
                        print(f"{name}: integer/control-only SASS difference (built with {nvcc_of(name)}; "
                              "set CP_NVCC_12_8 to a CUDA 12.8 nvcc for the same SASS)")
                    else:
                        print(f"{name}: DIFFERENT SASS")
        else:
            for name, sha in build(arch, OUT, only).items():
                print(name, sha[:16] if sha else f"SKIPPED (no {nvcc_of(name)})")
