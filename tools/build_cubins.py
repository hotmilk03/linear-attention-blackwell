"""Rebuild the raw-CUDA cubins in kda_b200/cubin from kda_b200/csrc (the repo ships the cubins the scoreboard runs loaded).
  python tools/build_cubins.py [--arch sm_100a,sm_120a] [--check]     (--check: build into a temp dir and compare with the shipped ones)
nvcc: $CP_NVCC or /usr/local/cuda-13.0/bin/nvcc.  Flags as the original builds.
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
STAGE = pathlib.Path(os.environ.get("KDA_BUILD_DIR", "/tmp/kda_b200_build"))
BASE = ["-cubin", "-O3", "-std=c++17"]
LINE = ["-lineinfo", "-Xptxas=-v"]
CPK = {"n2s1x0": dict(NST=2, SPLIT=1, XMODE=0, TMAP=1, CNST=4, XBUF=2), "n2s3x0": dict(NST=2, SPLIT=3, XMODE=0, TMAP=1, CNST=4, XBUF=2),
       "n1s1x0": dict(NST=1, SPLIT=1, XMODE=0, TMAP=1, CNST=1, XBUF=1)}
TAGS = {"sm_100a": ("n2s1x0", "n2s3x0"), "sm_120a": ("n1s1x0",)}


def jobs(arch):
    yield f"r5a_corr_{arch}.cubin", [SRC / "r5a_corr.cu"], LINE, []
    yield f"cp2_corr_{arch}.cubin", [SRC / "cp2_corr.cu"], LINE, []
    yield f"ph_prep_{arch}.cubin", [SRC / "ph_prep.cu"], [], []
    yield f"ph_prep_u_{arch}.cubin", [SRC / "ph_prep_u.cu"], [], []
    for t in TAGS[arch]:
        d = [f"-D{k}={v}" for k, v in CPK[t].items()]
        yield f"cp2_{t}_{arch}.cubin", [SRC / "cp_kernels2.cu"], LINE, d
        yield f"cp21_{t}_{arch}.cubin", [SRC / "cp_kernels2.cu", SRC / "cp21_new.cu"], LINE, d


def sass(path):
    cuobjdump = pathlib.Path(NVCC).parent / "cuobjdump"
    r = subprocess.run([str(cuobjdump), "-sass", str(path)], capture_output=True, text=True)
    return "\n".join(l for l in r.stdout.splitlines() if "code for" not in l and "Function :" not in l or "Function :" in l)


def build(arch, out):
    res = {}
    STAGE.mkdir(parents=True, exist_ok=True)
    for name, srcs, extra, defs in jobs(arch):
        src = srcs[0].name
        if len(srcs) > 1:                                  # cp21: cp_kernels2.cu + cp21_new.cu concatenated
            src = name.replace(".cubin", ".cu")
            (STAGE / src).write_text("".join(s.read_text() for s in srcs))
        else:
            shutil.copyfile(srcs[0], STAGE / src)
        cmd = [NVCC, *BASE[:1], f"-arch={arch}", *BASE[1:], *extra, *defs, "-o", str((out / name).resolve()), src]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=STAGE)
        if r.returncode:
            raise RuntimeError(f"{name}: {r.stderr[-2000:]}")
        res[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_100a,sm_120a")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for arch in a.arch.split(","):
        if a.check:
            with tempfile.TemporaryDirectory() as d:
                for name, sha in build(arch, pathlib.Path(d)).items():
                    old = hashlib.sha256((OUT / name).read_bytes()).hexdigest() if (OUT / name).exists() else None
                    if sha == old:
                        print(f"{name}: same bytes")
                        continue
                    sa, sb = sass(OUT / name), sass(pathlib.Path(d) / name)       # -lineinfo embeds the source path: compare SASS
                    print(f"{name}: {'same SASS' if sa == sb and sa else 'DIFFERENT SASS'}")
        else:
            for name, sha in build(arch, OUT).items():
                print(name, sha[:16])
