"""FlashInfer backend="ptx" (NVlabs/kda "kda-for-kda" static PTX, FlashInfer 0.7.2.post1) made callable on a B200 (CC 10.0).

FlashInfer ships the backend for SM103a only: four retained `.version 9.2 / .target sm_103a` PTX programs (data/csrc/kda/ptx/*.ptx:
fixed_h64, fixed_h96, varlen_uniform_h64, varlen_mixed_h64), assembled on first use by ptxas >= 13.2, behind two CC (10, 3) guards
(kda_prefill_ptx._run_ptx_kda and static_runtime._cubin).  install() patches this process only (nothing installed is edited on disk):

  kda_prefill_ptx.get_compute_capability   the module-local name: a CC 10.0 device reports (10, 3) to the ptx entry's guard only
  static_runtime._cubin                    each retained PTX (sha256 checked against the shipped manifest.json) is copied with its one
                                           `.target sm_103a` line rewritten to ARCH (sm_100a) and assembled by the same ptxas lookup
                                           (FLASHINFER_KDA_PTXAS, then nvidia/cu13/bin/ptxas on sys.path, CUDA_HOME, PATH; >= 13.2) with
                                           -arch=ARCH; cached as <name>-<sha16(PTX copy + ptxas binary)>-ptxas<ver>.<ARCH>.cubin under
                                           FLASHINFER_KDA_PTX_CACHE_DIR (default <FlashInfer JIT dir>/kda_ptx), so a sm_103a cubin is never
                                           picked up.  tvm-ffi keys the host-shim build dir by the source + embedded cubin bytes, so the
                                           shim builds anew for the sm_100a cubin (needs `c++`, `ninja` on PATH and a linkable libcuda).
  static_runtime.PTX_ARCH                  ARCH (names / messages)
  kda_fwd_fused.prepare_kda_forward        wrapped: every plan's schedule string, bound programs and grid are appended to PLANS

The scheduler's tuned paths test num_sms == 148 (canonical INT21 packings, split-major fixed_h64): B200 and HGX B300 (SXM6 AC) both have
148 SMs, so they apply unchanged.  dry=True (any GPU, with kda_b200.jit.spoof_b200() already on): also skip the real-CC check, so the
flow runs to the first launch, where an sm_100a cubin cannot load on a non-CC-10.0 GPU.

Offline gate (12-05, ptxas 13.5.37 from the nvidia-cuda-nvcc wheel, `python sota/ptx_b200.py --gate`): all four programs assemble for
sm_100a; registers 64 (1024-thread CTAs), spill / stack identical to sm_103a; SASS opcode histograms identical except varlen_mixed_h64
(+3 IMAD.U32, +5 NOP of 5168); differences are instruction order and register names.

Call contract (FlashInfer's; sota.Arm passes it): B = 1 packed [1, T, H, 128] bf16 q / k / v / g, beta [1, T, H] bf16 logits, A_log [H]
and dt_bias [H*128] fp32, raw gate (use_gate_in_kernel, lower_bound = -5), q / k l2-normalised in kernel, beta_is_logit, FP32 state
[N, H, 128(v), 128(k)] read and written in place, H in {64, 96}, T >= 32, every sequence <= 16384 tokens, |h0| <= 4096, CUDA-graph
capture with a caller workspace + output warmed on the exact tensors."""
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

ARCH = os.environ.get("KDA_PTX_ARCH", "sm_100a")
SRC_ARCH = "sm_103a"
PROGRAMS = ("fixed_h64", "fixed_h96", "varlen_uniform_h64", "varlen_mixed_h64")
PLANS = []
INFO = {}
_STATE = {"installed": False, "dry": False}
_TARGET = re.compile(r"^\.target " + SRC_ARCH + r"[ \t]*$", re.M)


def _modules():
    import flashinfer.kda_kernels.ptx.kda_fwd_fused as FF
    import flashinfer.kda_kernels.ptx.static_runtime as SR
    import flashinfer.kda_prefill_ptx as KP
    return KP, SR, FF


def retarget(text, arch=ARCH):
    """the retained PTX text with its one `.target sm_103a` line set to arch"""
    new, n = _TARGET.subn(f".target {arch}", text)
    if n != 1:
        raise RuntimeError(f"expected one '.target {SRC_ARCH}' line, found {n}")
    return new


def manifest():
    _, SR, _ = _modules()
    return json.loads((SR.SHIMS / "manifest.json").read_text())


def ptx_text(name):
    """a retained PTX program's text, checked against the shipped manifest's sha256"""
    _, SR, _ = _modules()
    raw = (SR.SHIMS / f"{name}.ptx").read_bytes()
    want = manifest()["sha256"].get(f"{name}.ptx")
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise RuntimeError(f"{name}.ptx sha256 {got[:16]} != manifest {str(want)[:16]}")
    return raw.decode()


def resources(log):
    """ptxas -v text -> {regs, spill_st, spill_ld, stack}"""
    m = {k: re.search(p, log) for k, p in (("regs", r"Used (\d+) registers"), ("spill_st", r"(\d+) bytes spill stores"),
                                            ("spill_ld", r"(\d+) bytes spill loads"), ("stack", r"(\d+) bytes stack frame"))}
    return {k: int(v.group(1)) if v else None for k, v in m.items()}


def assemble(name, arch=ARCH, out_dir=None):
    """ptxas -v -arch=arch on the retargeted copy of program `name` -> (cubin path, ptxas -v text); out_dir None = a temp dir"""
    _, SR, _ = _modules()
    ptxas, _ = SR._ptxas()
    d = pathlib.Path(out_dir or tempfile.mkdtemp(prefix="kda_ptx_"))
    d.mkdir(parents=True, exist_ok=True)
    src = d / f"{name}_{arch}.ptx"
    src.write_text(retarget(ptx_text(name), arch) if arch != SRC_ARCH else ptx_text(name))
    cub = d / f"{name}_{arch}.cubin"
    r = subprocess.run([ptxas, "-v", f"-arch={arch}", "-o", str(cub), str(src)], capture_output=True, text=True, check=True)
    return cub, r.stdout + r.stderr


def _cubin(name):
    """static_runtime._cubin for ARCH: assemble the retargeted copy of a retained program, cached by content"""
    import torch
    _, SR, _ = _modules()
    from flashinfer.jit import env as jit_env
    cc = torch.cuda.get_device_capability()
    if not _STATE["dry"] and cc != (10, 0):
        raise RuntimeError(f"sota.ptx_b200 assembles the retained PTX for {ARCH} (B200); this GPU is sm_{cc[0]}{cc[1]}")
    text = retarget(ptx_text(name))
    ptxas, version = SR._ptxas()
    digest = hashlib.sha256(text.encode() + pathlib.Path(ptxas).read_bytes()).hexdigest()[:16]
    cache_dir = pathlib.Path(os.environ.get("FLASHINFER_KDA_PTX_CACHE_DIR", jit_env.FLASHINFER_JIT_DIR / "kda_ptx"))
    cubin = cache_dir / f"{name}-{digest}-ptxas{version[0]}.{version[1]}.{ARCH}.cubin"
    rec = dict(program=name, arch=ARCH, ptxas=ptxas, ptxas_version=f"{version[0]}.{version[1]}", cubin=str(cubin), cached=cubin.exists())
    if not cubin.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            src, part = pathlib.Path(tmp) / "kernel.ptx", pathlib.Path(tmp) / "kernel.cubin"
            src.write_text(text)
            r = subprocess.run([ptxas, "-v", f"-arch={ARCH}", "-o", str(part), str(src)], capture_output=True, text=True, check=True)
            part.replace(cubin)
        rec.update(resources(r.stdout + r.stderr), ptxas_s=round(time.time() - t0, 2))
    data = cubin.read_bytes()
    rec["cubin_sha16"] = hashlib.sha256(data).hexdigest()[:16]
    INFO[name] = rec
    return data


def _plan_record(plan, t0, a, kw):
    f = plan._fused
    mods = [m for m in (getattr(f, "_module", None), getattr(f, "_tail_module", None)) if m is not None]
    offs = kw.get("offsets")
    return dict(schedule=getattr(f, "schedule", None), state_input_mode=getattr(f, "state_input_mode", None),
                normalization_mode=getattr(f, "normalization_mode", None), programs=[m.name for m in mods],
                grid=getattr(f, "_grid", None) if mods else None, tail_grid=getattr(f, "_tail_grid", None),
                fallback=not mods, H=int(a[0].shape[2]) if a else None, n_seq=len(offs) - 1 if offs else None,
                plan_s=round(time.time() - t0, 2))


def install(dry=False):
    """patch the ptx backend for CC 10.0 in this process (idempotent); returns a dict describing the patch"""
    import torch
    KP, SR, FF = _modules()
    _STATE["dry"] = _STATE["dry"] or bool(dry)
    if not _STATE["dry"] and torch.cuda.get_device_capability() == (10, 3):
        return dict(arch=SRC_ARCH, stock=True)          # a B300: FlashInfer's own path
    if not _STATE["installed"]:
        cc0 = KP.get_compute_capability

        def get_cc(device):
            cc = cc0(device)
            return (10, 3) if cc == (10, 0) or _STATE["dry"] else cc
        KP.get_compute_capability = get_cc
        SR._cubin = _cubin
        SR.PTX_ARCH = ARCH
        prep0 = FF.prepare_kda_forward

        def prepare(*a, **kw):
            t0 = time.time()
            plan = prep0(*a, **kw)
            PLANS.append(_plan_record(plan, t0, a, kw))
            return plan
        FF.prepare_kda_forward = prepare
        _STATE["installed"] = True
    try:
        ptxas, v = SR._ptxas()
        px = dict(ptxas=ptxas, ptxas_version=f"{v[0]}.{v[1]}")
    except RuntimeError as ex:
        px = dict(ptxas=None, ptxas_error=str(ex))
    return dict(arch=ARCH, dry=_STATE["dry"], **px)


def _cuobjdump():
    import shutil
    for c in (shutil.which("cuobjdump"), os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump"),
              "/usr/local/cuda/bin/cuobjdump"):
        if c and os.access(c, os.X_OK):
            return c
    return None


def _opcodes(sass):
    import collections
    ins = re.findall(r"^\s+/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;", sass, re.M)
    return collections.Counter(re.sub(r"^@!?U?P[T0-9]+ ", "", s.strip()).split(" ")[0] for s in ins)


def gate(out_dir=None, arches=(ARCH, SRC_ARCH)):
    """offline gate (no GPU): assemble every program for each arch, ptxas -v resources, SASS opcode histograms vs SRC_ARCH"""
    cuo = _cuobjdump()
    d = pathlib.Path(out_dir or tempfile.mkdtemp(prefix="kda_ptx_gate_"))
    res = []
    for name in PROGRAMS:
        rec = dict(program=name, ptx_sha16=hashlib.sha256(ptx_text(name).encode()).hexdigest()[:16])
        hist = {}
        for arch in arches:
            cub, log = assemble(name, arch, d)
            rec[arch] = dict(resources(log), cubin_bytes=cub.stat().st_size)
            if cuo:
                sass = subprocess.run([cuo, "-sass", str(cub)], capture_output=True, text=True).stdout
                hist[arch] = _opcodes(sass)
                rec[arch]["sass_instructions"] = sum(hist[arch].values())
        if len(hist) == 2:
            a, b = (hist[x] for x in arches)
            rec["opcode_diff"] = {k: (a[k], b[k]) for k in sorted(set(a) | set(b)) if a[k] != b[k]}
        res.append(rec)
    return dict(dir=str(d), cuobjdump=cuo, programs=res)


if __name__ == "__main__":
    if "--gate" in sys.argv:
        _, SR, _ = _modules()
        print(json.dumps(dict(ptxas=SR._ptxas()), default=str))
        for r in gate()["programs"]:
            print(json.dumps(r, default=str))
    else:
        print(__doc__)
