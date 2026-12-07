"""CuTe-DSL build plumbing for the persistent generators.

  install()            a DAG-aware ast.fix_missing_locations (first compiles of the generator take hours without it; output identical)
  install_hook(mode)   route build_and_load_cute_dsl_kernel through an inspectable spec:
                         run         log hit / miss + seconds, compile on a miss (default)
                         precompile  compile + export, no load; the kernel becomes a no-op   (GPU node with a spoofed B200)
                         check       hit / miss only; the kernel becomes a no-op             (dry runs: host path + raw-CUDA back ends)
  spoof_b200()         make torch report a 148-SM sm_100 device (precompile / dry runs on another GPU; CUTE_DSL_ARCH=sm_100a)
  cache_pack / cache_install   a precompiled-object tarball with a manifest (sources, codegen stack, arch), installed on the B200 box
"""
import ast
import hashlib
import io
import json
import os
import pathlib
import re
import tarfile
import time

B200_SMS = 148
CUR = {"arm": None, "wd": None}
CACHE_EV = []
MODULES = (("kda_b200_persistent", "kda_b200.persistent.forward"), ("kda_b200_persistent_cph", "kda_b200.persistent_cph.forward"))
GENERATORS = {"persistent": "kda_b200.persistent.forward", "persistent_cph": "kda_b200.persistent_cph.forward"}   # arms.json "module" -> forward module
_HOOK = {"args": None}
BOX_PINS = {"flashinfer-python": "0.7.2.post1", "nvidia-cutlass-dsl": "4.8.1", "nvidia-cutlass-dsl-libs-base": "4.8.1",
            "nvidia-cutlass-dsl-libs-core": "4.8.1", "nvidia-cutlass-dsl-libs-cu13": "4.8.1", "apache-tvm-ffi": "0.1.15.post1"}


_STOCK = ast.fix_missing_locations
_INSTALLED = {"v": False}


def fix_missing_locations(node):
    seen = set()
    stack = [(node, 1, 0, 1, 0)]
    while stack:
        n, lineno, col_offset, end_lineno, end_col_offset = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        attrs = n._attributes
        if "lineno" in attrs:
            if not hasattr(n, "lineno"):
                n.lineno = lineno
            else:
                lineno = n.lineno
        if "end_lineno" in attrs:
            if getattr(n, "end_lineno", None) is None:
                n.end_lineno = end_lineno
            else:
                end_lineno = n.end_lineno
        if "col_offset" in attrs:
            if not hasattr(n, "col_offset"):
                n.col_offset = col_offset
            else:
                col_offset = n.col_offset
        if "end_col_offset" in attrs:
            if getattr(n, "end_col_offset", None) is None:
                n.end_col_offset = end_col_offset
            else:
                end_col_offset = n.end_col_offset
        kids = list(ast.iter_child_nodes(n))
        for c in reversed(kids):
            stack.append((c, lineno, col_offset, end_lineno, end_col_offset))
    return node


def install():
    """the DAG-aware fix_missing_locations (idempotent)"""
    if not _INSTALLED["v"]:
        ast.fix_missing_locations = fix_missing_locations
        _INSTALLED["v"] = True
    return True


def forks():
    """the two main generator forward modules (imported lazily: they import torch / cutlass).  Tools / tests that work on both
    generators call it; the package's own paths do not (persistent_cph is imported only when an arm of it is requested: generator())"""
    from .persistent import forward as F
    from .persistent_cph import forward as FC
    from . import hylife
    hylife.install(F), hylife.install(FC)       # HY lifetime: ownership / release / KDA_HY_CACHE cap of the hybrid workspaces
    return F, FC


def generator(name):
    """the forward module of generator `name` (arms.json "module"); a module imported on first use gets the build hook
    install_hook set up (same mode)"""
    import importlib
    m = importlib.import_module(GENERATORS[name])
    from . import hylife
    hylife.install(m)                            # HY lifetime (kda_b200/hylife.py)
    if _HOOK["args"] is not None and not getattr(m, "_kda_hooked", False):
        install_hook(_HOOK["args"][0], [m], _HOOK["args"][1])
    return m


def _default_mods():
    """install_hook's default module set: the persistent generator + every other generator module already imported.  persistent_cph
    (frozen, never routed: the CP-H worlds cph / cph0 and the '@cph' aliases) is NOT imported here -- generator('persistent_cph') imports
    it when such an arm is requested and gives it the same hook (tests/test_no_cph_import.py)"""
    import importlib
    import sys
    from . import hylife
    F = importlib.import_module(GENERATORS["persistent"])
    hylife.install(F)                            # HY lifetime (kda_b200/hylife.py), as generator() / forks() do
    return [F] + [sys.modules[m] for k, m in GENERATORS.items() if k != "persistent" and m in sys.modules]


def loaded_forks():
    """every generator forward module imported so far (for per-row workspace resets)"""
    import sys
    return [sys.modules[m] for m in GENERATORS.values() if m in sys.modules]


def dsl_flavor():
    try:
        import cutlass._mlir._mlir_libs as L
        f = getattr(getattr(L, "_cutlass_ir", None), "__file__", "") or ""
        m = re.search(r"\.cu(\d+)\.", os.path.basename(f))
        return f"cu{m.group(1)}" if m else None
    except Exception:  # noqa: BLE001
        return None




def dist_versions():
    import importlib.metadata as md
    out = {}
    for n in BOX_PINS:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    try:
        import tvm_ffi
        out["tvm_ffi.__version__"] = getattr(tvm_ffi, "__version__", None)
    except Exception:  # noqa: BLE001
        out["tvm_ffi.__version__"] = None
    try:
        import flashinfer
        out["flashinfer.__version__"] = flashinfer.__version__
    except Exception:  # noqa: BLE001
        pass
    return out


def pins_ok(dv):
    bad = [f"{n} {dv.get(n)} != {v}" for n, v in BOX_PINS.items() if dv.get(n) != v]
    if dv.get("tvm_ffi.__version__") not in (None, BOX_PINS["apache-tvm-ffi"]):
        bad.append(f"imported tvm_ffi {dv.get('tvm_ffi.__version__')} != {BOX_PINS['apache-tvm-ffi']}")
    return bad


def install_hook(mode="run", mods=None, compile_budget=120):
    """route flashinfer's CuTe-DSL build_and_load through a spec we can inspect: precompile (compile + export, no load, a no-op kernel),
    check (hit or miss only, a no-op kernel), run (log hit / miss + seconds; a miss extends the watchdog and compiles).  mods None: the
    persistent generator + generators already imported; a generator imported later (generator(): persistent_cph on a cph / cph0 / '@cph'
    arm) gets the same hook then"""
    import flashinfer.jit.cute_dsl_core as CDC
    orig = CDC.build_and_load_cute_dsl_kernel

    def hook(module_name, kernel_name, compile_fn, extra_key_files=()):
        t0 = time.time()
        try:
            src = CDC._hash_source_files(tuple(extra_key_files))
        except (OSError, TypeError):
            return orig(module_name, kernel_name, compile_fn, extra_key_files)
        spec = CDC.JitSpecCuteDsl(module_name, kernel_name, compile_fn, src)
        hit = bool(spec.is_compiled)
        ev = dict(module=module_name, kernel=spec.kernel_name, hit=hit, arm=CUR["arm"])
        if mode == "precompile":
            if not hit:
                spec.compile_and_persist()
            ev.update(s=round(time.time() - t0, 2), exported=spec.object_path.exists(),
                      size=spec.object_path.stat().st_size if spec.object_path.exists() else 0)
            CACHE_EV.append(ev)
            return lambda *a, **k: None
        if mode == "check":
            ev.update(s=0.0)
            CACHE_EV.append(ev)
            return lambda *a, **k: None
        if not hit and CUR["wd"] is not None:
            CUR["wd"](compile_budget)
        fn = orig(module_name, kernel_name, compile_fn, extra_key_files)
        ev.update(s=round(time.time() - t0, 2))
        CACHE_EV.append(ev)
        return fn
    _HOOK["args"] = (mode, compile_budget)
    for m in (mods if mods is not None else _default_mods()):    # persistent_cph: hooked by generator() on first use
        m.build_and_load_cute_dsl_kernel = hook
        m._kda_hooked = True


def spoof_b200():
    import torch
    real = torch.cuda.get_device_properties

    class P:
        def __init__(self, p):
            self._p = p

        def __getattr__(self, k):
            return {"major": 10, "minor": 0, "multi_processor_count": B200_SMS}.get(k, getattr(self._p, k))
    torch.cuda.get_device_properties = lambda d=None: P(real(d if d is not None else torch.cuda.current_device()))
    torch.cuda.get_device_capability = lambda d=None: (10, 0)
    assert os.environ.get("CUTE_DSL_ARCH") == "sm_100a", "spoof: CUTE_DSL_ARCH=sm_100a"


def source_shas(pymod):
    files = [pathlib.Path(pymod.__file__), pathlib.Path(pymod._k.__file__)]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, [str(f) for f in files]


def source_shas_of(modname):
    """source_shas of generator module `modname` without executing it when it is not imported yet: the paths are the import system's
    spec origins (== the module's __file__ / its kernel's __file__, so the JIT key files and their strings are the same); only the
    package __init__ runs.  cache_install / cache_pack use it so that a tarball carrying persistent_cph objects does not import that
    generator (it is imported only when one of its arms is requested: generator())"""
    import importlib.util
    import sys
    if modname in sys.modules:
        return source_shas(sys.modules[modname])
    files = [pathlib.Path(importlib.util.find_spec(modname).origin),
             pathlib.Path(importlib.util.find_spec(modname.rsplit(".", 1)[0] + ".kernel").origin)]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, [str(f) for f in files]




def cache_install(tgz):
    """box side: extract the precompiled module dirs into THIS process's flashinfer JIT dir and stamp meta.json with this box's expected meta
    -- only after checking that the sources' contents, the codegen stack and the arch equal the manifest's.  Idempotent."""
    import flashinfer.jit.cute_dsl_core as CDC
    import flashinfer.jit.env as JE
    rec = dict(kind="cache", tgz=str(tgz))
    try:
        raw = pathlib.Path(tgz).read_bytes()
    except OSError as ex:
        rec.update(installed=False, reason=f"no tarball: {ex}")
        return rec
    sha = hashlib.sha256(raw).hexdigest()[:16]
    marker = JE.FLASHINFER_JIT_DIR / f"kl_cache_{sha}.json"
    if marker.exists():
        rec.update(json.loads(marker.read_text()), already=True)
        return rec
    tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
    man = json.loads(tf.extractfile("manifest.json").read())
    bad = []
    arch = CDC._get_compile_arch()
    if arch != man["arch"]:
        bad.append(f"arch {arch} != {man['arch']}")
    fl = dsl_flavor()
    if fl != man["flavor"]:
        bad.append(f"cutlass-dsl flavour {fl} != {man['flavor']}")
    dv, mv = dist_versions(), man["dists"]
    bad += [f"box: {x}" for x in pins_ok(dv)] + [f"manifest: {x}" for x in pins_ok(mv)]
    for n in BOX_PINS:
        if dv.get(n) != mv.get(n):
            bad.append(f"{n} {dv.get(n)} != manifest {mv.get(n)}")
    stamped, absent = {}, []
    for name, modname in MODULES:
        if name not in man["modules"]:                   # a tarball packed before this generator existed: its kernels compile on use
            absent.append(name)
            continue
        shas, files = source_shas_of(modname)
        if shas != man["modules"][name]["sources"]:
            bad.append(f"{name} sources differ: {shas} vs {man['modules'][name]['sources']}")
        stamped[name] = (files, man["modules"][name]["dir"])
    if bad:
        rec.update(installed=False, reason="; ".join(bad))
        return rec
    n = 0
    for name, (files, mdir) in stamped.items():
        dst = JE.FLASHINFER_JIT_DIR / CDC.sanitize_symbol_name(f"{name}_{arch}_cute_dsl")
        dst.mkdir(parents=True, exist_ok=True)
        for m in tf.getmembers():
            if m.isfile() and m.name.startswith(mdir + "/") and m.name.endswith(".o"):
                (dst / pathlib.Path(m.name).name).write_bytes(tf.extractfile(m).read())
                n += 1
        meta = {"arch": arch, "cute_dsl_version": CDC._get_cute_dsl_version(), "source_sha256": CDC._hash_source_files(tuple(files))}
        (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    rec.update(installed=True, objects=n, jit_dir=str(JE.FLASHINFER_JIT_DIR), manifest_kernels=len(man.get("kernels", [])), sha=sha,
               box_dsl=CDC._get_cute_dsl_version(), flavor=fl, versions=dv, modules_absent=absent)
    marker.write_text(json.dumps({k: rec[k] for k in ("installed", "objects", "jit_dir", "manifest_kernels", "sha")}))
    return rec


def cache_pack(stage, out_tgz, kernels):
    """precompile side: the generator module dirs + manifest.json (imported versions, arch, flavour, source shas, kernel list) -> tgz"""
    import flashinfer.jit.cute_dsl_core as CDC
    import flashinfer.jit.env as JE
    arch = CDC._get_compile_arch()
    man = dict(arch=arch, flavor=dsl_flavor(), dists=dist_versions(), modules={}, kernels=kernels, made=time.strftime("%Y-%m-%d %H:%M"))
    tf = tarfile.open(out_tgz, "w:gz")
    for name, modname in MODULES:
        shas, _ = source_shas_of(modname)
        d = JE.FLASHINFER_JIT_DIR / CDC.sanitize_symbol_name(f"{name}_{arch}_cute_dsl")
        man["modules"][name] = dict(sources=shas, dir=d.name)
        if d.exists():
            for f in sorted(d.glob("*.o")):
                tf.add(f, arcname=f"{d.name}/{f.name}")
    data = json.dumps(man, indent=1).encode()
    ti = tarfile.TarInfo("manifest.json")
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))
    tf.close()
    return man
