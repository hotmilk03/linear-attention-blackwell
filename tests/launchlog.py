"""Launch log for the equivalence gate (tests/equiv.py): every persistent fwd / fwd_cp call (knobs + HY), every CuTe-DSL kernel call
(through kda_b200.jit's build hook) and every ctypes driver launch, with argument metadata (tensors: shape / stride / dtype + sha of
integer contents; scalars by value)."""
import builtins, ctypes, hashlib, json, sys
LOG = []
CAP = [0]


def capturing():
    import torch
    return CAP[0] > 0 or torch.cuda.is_current_stream_capturing()
_FN = {}


def _meta(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            d = dict(t=list(x.shape), s=list(x.stride()), dt=str(x.dtype).replace('torch.', ''))
            if not x.is_floating_point() and x.numel() <= (1 << 22) and not capturing():
                d['h'] = hashlib.sha1(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]
            return d
    except Exception:
        pass
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_meta(y) for y in x]
    return type(x).__name__


def wrap_kernel(fn, module, kernel):
    def w(*a, **k):
        if capturing():
            LOG.append(dict(kind='cute_cap', kernel=kernel, args=[_meta(x) for x in a]))
            return fn(*a, **k)
        LOG.append(dict(kind='cute', kernel=kernel, args=[_meta(x) for x in a],
                        kw={kk: _meta(v) for kk, v in sorted(k.items())}))
        return fn(*a, **k)
    return w


def patch_hookmod(PA):
    if getattr(PA, '_ll', False):
        return
    PA._ll = True
    orig = PA.install_hook

    def install_hook(mode='run', mods=None, *a, **k):
        orig(mode, mods, *a, **k)
        if mods is None:
            mods = PA.forks()
        for m in mods:
            h = m.build_and_load_cute_dsl_kernel
            if getattr(h, '_ll', False):
                continue
            def h2(module_name, kernel_name, compile_fn, extra_key_files=(), _h=h):
                return wrap_kernel(_h(module_name, kernel_name, compile_fn, extra_key_files), module_name, kernel_name)
            h2._ll = True
            m.build_and_load_cute_dsl_kernel = h2
    PA.install_hook = install_hook


class _Fn:
    def __init__(s, real, name):
        object.__setattr__(s, '_r', real); object.__setattr__(s, '_n', name)

    def __setattr__(s, k, v):
        setattr(s._r, k, v)

    def __getattr__(s, k):
        return getattr(s._r, k)

    def __call__(s, *a):
        n = s._n
        if n == 'cuModuleGetFunction':
            rc = s._r(*a)
            try:
                _FN[ctypes.cast(a[0], ctypes.POINTER(ctypes.c_void_p))[0] if not hasattr(a[0], '_obj') else a[0]._obj.value] = a[2].value.decode() if hasattr(a[2], 'value') else str(a[2])
            except Exception:
                pass
            return rc
        if n == 'cuLaunchKernel':
            f = a[0].value if hasattr(a[0], 'value') else a[0]
            LOG.append(dict(kind='drv', fn=_FN.get(f, '?'), grid=[int(getattr(x, 'value', x)) for x in a[1:4]],
                            block=[int(getattr(x, 'value', x)) for x in a[4:7]], smem=int(getattr(a[7], 'value', a[7]))))
        if n == 'cuLaunchKernelEx':
            f = a[1].value if hasattr(a[1], 'value') else a[1]
            LOG.append(dict(kind='drv', fn=_FN.get(f, '?'), ex=True))
        return s._r(*a)


class _Lib:
    def __init__(s, real):
        object.__setattr__(s, '_r', real); object.__setattr__(s, '_c', {})

    def __getattr__(s, k):
        if k in ('cuModuleGetFunction', 'cuLaunchKernel', 'cuLaunchKernelEx'):
            if k not in s._c:
                s._c[k] = _Fn(getattr(s._r, k), k)
            return s._c[k]
        return getattr(s._r, k)

    def __setattr__(s, k, v):
        setattr(s._r, k, v)


def _patch_graph():
    import torch
    G = torch.cuda.CUDAGraph
    if getattr(G, '_ll', False):
        return
    ob, oe = G.capture_begin, G.capture_end
    def cb(self, *a, **k):
        CAP[0] += 1
        return ob(self, *a, **k)
    def ce(self, *a, **k):
        try:
            return oe(self, *a, **k)
        finally:
            CAP[0] -= 1
    G.capture_begin, G.capture_end, G._ll = cb, ce, True


HYK = ('key', 'wr', 'ring', 'slots', 'groups', 'srv_cap', 'si', 'ramp', 'ph_base', 'ph_len')


def _plainv(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_plainv(x) for x in v]
    return type(v).__name__


def wrap_forward(mod, tag):
    if getattr(mod, '_llf', False):
        return
    mod._llf = True
    for fname in ('fwd', 'fwd_cp'):
        f = getattr(mod, fname, None)
        if f is None:
            continue
        def w(*a, _f=f, _n=fname, **k):
            LOG.append(dict(kind='fwd', fn=_n, cap=capturing(), knobs={kk: _plainv(v) for kk, v in sorted(mod.KNOBS.items())},
                            hy={kk: _plainv(mod.HY.get(kk)) for kk in HYK},
                            args=[_meta(x) for x in a] if not capturing() else None,
                            kw={kk: _meta(v) for kk, v in sorted(k.items())} if not capturing() else None))
            return _f(*a, **k)
        setattr(mod, fname, w)


def install():
    try:
        _patch_graph()
    except Exception as e:
        print('launchlog: graph patch failed', e)
    oc = ctypes.CDLL

    class CDLL(oc):
        pass
    def mk(name, *a, **k):
        lib = oc(name, *a, **k)
        return _Lib(lib) if name and 'cuda' in str(name) and 'cudart' not in str(name) else lib
    ctypes.CDLL = mk
    oi = builtins.__import__

    def imp(name, *a, **k):
        m = oi(name, *a, **k)
        for hm in ('kda_b200.jit',):
            if hasattr(sys.modules.get(hm), 'install_hook'):
                patch_hookmod(sys.modules[hm])
        for mn, mm in list(sys.modules.items()):
            if mn.endswith('.forward') and mn.startswith('kda_b200.') and hasattr(mm, 'KNOBS') \
                    and not getattr(mm, '_llf', False):
                wrap_forward(mm, mn)
        return m
    builtins.__import__ = imp


def dump(path):
    json.dump(LOG, open(path, 'w'))
