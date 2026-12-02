"""Shared plumbing of tools/ktrace.py and tools/ncu.py: arm items, shapes, inputs, the build hook.

Arm item (command line):  SPEC                       a key of kda_b200/arms.json
                          SPEC+lever=value+...       arms.with_levers(SPEC, lever=value, ...)   (1 / 0, on / off, true / false, ints)
                          file.json                  an arm dict saved from Python (json.dump(arms.with_levers(...), f))
Shape:  --shape BxT:H[:h0] (e.g. 1x8192:32, 2x4096:16:zero; h0 random | zero | mixed | absent), else the first table row that routes
the arm (routes.json, routes_old.json, bench/ladders.json)."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "bench", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from kda_b200 import arms as AR  # noqa: E402

LADDERS = json.loads((ROOT / "bench" / "ladders.json").read_text())["rows"]


def _val(v):
    lv = v.lower()
    if lv in ("true", "on", "yes"):
        return True
    if lv in ("false", "off", "no"):
        return False
    try:
        return int(v)
    except ValueError:
        return v


def resolve(item):
    """an arm item -> (label, spec for make_call: key or arm dict, base key or None)"""
    if item.endswith(".json") and pathlib.Path(item).exists():
        a = json.loads(pathlib.Path(item).read_text())
        a = a.get("spec", a) if isinstance(a, dict) and "knobs" not in a else a
        return pathlib.Path(item).stem, a, (a.get("levers") or {}).get("base")
    spec, *lv = item.split("+")
    if spec not in AR.ARMS:
        raise KeyError(f"{spec}: not a key of kda_b200/arms.json")
    if not lv:
        return spec, spec, spec
    kw = {}
    for x in lv:
        k, _, v = x.partition("=")
        kw[k] = _val(v) if v else True
    return item, AR.with_levers(spec, **kw), spec


def parse_shape(s):
    """'BxT:H[:h0]' or 'L1,L2,..:H[:h0]' -> (lens, H, h0)"""
    parts = s.split(":")
    H = int(parts[1])
    h0 = parts[2] if len(parts) > 2 else "random"
    if "x" in parts[0]:
        B, T = parts[0].split("x")
        lens = [int(T)] * int(B)
    else:
        lens = [int(x) for x in parts[0].split(",")]
    return lens, H, h0


def shape_name(lens, H, h0="random"):
    s = f"{len(lens)}x{lens[0]}" if len(set(lens)) == 1 else ",".join(map(str, lens))
    return f"{s}:{H}" + ("" if h0 == "random" else f":{h0}")


def shape_of(key):
    """(lens, H, h0) of the first table row that names arm `key`, or None"""
    for c in AR.ROUTES:
        if c["spec"] == key:
            return [c["T"]], c["H"], "random"
    for c in AR.ROUTES_OLD:
        if c["spec"] == key:
            return list(c["lens"]), c["H"], c["h0"]
    for r in LADDERS:
        if key in [r["denominator"], r["ctrl"]] + [s["spec"] for s in r["steps"]]:
            return list(r["lens"]), r["H"], r["h0"]
    return None


def ladder(row):
    """bench/ladders.json row id -> (lens, H, h0, [(item, step label)])"""
    for r in LADDERS:
        if r["row"] == row:
            return list(r["lens"]), r["H"], r["h0"], [(s["spec"], s["step"]) for s in r["steps"]]
    raise KeyError(f"{row}: not a row of bench/ladders.json ({[r['row'] for r in LADDERS]})")


def setup(torch, mode, caches=(), dry=False):
    """jit install + caches + (dry: spoofed B200) + build hook mode ('run' | 'check' | 'precompile') -> jit module"""
    from kda_b200 import jit
    jit.install()
    out = []
    for t in caches:
        if t:
            r = jit.cache_install(t)
            out.append(r)
            print(json.dumps(r, default=str)[:400], flush=True)
    if dry or mode == "precompile":
        jit.spoof_b200()
    jit.install_hook(mode)
    return jit


def inputs(lens, H, h0):
    import inputs as IN
    return IN.make_batch(lens, H, h0)


def make(kda_b200, inp, st0, lens, h0, spec):
    q, k, v, g, beta, A_log, dt, cu = inp
    return kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if h0 == "absent" else st0, spec=spec, cu_seqlens=lens, h0=h0 != "absent")


def final_state(c):
    return c.st if c.st is not None else c.fin_box[0]


def reset(torch, jit):
    """free every loaded generator's per-shape workspaces (no CUDA graph may hold them)"""
    torch.cuda.synchronize()
    for F in jit.loaded_forks():
        AR.reset_row(F)
    torch.cuda.empty_cache()
