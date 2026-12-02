"""Arm table: every routed arm's fork knobs + hybrid settings, frozen from the scoreboard runs' actual fwd calls.

An arm is one point of the design space: a world (route / cp / ph / cph) plus the persistent kernel's knob word values
(KNOBS p2 ... p43, see persistent/forward.py) and its hybrid plan settings (HY: workspace key, ring, slots, groups, ...); `module` names the
generator module (persistent / persistent_cph; default: persistent_cph for the cph world, else persistent).
To try another point, copy an entry in arms.json and change knobs; every lever of the generator stays switchable."""
import contextlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ARMS = json.loads((HERE / "arms.json").read_text())
ROUTES = json.loads((HERE / "routes.json").read_text())["cells"]
ROUTES_WIDE = json.loads((HERE / "routes_wide.json").read_text())["cells"]
_WIDE = {(tuple(c["lens"]), c["H"], c["h0"] != "absent"): c["spec"] for c in ROUTES_WIDE}


def arm(spec):
    return ARMS[spec]


def route_of(H, T):
    """the routed arm spec of a B = 1 (H, T) cell, or None when the table has no such cell"""
    for c in ROUTES:
        if c["H"] == H and c["T"] == T:
            return c["spec"]
    return None


def wide_spec(lens, H, h0=True):
    """the routed arm spec of a measured row of routes_wide.json (B > 1 batches; B = 1 at H 48-96 or h0 absent), or None"""
    return _WIDE.get((tuple(int(x) for x in lens), int(H), bool(h0)))


UNALIGNED = "route:k8bet"      # any sequence length not a multiple of 64, H divisible by 8 (measured: 8 x 1000 at H8 / H32)


def route_batch(lens, H, h0=True):
    """the routed arm spec of a call: a routes_wide.json row, else B = 1: routes.json, else B > 1: the batch router (broute.route) when
    its arm is in arms.json (route world); a call with any length that is not a multiple of 64 and no measured row goes to k8bet
    (UNALIGNED); None when nothing applies"""
    s = wide_spec(lens, H, h0)
    if s is not None:
        return s
    if any(int(x) % 64 for x in lens):      # the chunk-64 arms (k8 family, WS hybrids, RA) need whole chunks; k8bet does not
        return UNALIGNED if H % 8 == 0 else None     # the persistent kernels need H divisible by 8
    if len(lens) == 1:
        return route_of(H, int(lens[0]))
    from . import broute
    s = "route:" + broute.route(list(lens), H, h0)["arm"]
    return s if s in ARMS else None


@contextlib.contextmanager
def knobs(F, a, replay_key=True):
    """set fork module F's KNOBS / HY to arm a for one call (all p* / trace knobs zeroed first, zeroed again after).
    HY entries frozen as None were never set for that arm and are left alone."""
    zero = {k: 0 for k in F.KNOBS if k.startswith("p") or k == "trace"}
    F.KNOBS.update(zero)
    F.KNOBS.update(a["knobs"])
    hy = {k: v for k, v in a["hy"].items() if v is not None}
    F.HY.update(hy)
    if replay_key:
        F.REPLAY["key"] = hy["key"]
    try:
        yield F
    finally:
        F.KNOBS.update(zero)


def reset_row(F):
    """free a fork's per-shape workspaces (hybrid rings, plans) once no CUDA graph holds them"""
    for d in (F.HY.get("bufs"), F.HY.get("ptr"), F.HY.get("meta"), F.HY.get("routed"), F.HY.get("fast")):
        if d is not None:
            d.clear()
    F.HY["last"] = None
    F.HY["tbuf"] = None
    for k in ("bufs", "ptr", "meta"):
        if isinstance(F.REPLAY.get(k), dict):
            F.REPLAY[k].clear()
