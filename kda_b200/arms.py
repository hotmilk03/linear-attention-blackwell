"""Arm table: every routed arm's fork knobs + hybrid settings, frozen from the scoreboard runs' actual fwd calls.

An arm is one point of the design space: a world (route / cp / ph / cph) plus the persistent kernel's knob word values
(KNOBS p2 ... p43, see persistent/forward.py) and its hybrid plan settings (HY: workspace key, ring, slots, groups, ...).
To try another point, copy an entry in arms.json and change knobs; every lever of the generator stays switchable."""
import contextlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ARMS = json.loads((HERE / "arms.json").read_text())
ROUTES = json.loads((HERE / "routes.json").read_text())["cells"]


def arm(spec):
    return ARMS[spec]


def route_of(H, T):
    """the routed arm spec of a B = 1 (H, T) cell, or None when the table has no such cell"""
    for c in ROUTES:
        if c["H"] == H and c["T"] == T:
            return c["spec"]
    return None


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
