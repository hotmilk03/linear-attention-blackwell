"""Arm table: every routed arm's fork knobs + hybrid settings, frozen from the scoreboard runs' actual fwd calls.

An arm is one point of the design space: a world (route / cp / ph / cph) plus the persistent kernel's knob word values
(KNOBS p2 ... p43, see persistent/forward.py) and its hybrid plan settings (HY: workspace key, ring, slots, groups, ...); `module` names the
generator module (persistent / persistent_cph; default: persistent_cph for the cph / cph0 worlds, else persistent).
To try another point, copy an entry in arms.json and change knobs, or switch named levers (levers.json) with with_levers(); every lever of
the generator stays switchable."""
import contextlib
import copy
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ARMS = json.loads((HERE / "arms.json").read_text())
LEVERS = json.loads((HERE / "levers.json").read_text())["levers"]
ROUTES = json.loads((HERE / "routes.json").read_text())["cells"]
ROUTES_OLD = json.loads((HERE / "routes_old.json").read_text())["cells"]
_WIDE = {(tuple(c["lens"]), c["H"], c["h0"] != "absent"): c["spec"] for c in ROUTES_OLD}


def arm(spec):
    """an arms.json entry by key, or an arm dict itself (e.g. from with_levers)"""
    return spec if isinstance(spec, dict) else ARMS[spec]


def module_of(a):
    return a.get("module") or ("persistent_cph" if a["world"] in ("cph", "cph0") else "persistent")


def _bits_of(name, lv, m):
    b = lv["bits"]
    if all(k[1:].isdigit() for k in b):                   # knob words directly (same encoding on every generator)
        return b
    if m not in b:
        raise ValueError(f"lever {name} has no encoding on generator {m} (it has: {sorted(b)})")
    return b[m]


def with_levers(spec, **levers):
    """a NEW arm dict = arm `spec` (key of arms.json or an arm dict) with named levers (levers.json) switched: bits levers True / False,
    f = r (0..5), slots = W, field levers (cf, frame_off, fstep, N) = value on an arm of a world that has the field.  Pure: ARMS is not
    touched.  The hy workspace key gets the lever suffix (its own hybrid workspaces).  xb (p33 bit 0) is re-derived when f or dk_c2a1
    changes: a hybrid whose chain lacks C2 + A1 needs it.  World changes (cp / cph / pad / ph) are not levers of an arm: pick the arm of
    that world in arms.json.  make_call(..., spec=with_levers(...)) runs the result."""
    a = copy.deepcopy(arm(spec))
    kn, hy = a["knobs"], a["hy"]

    def apply(name, val):
        if name not in LEVERS:
            raise KeyError(f"unknown lever {name}; levers.json has {sorted(LEVERS)}")
        lv = LEVERS[name]
        m = module_of(a)
        if lv["kind"] == "world":
            raise ValueError(f"{name}: a world change, not a lever of one arm (pick the arm of that world in arms.json)")
        if name == "f":
            r = int(val)
            assert 0 <= r <= 5, r
            kn["p31"] = (1 | (((1 << r) - 1) << 2)) if r else 0
            kn["p32"] = 15 if r else 0
        elif name == "slots":
            hy["slots"] = int(val)
        elif lv["kind"] == "field":
            if lv["field"] not in a:
                raise ValueError(f"{name}: world {a['world']} has no field {lv['field']}")
            a[lv["field"]] = val
        else:
            new_m = (lv.get("module_on" if val else "module_off") or {}).get(m)
            if new_m:                                  # a lever that lives on a sibling generator (none today)
                m = a["module"] = new_m
            for w, bits in _bits_of(name, lv, m).items():
                mask = sum(1 << b for b in bits)
                kn[w] = (kn.get(w) or 0) | mask if val else (kn.get(w) or 0) & ~mask
            for k, v in (lv.get("hy_on" if val else "hy_off") or {}).get(m, {}).items():
                hy[k] = v
        for k, v in (lv.get("also") or {}).items():    # a lever that implies another (frame_off clears the lz bits)
            apply(k, v if val else not v)
    for name, val in levers.items():
        apply(name, val)
    if "f" in levers or "dk_c2a1" in levers:
        c2a1 = bool((kn.get("p21") or 0) & 4) and ((kn.get("p23") or 0) & 14) == 14
        xb = 1 if (kn.get("p31") or 0) and not c2a1 else 0
        kn["p33"] = ((kn.get("p33") or 0) & ~1) | xb
    tag = ",".join(f"{k}={v}" for k, v in sorted(levers.items()))
    hy["key"] = f"{hy['key']}|{tag}" if tag else hy["key"]
    a["levers"] = dict(base=spec if isinstance(spec, str) else a.get("levers", {}).get("base"), set=dict(levers))
    return a


def route_of(H, T):
    """the routed arm spec of a B = 1 (H, T) cell, or None when the table has no such cell"""
    for c in ROUTES:
        if c["H"] == H and c["T"] == T:
            return c["spec"]
    return None


def old_spec(lens, H, h0=True):
    """the routed arm spec of a measured row of routes_old.json (B > 1 batches; B = 1 at H 48-96 or h0 absent), or None"""
    return _WIDE.get((tuple(int(x) for x in lens), int(H), bool(h0)))


UNALIGNED = "route:k8bet"      # any sequence length not a multiple of 64, H divisible by 8 (measured: 8 x 1000 at H8 / H32)


def route_batch(lens, H, h0=True):
    """the routed arm spec of a call: a routes_old.json row, else B = 1: routes.json, else B > 1: the batch router (batch.route) when
    its arm is in arms.json (route world); a call with any length that is not a multiple of 64 and no measured row goes to k8bet
    (UNALIGNED); None when nothing applies"""
    s = old_spec(lens, H, h0)
    if s is not None:
        return s
    if any(int(x) % 64 for x in lens):      # the chunk-64 arms (k8 family, WS hybrids, RA) need whole chunks; k8bet does not
        return UNALIGNED if H % 8 == 0 else None     # the persistent kernels need H divisible by 8
    if len(lens) == 1:
        return route_of(H, int(lens[0]))
    from . import batch
    s = "route:" + batch.route(list(lens), H, h0)["arm"]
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
