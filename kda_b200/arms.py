"""Arm table: every routed arm's fork knobs + hybrid settings, frozen from the scoreboard runs' actual fwd calls.

An arm is one point of the design space: a world (route / cp / ph / cph) plus the persistent kernel's knob word values
(KNOBS p2 ... p43, see persistent/forward.py) and its hybrid plan settings (HY: workspace key, ring, slots, groups, ...); `module` names the
generator module (persistent / persistent_cph; default: persistent_cph for the cph / cph0 worlds, else persistent).
U3 (12-06, ksc/plan/unify/U3_BUILD_NOTES.md): every route / pad arm runs on `persistent` (same knobs, P42_ 0, hy ramp 0 / srv_cap 0 /
si False written out: the persistent host reads them and None would keep the previous arm's values; "sg": false: no P44_ SG path, GDN
inputs keep the v-1 host expansion as on persistent_cph); '<key>@cph' is the old persistent_cph entry of a moved key (comparison /
rollback; tests/xmod.py: byte-identical cubins, identical launches); '<key>@persistent' are the U2a twins (= '<key>' but SG open; the cph
RAH arm route:rah_x5rnq1_w3 moved with its P40_ bit 12 -> 31).  Only the CP-H worlds stay on persistent_cph (cph: P41_, U2b; cph0).
To try another point, copy an entry in arms.json and change knobs, or switch named levers (levers.json) with with_levers(); every lever of
the generator stays switchable."""
import contextlib
import copy
import math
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
            kn["p32"] = (15 | (int(kn.get("p32") or 0) & 64)) if r else 0     # pkh: a hybrid keeps the PKH bit (P32_ bit 6)
        elif name == "slots":
            hy["slots"] = int(val)
        elif name == "pkh":
            # pkh PKH: m chain CTAs (P32_ bit 6 + hy pkh_m) on a WS v2 hybrid of persistent_cph or (U2a) persistent; 0 = off.  pkh4: on
            # persistent also the RAH arm (p40 RA | RAH 2147485696, e.g. rahWTME_x5mnq1_w3; its hy ramp 3 is kept)
            mm = int(val or 0)
            if mm and (m not in ("persistent_cph", "persistent") or not int(kn.get("p32") or 0) & 1 or not int(kn.get("p37") or 0) & 1
                       or int(kn.get("p40") or 0) not in ((0, 2147485696) if m == "persistent" else (0,))
                       or (m == "persistent" and any(int(kn.get(w) or 0) for w in ("p42", "p43", "p44")))):
                raise ValueError("pkh: on a WS v2 hybrid (p32 V2, p37 WS; no RA, or on persistent RA | RAH p40 2147485696; persistent: no "
                                 "p42 / p43 / p44 word)")
            if mm and m == "persistent":
                for k, v in (("ramp", 0), ("srv_cap", 0), ("si", False)):
                    if hy.get(k) is None:
                        hy[k] = v              # U2a: the persistent host reads them (None would keep the previous arm's values)
            kn["p32"] = (int(kn.get("p32") or 0) | 64) if mm else (int(kn.get("p32") or 0) & ~64)
            if mm:
                hy["pkh_m"] = mm
            else:
                hy.pop("pkh_m", None)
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


def granule(spec):
    """the token multiple a B = 1 call of arm `spec` needs (ph: equal pieces of whole 32-token chunks; cph: N pieces of whole 64-token
    windows; the rest: whole 64-token chunks)"""
    a = arm(spec)
    w, N = a["world"], int(a.get("N") or 1)
    if w == "ph" and not a.get("phu"):
        return math.lcm(64, 32 * N)
    if w in ("cph", "cph0"):
        return 64 * N
    return 64


def route_b1_padded(H, T):
    """(spec, Tp) for one sequence of T tokens with no measured routes.json cell at T: the arm of the nearest measured cell of the same H
    (log distance; ties -> the shorter cell), and T padded up to that arm's granule.  Pad tokens are identity tokens (k = 0, decay 1:
    e2e/pack_inputs.py), so the call is exact.  None when H has no cells."""
    cells = [c for c in ROUTES if c["H"] == H]
    if not cells:
        return None
    c = min(cells, key=lambda c: (abs(math.log(c["T"] / T)), c["T"]))
    g = granule(c["spec"])
    return c["spec"], -(-int(T) // g) * g


UNALIGNED = "route:k8bet"      # any sequence length not a multiple of 64, H divisible by 8 (measured: 8 x 1000 at H8 / H32)


def route_batch(lens, H, h0=True):
    """the routed arm spec of a call: a routes_old.json row, else B = 1: routes.json, else B > 1: the batch router (batch.route) when
    its arm is in arms.json (route world; a steps 1-6 RA name rah_<x> runs as rahWTME_<x>: batch.arm_of); a call with any length that is
    not a multiple of 64 and no measured row goes to k8bet (UNALIGNED); None when nothing applies"""
    s = old_spec(lens, H, h0)
    if s is not None:
        return s
    if any(int(x) % 64 for x in lens):      # the chunk-64 arms (k8 family, WS hybrids, RA) need whole chunks; k8bet does not
        return UNALIGNED if H % 8 == 0 else None     # the persistent kernels need H divisible by 8
    if len(lens) == 1:
        return route_of(H, int(lens[0]))
    from . import batch
    s = "route:" + batch.arm_of(batch.route(list(lens), H, h0)["arm"])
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
    from . import hylife
    hylife.reset(F)                              # HY lifetime registry (plans keep their own workspaces until they are freed)
