"""Ladder spec strings -> make_call specs.  A plain key of kda_b200/arms.json passes as is; "<key>|lever=value,..." is that arm with
named levers switched (arms.with_levers: f = r 0..5, slots = W, bits levers true / false), e.g. "route:rahWTME_x5rnq1_w3|f=4" is the
persistent RA hybrid with 4 of 5 prep roles on servers.  Used by bench/ablation.py and tools/precompile.py (bench/axes.json).

lk8 (ksc/plan/axes/LK8_PORT.md) adds three pseudo-levers, applied here (base, then module, then lk8) before the levers.json ones; arms.json
is untouched:
  base=<route arm>    the arm's knobs := that route arm's knobs (e.g. the k8 hybrid x5mnq1_w2), keeping the world's own bits (P42_ CPD 73 /
                      CPN 75 / CPR 76 / PHU 77, P43_) and the world fields; hy slots / ring / groups / wr from the base.  E.g.
                      "sf:4:onF:p3x|base=route:x5mnq1_w2" = the research arm cpm4SJ_R0x5mnq1_w2 (RA-off SF CP),
                      "ph:4:0:2:0:il|base=route:x5rnq1_w3" = PH (pieces as heads) on the k8 chain
  module=<generator>  run the arm on that generator (persistent / persistent_cph); k8 knobs only (P40_ 0: the RA bit differs per generator)
  lk8=1               the lz frame on the RA-off chain: P42_ |= LZC 27 | LZS 28 | LZ0 field 3 (36-37) | LK8 120 (persistent only)
An arm that runs on `persistent` gets hy ramp 0 / srv_cap 0 / si False where it froze None (the persistent host reads them; None would keep
the previous arm's values).  The hy workspace key and the name get a suffix per pseudo-lever."""
import copy

PSEUDO = ("base", "module", "lk8")
WORLD_P42 = (1 << 73) | (1 << 75) | (1 << 76) | (1 << 77)          # CPD, CPN, CPR, PHU: set by the world, not by the chain's base
LK8_P42 = (1 << 27) | (1 << 28) | (3 << 36) | (1 << 120)            # LZC, LZS, LZ0 field 3 (LZ0 = 5: J0 1, no RAMP), LK8


def _val(s):
    s = s.strip()
    if s.lower() in ("true", "on"):
        return True
    if s.lower() in ("false", "off"):
        return False
    try:
        return int(s)
    except ValueError:
        return s


def pseudo(a, base=None, module=None, lk8=None):
    """a NEW arm dict: arm a (arms.json key or dict) with the lk8 pseudo-levers applied (base, then module, then lk8)"""
    from kda_b200 import arms as AR
    a = copy.deepcopy(AR.arm(a))
    tag = []
    if base is not None:
        b = AR.arm(base)
        assert b["world"] == "route", f"base={base}: a route arm (its knobs are the chain / record / server setting)"
        old = a["knobs"]
        kn = copy.deepcopy(b["knobs"])
        kn["p42"] = int(kn.get("p42") or 0) | (int(old.get("p42") or 0) & WORLD_P42)
        if old.get("p43"):
            kn["p43"] = old["p43"]
        a["knobs"] = kn
        for k in ("slots", "ring", "groups", "wr", "ramp", "srv_cap", "si"):
            a["hy"][k] = b["hy"].get(k)
        if a["world"] != "route":
            a.pop("module", None)          # the world's own generator (persistent for cp / ph)
        tag.append(f"base={base.split(':', 1)[-1]}")
    if module is not None:
        assert int(a["knobs"].get("p40") or 0) == 0 and not a["knobs"].get("p41"), \
            f"module={module}: k8 arms only (P40_ 0, no P41_): the RA / CP-H bits differ per generator"
        a["module"] = module
        tag.append(f"m={module}")
    if AR.module_of(a) == "persistent":
        for k, v in (("ramp", 0), ("srv_cap", 0), ("si", False)):
            if a["hy"].get(k) is None:
                a["hy"][k] = v
    if lk8:
        assert AR.module_of(a) == "persistent" and int(a["knobs"].get("p40") or 0) == 0, "lk8=1: the RA-off chain on the persistent generator"
        a["knobs"]["p42"] = int(a["knobs"].get("p42") or 0) | LK8_P42
        tag.append("lk8")
    if tag:
        a["hy"]["key"] = f"{a['hy']['key']}|{'|'.join(tag)}"
        a["name"] = f"{a.get('name', '')}|{'|'.join(tag)}"
    return a


def resolve(spec):
    if not isinstance(spec, str) or "|" not in spec:
        return spec
    from kda_b200 import arms as AR
    if spec in AR.ARMS:
        return spec        # a frozen arms.json key written in this grammar (12-06 routes.json H4 2K / 4K: ph ...|base=...,back=cp2x*)
    base, rest = spec.split("|", 1)
    lev = {}
    for kv in rest.split(","):
        k, v = kv.split("=", 1)
        lev[k.strip()] = v.strip() if k.strip() == "base" else _val(v)
    ps = {k: lev.pop(k) for k in PSEUDO if k in lev}
    if not ps:
        return AR.with_levers(base, **lev)
    a = pseudo(base, **ps)
    return AR.with_levers(a, **lev) if lev else a
