"""Regression checks against the references in tests/ref.
  python tests/compare.py launches <ref.json[.gz]> <new.json>   per cell: the same fwd calls (knobs, HY, argument metadata), the same
                                                                CuTe kernel calls (kernel key + arguments), the same driver launches
  python tests/compare.py cubins <cache.tgz> [tests/ref/cubins.json]
                     every routed CuTe kernel (cache key) is in the precompiled cache and its embedded sm_100a cubins are byte-identical
                     (sha256) to the reference"""
import gzip
import hashlib
import json
import pathlib
import sys
import tarfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
PHU = 1 << 77


def norm(x):
    x = dict(x)
    x.pop("kernel", None)                                   # kernel cache keys hash the fork's knob list; cubins are compared by `cubins`
    if x["kind"] == "fwd":
        x["knobs"] = {k: v for k, v in x["knobs"].items() if v not in (0, None) or k in ("restore_tail",)}   # a knob a fork lacks == 0
        if x["knobs"].get("p40") == 6144:            # U3: persistent_cph's RAH word (RA 11 + RAH 12; its kernel accepts no other RAH value)
            x["knobs"]["p40"] = 2147485696           # == persistent's RAH (RA 11 + RAH 31): route:rah_x5rnq1_w3 moved, same cubin (tests/xmod.py)
        x["hy"] = dict(x["hy"])
        for k, v in (("srv_cap", 0), ("si", False), ("ramp", 0)):    # U3: unset == the host's default (persistent reads HY.get(k, 0 / False);
            if x["hy"].get(k) is None:                               # persistent_cph has no such options) -- an arm moved to persistent
                x["hy"][k] = v                                       # writes them out explicitly
        if not (int(x["knobs"].get("p42", 0)) >> 77) & 1:          # piece bases are read only by PHU launches
            x["hy"].pop("ph_base", None)
            x["hy"].pop("ph_len", None)
    x.pop("module", None)
    return x


def launches(a, b):
    rd = lambda p: json.load((gzip.open if p.endswith('.gz') else open)(p, 'rt'))  # noqa: E731
    A, B = rd(a), rd(b)
    assert [(r["H"], r["T"], r["spec"]) for r in A] == [(r["H"], r["T"], r["spec"]) for r in B], "cell lists differ"
    bad = 0
    for ra, rb in zip(A, B):
        la, lb = [norm(x) for x in ra["launches"]], [norm(x) for x in rb["launches"]]
        ok = ra["error"] is None and rb["error"] is None and la == lb
        tag = f"H{ra['H']:>2} T{ra['T']:>6} {ra['spec']:<36}"
        if ok:
            print(f"{tag} SAME  {len(la)} launches")
            continue
        bad += 1
        print(f"{tag} DIFF  errors {ra['error']} | {rb['error']}  n {len(la)} vs {len(lb)}")
        for i, (x, y) in enumerate(zip(la, lb)):
            if x != y:
                for k in sorted(set(x) | set(y)):
                    if x.get(k) != y.get(k):
                        print(f"   launch {i} {x.get('kind')}/{y.get('kind')} field {k}: {json.dumps(x.get(k))[:300]} | {json.dumps(y.get(k))[:300]}")
                break
    print(f"LAUNCHES {len(A) - bad}/{len(A)} cells identical")
    return bad


def objs(tgz):
    out = {}
    tf = tarfile.open(tgz)
    for m in tf.getmembers():
        if m.isfile() and m.name.endswith(".o"):
            out[pathlib.Path(m.name).stem] = tf.extractfile(m).read()
    return out


def cubins(tgz, ref=None):
    import elfx
    ref = ref or str(pathlib.Path(__file__).resolve().parent / "ref" / "cubins.json")
    R = json.load(open(ref))
    N = objs(tgz)
    bad = 0
    for k, r in sorted(R.items()):
        if k not in N:
            bad += 1
            print(f"{k}: MISSING from {tgz} {r['specs'][:3]}")
            continue
        got = [hashlib.sha256(c).hexdigest() for c in elfx.cubins(N[k])]
        same = got == r["sha256"]
        bad += not same
        print(f"{k}: {'IDENTICAL' if same else 'DIFFERENT'} {r['specs'][:3]}{' ...' if len(r['specs']) > 3 else ''}")
    print(f"CUBINS {len(R) - bad}/{len(R)} kernels byte-identical")
    return bad


if __name__ == "__main__":
    sys.exit(1 if {"launches": launches, "cubins": cubins}[sys.argv[1]](*sys.argv[2:4]) else 0)
