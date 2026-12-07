"""PKH cubin / SASS gates (no GPU; cuobjdump for SASS).
  python tests/pkh_cubins.py same BASE.tgz[,..] NEW.tgz[,..] [--module persistent_cph]
      every kernel of the base tarballs (by cache name) is in the new ones and its embedded sm_100a cubins are byte-identical
  python tests/pkh_cubins.py sass MAP.json TGZ[,..] OUT_DIR
      per round row: the PKH kernel vs its knob-off twin (route:x5mnq1_w2, same row): SASS line diff, instruction-class deltas, the
      diff hunks written to OUT_DIR/<row>.diff (addresses / encodings stripped), register / spill counts
  python tests/pkh_cubins.py twins MAP.json TGZ[,..] OUT_DIR
      U2a (pkh_precompile.py set twins): per H, the persistent_cph kernel vs the persistent kernel of the PKH arm and of the knob-off
      control x5mnq1_w2: cubin bytes, normalised SASS (branch targets masked, as results/u4/gates/gate_cmp.py), raw SASS line diff,
      register / spill counts
  python tests/pkh_cubins.py rah MAP.json TGZ[,..] OUT_DIR
      pkh4 (pkh_precompile.py set rah): per H, the PKH-RAH kernel (route:pkh<m>_rahWTME_x5mnq1_w3) vs the unpacked
      route:rahWTME_x5mnq1_w3 kernel: as sass (line diff, instruction-class deltas, hunks, register / spill counts)"""
import collections
import difflib
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import elfx  # noqa: E402

CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"


def objs(tgzs):
    out = {}
    for t in tgzs.split(","):
        tf = tarfile.open(t)
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".o"):
                out[pathlib.Path(m.name).stem] = (pathlib.Path(m.name).parent.name, tf.extractfile(m).read())
    return out


def same(base, new, module=None):
    B, N = objs(base), objs(new)
    bad = n = 0
    for k in sorted(B):
        if module and B[k][0] != f"kda_b200_{module}_sm100a_cute_dsl":
            continue
        n += 1
        if k not in N:
            bad += 1
            print(f"{k}: MISSING from the new tarballs")
            continue
        a = [hashlib.sha256(c).hexdigest() for c in elfx.cubins(B[k][1])]
        b = [hashlib.sha256(c).hexdigest() for c in elfx.cubins(N[k][1])]
        ok = a == b and len(a) > 0
        bad += not ok
        print(f"{k}: {'IDENTICAL' if ok else 'DIFFERENT'} ({len(a)} cubin{'s' if len(a) != 1 else ''})")
    print(f"PKH CUBINS {n - bad}/{n} base kernels byte-identical in the new build{' (' + module + ')' if module else ''}")
    return bad


def sass_lines(obj):
    with tempfile.TemporaryDirectory() as td:
        out = []
        for i, c in enumerate(elfx.cubins(obj)):
            p = pathlib.Path(td) / f"k{i}.cubin"
            p.write_bytes(c)
            txt = subprocess.run([CUOBJDUMP, "-sass", str(p)], capture_output=True, text=True).stdout
            for ln in txt.splitlines():
                m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;", ln)
                if m:
                    out.append(re.sub(r"\s+", " ", m.group(1)))
        return out


def res_usage(obj):
    with tempfile.TemporaryDirectory() as td:
        rs = []
        for i, c in enumerate(elfx.cubins(obj)):
            p = pathlib.Path(td) / f"k{i}.cubin"
            p.write_bytes(c)
            rs.append(subprocess.run([CUOBJDUMP, "-res-usage", str(p)], capture_output=True, text=True).stdout.strip().splitlines()[-1:])
        return rs


def opclass(ln):
    op = ln.split()[0] if not ln.startswith("@") else ln.split()[1]
    return op.split(".")[0]


def sass(mapf, tgzs, outdir, off_spec="route:x5mnq1_w2"):
    # kernels per (H, family): a kernel compiled earlier in the same process logs no event, and every pkh<m> arm of one H is one kernel
    # (m is a runtime plan field); MAP may be several comma-separated map files (the round's and the knob-off twins')
    M = [r for f in mapf.split(",") for r in json.loads(pathlib.Path(f).read_text())]
    O = objs(tgzs)
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    by = collections.defaultdict(dict)
    for r in M:
        fam = "pkh" if "pkh" in r["spec"] else r["spec"]
        if r.get("kernels") and fam not in by[r["H"]] and not r.get("routed"):      # routed = why the hybrid fell back to k8
            by[r["H"]][fam] = r["kernels"][0].split("/")[-1]
    summ = []
    for H, arms in sorted(by.items()):
        row = f"H{H}"
        off = arms.get(off_spec)
        on = arms.get("pkh")
        if not off or not on or off not in O or on not in O:
            summ.append(dict(row=row, note=f"pair missing: off {off} on {on}"))
            continue
        if on == off:
            summ.append(dict(row=row, note="PKH kernel == knob-off kernel name (?)"))
            continue
        a, b = sass_lines(O[off][1]), sass_lines(O[on][1])
        d = list(difflib.unified_diff(a, b, lineterm="", n=2))
        hunks = sum(1 for x in d if x.startswith("@@"))
        add = collections.Counter(opclass(x[1:]) for x in d if x.startswith("+") and not x.startswith("+++"))
        rem = collections.Counter(opclass(x[1:]) for x in d if x.startswith("-") and not x.startswith("---"))
        (outdir / f"{row.replace(':', '_')}.diff").write_text("\n".join(d) + "\n")
        delta = {k: add[k] - rem[k] for k in sorted(set(add) | set(rem)) if add[k] != rem[k]}
        rec = dict(row=row, off=off, on=on, n_off=len(a), n_on=len(b), hunks=hunks, added=sum(add.values()), removed=sum(rem.values()),
                   net_by_op=delta, stl=(sum("STL" in x for x in a), sum("STL" in x for x in b)),
                   ldl=(sum("LDL" in x for x in a), sum("LDL" in x for x in b)), res_off=res_usage(O[off][1]), res_on=res_usage(O[on][1]))
        summ.append(rec)
        print(json.dumps(rec), flush=True)
    (outdir / "sass_summary.json").write_text(json.dumps(summ, indent=1))
    return 0


def twins(mapf, tgzs, outdir):
    M = [r for f in mapf.split(",") for r in json.loads(pathlib.Path(f).read_text())]
    O = objs(tgzs)
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    by = collections.defaultdict(dict)
    for r in M:
        fam = ("pkh" if "pkh" in r["spec"] else "off") + (":persistent" if ("@persistent" in r["spec"] or "module=persistent" in r["spec"])
                                                          else ":cph")
        if r.get("kernels") and fam not in by[r["H"]] and not r.get("routed") and not r.get("error"):
            by[r["H"]][fam] = r["kernels"][0].split("/")[-1]
    summ, bad = [], 0

    def normed(lines):
        return [re.sub(r"0x[0-9a-f]+", "#", t) if t.startswith(("BRA", "CALL", "JMP", "@")) else t for t in lines]
    for H, ks in sorted(by.items()):
        for fam in ("off", "pkh"):
            row = f"H{H} {fam}"
            c, p = ks.get(fam + ":cph"), ks.get(fam + ":persistent")
            if not c or not p or c not in O or p not in O:
                summ.append(dict(row=row, note=f"pair missing: cph {c} persistent {p}"))
                bad += 1
                continue
            a, b = sass_lines(O[c][1]), sass_lines(O[p][1])
            same_bytes = [hashlib.sha256(x).hexdigest() for x in elfx.cubins(O[c][1])] == \
                [hashlib.sha256(x).hexdigest() for x in elfx.cubins(O[p][1])]
            same_norm = normed(a) == normed(b)
            d = list(difflib.unified_diff(a, b, lineterm="", n=2))
            (outdir / f"H{H}_{fam}.diff").write_text("\n".join(d) + "\n")
            add = collections.Counter(opclass(x[1:]) for x in d if x.startswith("+") and not x.startswith("+++"))
            rem = collections.Counter(opclass(x[1:]) for x in d if x.startswith("-") and not x.startswith("---"))
            rec = dict(row=row, cph=c, persistent=p, same_bytes=same_bytes, same_norm_sass=same_norm, n=(len(a), len(b)),
                       hunks=sum(1 for x in d if x.startswith("@@")), net_by_op={k: add[k] - rem[k] for k in sorted(set(add) | set(rem))
                                                                               if add[k] != rem[k]},
                       stl=(sum("STL" in x for x in a), sum("STL" in x for x in b)), ldl=(sum("LDL" in x for x in a), sum("LDL" in x for x in b)),
                       res=(res_usage(O[c][1]), res_usage(O[p][1])))
            bad += fam == "pkh" and not same_norm
            summ.append(rec)
            print(json.dumps(rec), flush=True)
    (outdir / "twins_summary.json").write_text(json.dumps(summ, indent=1))
    n = [r for r in summ if "same_norm_sass" in r]
    print(f"PKH TWINS SASS: {sum(r['same_norm_sass'] for r in n)}/{len(n)} pairs normalised-SASS identical "
          f"(pkh {sum(r['same_norm_sass'] for r in n if r['row'].endswith('pkh'))}/{sum(1 for r in n if r['row'].endswith('pkh'))}, "
          f"control {sum(r['same_norm_sass'] for r in n if r['row'].endswith('off'))}/{sum(1 for r in n if r['row'].endswith('off'))}); "
          f"cubin bytes identical {sum(r['same_bytes'] for r in n)}/{len(n)}")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "twins":
        sys.exit(twins(*sys.argv[2:5]))
    if cmd == "same":
        mod = sys.argv[sys.argv.index("--module") + 1] if "--module" in sys.argv else None
        sys.exit(1 if same(sys.argv[2], sys.argv[3], mod) else 0)
    if cmd == "rah":
        sys.exit(sass(*sys.argv[2:5], off_spec="route:rahWTME_x5mnq1_w3"))
    sys.exit(sass(*sys.argv[2:5]))
