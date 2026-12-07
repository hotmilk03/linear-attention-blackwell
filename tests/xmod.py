"""U3 cross-module gate (ksc/plan/unify/UNIFY_PLAN.md U3 / U5, UNIFY_CENSUS.md section 5): a persistent_cph arm A against its persistent
remap B = A with module persistent, the cph RAH bit (P40_ bit 12) re-encoded to persistent's (bit 31), P42_ 0, hy ramp 0 / srv_cap 0 /
si False written out (the persistent host reads them; None would keep the previous arm's values) and "sg": false (api._sg_arm: no P44_ SG
path, GDN inputs keep the v-1 host expansion -- the flip changes nothing observable).  After U3, A is the alias
'<key>@cph' (the old entry, kept for comparison and rollback) and arms.json's '<key>' must equal B.  $0 stages (no kernel runs):

  CUTE_DSL_ARCH=sm_100a python tests/xmod.py build <stage dir> <map.json> [--arms k1,k2] [--shard i/n]
      (any CUDA GPU, spoofed B200) every cell where an arm is used -- routes_old.json rows, bench/{ladders, axes, lk8, ptx1, phc,
      pkh_twins}.json rows, the PKH round rows (tests/pkh_rows.py), batch-router rows under every env variant, the e2e checks
      (e2e/precompile.py VERIFY_DIAG, e2e/hybrid_diag.py) -- runs A then B (one eager call each) with the precompile hook (kernels
      compiled + exported, then no-ops) and tests/launchlog.py: the kernels each call launched (module / cache key) + its launch log
  python tests/xmod.py cmp <map.json>[,..] <stage dir>[,..] <report.json> [--diffs DIR]
      per (cell, arm): (1) cubins byte-identical (sha256 of the embedded sm_100a cubins, kernel by kernel); else the normalised SASS
      (tools/sass_gate.py's norm: opcodes + operands, branch targets masked), instruction counts, opcode deltas, STL / LDL and per-role
      spills, the first differing instruction and the role it sits in, diff hunks (DIR/<arm>.diff); (2) launch logs identical under the
      U3 norm (tests/compare.py's norm + hy srv_cap / si / ramp None == 0 / False / 0 -- the cph host has no such options -- and A's cph
      RAH bit read as persistent's); (3) arms.json consistency: '<key>' == remap('<key>@cph') where the alias exists
  python tests/xmod.py pp [budget_s]
      DSL AST preprocess time + RSS of _pkd in persistent/kernel.py and persistent_cph/kernel.py (one subprocess each; rule 5: ~6 s)
  python tests/xmod.py cells [--arms k1,k2]          the cell list (no GPU)
  python tests/xmod.py bitwise <rows.json> <out.json> [--cache a.tgz,b.tgz] [--rows r1,r2]      (B200, real kernels: the U3 box)
      per row of a ladders-form file (bench/u3box.json): every spec of the row on the row's seeded inputs, eager twice, then one CUDA
      graph each (captured after the eager calls, replayed 3 times); out / final state compared with torch.equal: eager 1 == eager 2 ==
      each replay, and every spec == the row's denominator (a moved arm's '@cph' alias vs the arm; controls: a second instance), or ==
      the spec a step names in its "eq" field ("eq": null = no equality check: an arm of another algorithm, FP64 instead); digests
Exit 1 on any non-identical pair, launch-log difference or preprocess budget miss."""
import collections
import copy
import difflib
import gzip
import hashlib
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests"), str(ROOT / "tools")]
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
CPH, PERS = "persistent_cph", "persistent"
RAH_CPH, RAH_PERS = 1 << 12, 1 << 31            # cph RAH40 (P40_ bit 12) -> persistent RAH40 (bit 31); bit 11 (RA) is common
ENVS = {"default": {}, "KDA_PKH=0": {"KDA_PKH": "0"}, "KDA_PKH_HYB=0": {"KDA_PKH_HYB": "0"}, "KDA_PKH_HYB=1": {"KDA_PKH_HYB": "1"},
        "KDA_BRULE=t0": {"KDA_BRULE": "t0"}, "KDA_BRULE=t0+KDA_PKH=0": {"KDA_BRULE": "t0", "KDA_PKH": "0"},
        "KDA_BRULE_MR=1": {"KDA_BRULE_MR": "1"}, "KDA_BRULE_MR=1+KDA_PKH=0": {"KDA_BRULE_MR": "1", "KDA_PKH": "0"}}
ENV_KEYS = ("KDA_BRULE", "KDA_BRULE_MR", "KDA_PKH", "KDA_PKH_HYB")
ROUTER_PER_ARM = 4         # batch-router rows per arm: the cheapest profile of each (H, h0 absent?) group, up to this many groups


def arms_mod():
    from kda_b200 import arms as AR
    return AR


def remap(a):
    """B: arm dict a (a persistent_cph route / pad arm) on the persistent generator"""
    AR = arms_mod()
    b = copy.deepcopy(a)
    assert AR.module_of(a) == CPH and a["world"] in ("route", "pad"), f"{a.get('name')}: not a persistent_cph route / pad arm"
    kn = b["knobs"]
    assert not int(kn.get("p41") or 0), f"{a.get('name')}: P41_ (CP-H) has no persistent encoding (U2b)"
    kn.pop("p41", None)
    p40 = int(kn.get("p40") or 0)
    if p40 & RAH_CPH:
        kn["p40"] = (p40 & ~RAH_CPH) | RAH_PERS
    kn["p42"] = 0
    b["module"] = PERS
    b["sg"] = False         # U3: no P44_ SG path (api._sg_arm): GDN inputs keep the v-1 host expansion, as on persistent_cph
    for k, v in (("ramp", 0), ("srv_cap", 0), ("si", False)):
        if b["hy"].get(k) is None:
            b["hy"][k] = v
    return b


def pair(key):
    """(A, B) of an arms.json key: A = '<key>@cph' if that alias exists (after U3), else the key itself (a persistent_cph arm)"""
    AR = arms_mod()
    A = AR.ARMS.get(key + "@cph") or AR.ARMS[key]
    return A, remap(A)


def candidates():
    """every key whose old entry is a persistent_cph route / pad arm (before U3: module persistent_cph; after: a '@cph' alias exists)"""
    AR = arms_mod()
    out = []
    for k, a in AR.ARMS.items():
        if k.endswith("@cph") or k.endswith("@persistent"):
            continue
        if (k + "@cph") in AR.ARMS or (AR.module_of(a) == CPH and a["world"] in ("route", "pad")):
            out.append(k)
    return sorted(out)


def base_key(spec):
    """the arms.json key a usage spec runs (plain keys and '<key>@cph'; pseudo-lever / lever specs '<key>|...' are other arms)"""
    if not isinstance(spec, str) or "|" in spec:
        return None
    return spec[:-4] if spec.endswith("@cph") else spec


def router_rows():
    """{spec: [(lens, H, h0)]}: what arms.route_batch returns under every env variant (B > 1 rows of routes_old.json, tests/ref/batch.json.gz,
    the PKH rounds and 3 000 seeded length profiles)"""
    AR = arms_mod()
    from pkh_rows import ROUNDS
    prof = [(list(c["lens"]), c["H"], c["h0"]) for c in AR.ROUTES_OLD if len(c["lens"]) > 1]
    prof += [(list(r["lens"]), r["H"], r["h0"]) for r in json.load(gzip.open(ROOT / "tests/ref/batch.json.gz", "rt"))["rows"]
             if len(r["lens"]) > 1]
    prof += [(list(l), H, h0) for rnd in ROUNDS.values() for _, l, H, h0, _ in rnd if len(l) > 1]
    rng = random.Random(1205)
    for _ in range(3000):
        B = rng.choice([2, 3, 4, 5, 6, 8, 12, 16, 24, 32])
        lens = [64 * rng.randint(1, rng.choice([8, 32, 128])) for _ in range(B)]
        prof.append((lens, rng.choice([8, 16, 24, 32, 40, 48, 64, 96]), rng.choice(["random", "zero", "mixed", "absent"])))
    seen = collections.defaultdict(dict)
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    try:
        for env in ENVS.values():
            for k in ENV_KEYS:
                os.environ.pop(k, None)
            os.environ.update(env)
            for lens, H, h0 in prof:
                try:
                    s = AR.route_batch(lens, H, h0 != "absent")
                except KeyError:
                    s = None
                if s is None:
                    continue
                g = (H, h0 == "absent")
                cur = seen[s].get(g)
                if cur is None or sum(lens) < sum(cur[0]):
                    seen[s][g] = (lens, H, h0)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    return {s: [g[x] for x in sorted(g)][:ROUTER_PER_ARM] for s, g in seen.items()}


def sources():
    """[(src, lens, H, h0, spec)]: every place an arm is used"""
    AR = arms_mod()
    from pkh_rows import ROUNDS
    out = [("old", list(c["lens"]), c["H"], c["h0"], c["spec"]) for c in AR.ROUTES_OLD]
    out += [("routes", [c["T"]], c["H"], "random", c["spec"]) for c in AR.ROUTES]
    for f in ("ladders", "axes", "lk8", "ptx1", "phc", "pkh_twins"):
        p = ROOT / "bench" / f"{f}.json"
        if not p.exists():
            continue
        for r in json.loads(p.read_text())["rows"]:
            for s in [r.get("denominator")] + [s["spec"] for s in r["steps"]] + [r.get("ctrl")]:
                if s:
                    out.append((f"{f}:{r['row']}", list(r["lens"]), r["H"], r["h0"], s))
    for name, rnd in ROUNDS.items():
        for rid, lens, H, h0, arms in rnd:
            out += [(f"{name}:{rid}", list(lens), H, h0, s) for s in arms]
    for s, rows in router_rows().items():
        out += [("router", lens, H, h0, s) for lens, H, h0 in rows]
    for lens, H, s in (((2048,), 32, "route:rah_x5rnq1_w3"), ((2048,), 32, "route:x5rnq1_w3"), ((2048,), 32, "route:k8dhs"),
                       ((8192,), 16, "route:k8dhs"), ((8192,), 8, "route:k8dhs")):
        out.append(("e2e:precompile", list(lens), H, "random", s))             # e2e/precompile.py VERIFY_DIAG
    for s in ("route:rah_x5rnq1_w3", "route:x5rnq1_w3", "route:x5rn_w3", "route:k8dhs"):
        out.append(("e2e:hybrid_diag", [2048], 32, "zero", s))                  # e2e/hybrid_diag.py LADDER at its default T 2048 H 32, h0 0
    for lens, H in (([1000] * 8, 8), ([1000] * 8, 32), ([1300, 547, 2048], 64)):
        out.append(("unaligned", lens, H, "random", "route:k8bet"))             # arms.UNALIGNED (tests/unaligned.py, ptx1 int21mix)
    return out


def cells(keys=None):
    """[(lens, H, h0, key, [src...])] for the candidate keys (default: all), deduplicated by (lens, H, h0, key)"""
    keys = set(keys or candidates())
    d = collections.OrderedDict()
    for src, lens, H, h0, spec in sources():
        k = base_key(spec)
        if k not in keys:
            continue
        d.setdefault((tuple(lens), H, h0, k), []).append(src)
    return [(list(l), H, h0, k, s) for (l, H, h0, k), s in d.items()]


# ---------------------------------------------------------------------------------------------------------------- build (GPU, dry)
def build(stage, out):
    stage = pathlib.Path(stage).resolve()
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(stage))
    import launchlog as LL
    calls = []
    _wk = LL.wrap_kernel

    def wk(fn, module, kernel):                 # the kernel each CuTe call ran (cached kernels log no build event)
        w = _wk(fn, module, kernel)

        def w2(*a, **k):
            calls.append((module, kernel))
            return w(*a, **k)
        return w2
    LL.wrap_kernel = wk
    import builtins
    imp0 = builtins.__import__
    LL.install()
    import torch
    from kda_b200 import jit
    jit.spoof_b200()
    torch.cuda.set_stream(torch.cuda.Stream())
    jit.install_hook("precompile")              # (launchlog's hook wrapper: both forward modules imported, wrapped and hooked here)
    builtins.__import__ = imp0                  # launchlog's import hook scans sys.modules on EVERY import: ~10x slower CuTe compiles
    import inputs as IN
    import kda_b200
    AR = arms_mod()
    keys = OPT["--arms"].split(",") if "--arms" in OPT else None
    cl = cells(keys)
    if "--shard" in OPT:                        # by key (a key's kernels compile in one process), balanced by cell count
        i, n = (int(x) for x in OPT["--shard"].split("/"))
        per = collections.Counter(c[3] for c in cl)
        lanes = [[0, set()] for _ in range(n)]
        for k, m in sorted(per.items(), key=lambda kv: (-kv[1], kv[0])):
            ln = min(lanes, key=lambda x: x[0])
            ln[0] += m
            ln[1].add(k)
        cl = [c for c in cl if c[3] in lanes[i][1]]
    # the B = 1 CP-H / pad cells raise a bare AssertionError as a 5090 process's first cells (tests/pkh_precompile.py): pad last
    cl.sort(key=lambda c: c[3].startswith("pad:"))
    res = []
    t0 = time.time()
    part = open(str(out) + ".part", "w")       # one JSON line per cell as it finishes (a timed-out shard keeps its cells)
    for lens, H, h0, key, src in cl:
        (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(lens, H, h0)
        rec = dict(lens=lens, H=H, h0=h0, key=key, src=src)
        A, B = pair(key)
        for side, a in (("A", A), ("B", B)):
            n0, l0, c0 = len(jit.CACHE_EV), len(LL.LOG), len(calls)
            err = None
            try:
                c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if h0 == "absent" else st0, spec=a, cu_seqlens=lens,
                                       h0=h0 != "absent")
                c()
                torch.cuda.synchronize()
            except Exception as ex:  # noqa: BLE001
                err = f"{type(ex).__name__}: {ex}"[:300]
            ev = jit.CACHE_EV[n0:]
            rec[side] = dict(module=AR.module_of(a), error=err, kernels=[list(x) for x in calls[c0:]],
                             built=[dict(module=e["module"], kernel=e["kernel"], hit=e["hit"], s=e.get("s")) for e in ev],
                             log=json.loads(json.dumps(LL.LOG[l0:], default=str)))
            c = None
        for F in jit.loaded_forks():
            AR.reset_row(F)
        torch.cuda.empty_cache()
        res.append(rec)
        part.write(json.dumps(rec, default=str) + "\n")
        part.flush()
        print(f"[{time.time() - t0:6.0f} s] {key:34s} H{H:<3d} {'+'.join(map(str, lens))[:40]:40s} {h0:6s} "
              f"A {len(rec['A']['kernels'])} k{' ERR ' + rec['A']['error'][:60] if rec['A']['error'] else ''} | "
              f"B {len(rec['B']['kernels'])} k{' ERR ' + rec['B']['error'][:60] if rec['B']['error'] else ''}", flush=True)
    import flashinfer.jit.cute_dsl_core as CDC
    import flashinfer.jit.env as JE
    pathlib.Path(out).write_text(json.dumps(dict(arch=CDC._get_compile_arch(), jit_dir=str(JE.FLASHINFER_JIT_DIR), cells=res), indent=0))
    print(f"XMOD BUILD {len(res)} cells -> {out} ({time.time() - t0:.0f} s)")
    return 0


# ---------------------------------------------------------------------------------------------------------------- compare (no GPU)
CUOBJ = os.environ.get("CUOBJDUMP", "/usr/local/cuda-13.0/bin/cuobjdump")


def _san(x):
    return re.sub(r"[^0-9a-zA-Z_]", "_", x)     # flashinfer's sanitize_symbol_name for our names (letters, digits, '_')


def find_obj(dirs, arch, module, kernel):
    for d in dirs:
        for p in (pathlib.Path(d) / f"{_san(module)}_{arch}_cute_dsl" / f"{_san(kernel)}.o",):
            if p.exists():
                return p
        hits = list(pathlib.Path(d).rglob(f"{_san(kernel)}.o"))
        hits = [h for h in hits if re.fullmatch(re.escape(_san(module)) + r"_sm\w*?_cute_dsl", h.parent.name)]
        if hits:
            return hits[0]
    return None


def sass_of(cubin):
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin)
        f.flush()
        txt = subprocess.run([CUOBJ, "-sass", f.name], capture_output=True, text=True, check=True).stdout
    ins = []
    for x in txt.splitlines():
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", x)
        if m:
            ins.append((int(m.group(1), 16), re.sub(r"\s+", " ", m.group(2))))
    return ins


def norm(ins):
    return [re.sub(r"0x[0-9a-f]+", "#", t) if t.startswith(("BRA", "CALL", "JMP", "@")) else t for _, t in ins]


def roles(ins):
    """the role of every instruction (tools/sass_gate.py's c17h rule: USETMAXREG .. the landing of its skip branch)"""
    ROLE = {"0x98": "compute", "0xa0": "compute", "0x60": "epilogue", "0x58": "epilogue", "0x18": "wg2", "0x20": "wg2", "0x30": "prep",
            "0x38": "prep(56)", "0xb8": "compute(184)", "0x90": "compute(144)", "0x68": "epilogue(104)", "0x50": "srv(80)",
            "0x48": "prep72"}
    lines = [t for _, t in ins]
    role_at, cur, end = ["pre"] * len(lines), "pre", None
    for i, x in enumerate(lines):
        m = re.search(r"USETMAXREG\.\S+\s+(?:UP\d+, )?(0x[0-9a-f]+)", x)
        if m:
            cur = ROLE.get(m.group(1), m.group(1))
            end = None
            for j in range(i - 1, max(i - 4, -1), -1):
                mb = re.match(r"\s*BRA\.U\s+!?UP\d+,\s+(0x[0-9a-f]+)", lines[j])
                if mb:
                    end = int(mb.group(1), 16) // 16
                    break
        if end is not None and i >= end:
            cur, end = "pre", None
        role_at[i] = cur
    return role_at


def spills(ins, role_at):
    pre, out = set(), {}
    for i, (_, x) in enumerate(ins):
        mm = re.search(r"\b(STL|LDL)(?:\.\S+)?\s+(?:R\d+, )?\[(R1(?:\+0x[0-9a-f]+)?)\]", x)
        if not mm:
            continue
        op, slot, role = mm.group(1), mm.group(2), role_at[i]
        if role == "pre":
            if op == "STL":
                pre.add(slot)
            continue
        r = out.setdefault(role, dict(stl=0, ldl_pre=0, ldl_own=0))
        if op == "STL":
            r["stl"] += 1
        elif slot in pre:
            r["ldl_pre"] += 1
        else:
            r["ldl_own"] += 1
    return out


def opclass(t):
    return (t.split()[0] if not t.startswith("@") else t.split()[1]).split(".")[0]


def kdiff(pa, pb, tag, diffs):
    """kernel pair: byte identity, else the SASS characterisation"""
    import elfx
    ca, cb = elfx.cubins(pa.read_bytes()), elfx.cubins(pb.read_bytes())
    sa, sb = [hashlib.sha256(x).hexdigest() for x in ca], [hashlib.sha256(x).hexdigest() for x in cb]
    if sa == sb and sa:
        return dict(same_bytes=True, n_cubins=len(sa))
    ia, ib = sass_of(ca[0]), sass_of(cb[0])
    na, nb = norm(ia), norm(ib)
    rec = dict(same_bytes=False, same_norm_sass=na == nb, n=(len(ia), len(ib)), n_cubins=(len(sa), len(sb)))
    if na != nb:
        ra, rb = roles(ia), roles(ib)
        first = next((i for i, (x, y) in enumerate(zip(na, nb)) if x != y), min(len(na), len(nb)))
        d = list(difflib.unified_diff(na, nb, lineterm="", n=2))
        ka = collections.Counter(opclass(t) for t in na)
        kb = collections.Counter(opclass(t) for t in nb)
        rec.update(first_diff=dict(index=first, role_A=ra[first] if first < len(ra) else None, role_B=rb[first] if first < len(rb) else None,
                                   A=na[first] if first < len(na) else None, B=nb[first] if first < len(nb) else None),
                   hunks=sum(1 for x in d if x.startswith("@@")),
                   op_delta={o: kb[o] - ka[o] for o in sorted(set(ka) | set(kb)) if ka[o] != kb[o]},
                   stl=(sum("STL" in t for t in na), sum("STL" in t for t in nb)), ldl=(sum("LDL" in t for t in na), sum("LDL" in t for t in nb)),
                   spills=(spills(ia, ra), spills(ib, rb)),
                   roles_changed=sorted({ra[i] for i, (x, y) in enumerate(zip(na, nb)) if x != y and i < len(ra)}))
        if diffs is not None:
            pathlib.Path(diffs).mkdir(parents=True, exist_ok=True)
            (pathlib.Path(diffs) / f"{_san(tag)}.diff").write_text("\n".join(d) + "\n")
    return rec


def norm_log(L, side):
    """tests/compare.py's norm + U3: hy srv_cap / si / ramp None -> 0 / False / 0 (cph has no such host options); A's cph RAH bit read as
    persistent's; module / kernel names dropped"""
    import compare as CMP
    out = []
    for x in L:
        x = CMP.norm(x)
        if x["kind"] == "fwd":
            x["hy"] = dict(x["hy"])
            for k, v in (("srv_cap", 0), ("si", False), ("ramp", 0)):
                if x["hy"].get(k) is None:
                    x["hy"][k] = v
            kn = dict(x["knobs"])
            if side == "A" and int(kn.get("p40") or 0) & RAH_CPH:
                kn["p40"] = (int(kn["p40"]) & ~RAH_CPH) | RAH_PERS
            x["knobs"] = kn
        x.pop("module", None)
        out.append(x)
    return out


def cmp(maps, stages, report):
    AR = arms_mod()
    diffs = OPT.get("--diffs")
    cl, arch, dirs = [], None, []
    for m in maps.split(","):
        if m.endswith(".part"):                 # a shard that did not finish: its finished cells
            cl += [json.loads(x) for x in pathlib.Path(m).read_text().splitlines() if x.strip()]
            arch = arch or "sm100a"
            continue
        d = json.loads(pathlib.Path(m).read_text())
        cl += d["cells"]
        arch = d["arch"]
    for s in stages.split(","):
        s = pathlib.Path(s)
        if s.suffix == ".tgz" or s.name.endswith(".tgz"):
            td = tempfile.mkdtemp(prefix="xmod_")
            subprocess.run(["tar", "-xzf", str(s), "-C", td], check=True)
            dirs.append(td)
        else:
            dirs.append(str(s))
    per_key = collections.OrderedDict()
    kcache = {}
    rows = []
    bad = 0
    for c in cl:
        key, A, B = c["key"], c["A"], c["B"]
        r = dict(key=key, H=c["H"], lens=c["lens"], h0=c["h0"], src=c["src"][:4], err_A=A["error"], err_B=B["error"],
                 kernels=(len(A["kernels"]), len(B["kernels"])))
        kp = []
        if A["error"] or B["error"]:
            r["verdict"] = "ERROR" if (A["error"] is None) != (B["error"] is None) or A["error"] != B["error"] else "SAME_ERROR"
        elif len(A["kernels"]) != len(B["kernels"]):
            r["verdict"] = "KERNEL_COUNT"
        else:
            for (ma, ka), (mb, kb) in zip(A["kernels"], B["kernels"]):
                kk = (ma, ka, mb, kb)
                if kk not in kcache:
                    pa, pb = find_obj(dirs, arch, ma, ka), find_obj(dirs, arch, mb, kb)
                    if pa is None or pb is None:
                        kcache[kk] = dict(missing=[x for x, p in ((f"{ma}/{ka}", pa), (f"{mb}/{kb}", pb)) if p is None])
                    else:
                        kcache[kk] = kdiff(pa, pb, f"{key}_H{c['H']}_{ka[-8:]}", diffs)
                    kcache[kk].update(A=f"{ma}/{ka}", B=f"{mb}/{kb}", modules=(ma, mb))
                kp.append(kcache[kk])
            same_k = all(x.get("same_bytes") for x in kp)
            la, lb = norm_log(A["log"], "A"), norm_log(B["log"], "B")
            same_l = la == lb
            r.update(kernel_pairs=[{k: v for k, v in x.items() if k in ("A", "B", "same_bytes", "same_norm_sass", "n", "missing")} for x in kp],
                     same_cubins=same_k, same_log=same_l, n_log=(len(la), len(lb)))
            if not same_l:
                i = next((j for j, (x, y) in enumerate(zip(la, lb)) if x != y), min(len(la), len(lb)))
                if i < min(len(la), len(lb)):
                    x, y = la[i], lb[i]
                    r["log_diff"] = dict(index=i, kind=(x.get("kind"), y.get("kind")),
                                         fields={k: [json.dumps(x.get(k), default=str)[:300], json.dumps(y.get(k), default=str)[:300]]
                                                 for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)})
                else:
                    r["log_diff"] = dict(index=i, note=f"lengths {len(la)} / {len(lb)}")
            r["verdict"] = "IDENTICAL" if same_k and same_l else "DIFFERENT"
            if not kp:
                r["verdict"] += "_NOKERNEL"
        rows.append(r)
        pk = per_key.setdefault(key, collections.Counter())
        pk[r["verdict"]] += 1
    # arms.json consistency: '<key>' == remap('<key>@cph') where the alias exists
    cons = {}
    for key in per_key:
        if (key + "@cph") in AR.ARMS:
            want, got = remap(AR.ARMS[key + "@cph"]), AR.ARMS[key]
            cons[key] = all((want["knobs"] == got["knobs"], want["hy"] == got["hy"], AR.module_of(want) == AR.module_of(got),
                             {k: v for k, v in want.items() if k not in ("knobs", "hy", "module")} ==
                             {k: v for k, v in got.items() if k not in ("knobs", "hy", "module")}))
    verdict = {}
    for key, cnt in per_key.items():
        okv = set(cnt) <= {"IDENTICAL", "IDENTICAL_NOKERNEL", "SAME_ERROR"} and cnt.get("IDENTICAL", 0) > 0
        verdict[key] = dict(identical=okv and cons.get(key, True), cells=dict(cnt), arms_json_consistent=cons.get(key))
        bad += not verdict[key]["identical"]
    kern = [dict(v, key=k) for k, v in kcache.items()]
    summ = dict(n_cells=len(rows), n_kernel_pairs=len(kcache), kernel_pairs_byte_identical=sum(1 for v in kcache.values() if v.get("same_bytes")),
                per_key=verdict)
    pathlib.Path(report).write_text(json.dumps(dict(summary=summ, kernels=[{k: (list(v) if isinstance(v, tuple) else v) for k, v in x.items()
                                                                            if k != "key"} for x in kern], cells=rows), indent=1, default=str))
    for key, v in verdict.items():
        print(f"{key:36s} {'IDENTICAL' if v['identical'] else 'NOT IDENTICAL'}  cells {v['cells']}"
              + (f"  arms.json {'==' if v['arms_json_consistent'] else '!='} remap(@cph)" if v["arms_json_consistent"] is not None else ""))
    for x in kern:
        if not x.get("same_bytes"):
            print(f"  KERNEL {x['A']} vs {x['B']}: " + json.dumps({k: x.get(k) for k in ("missing", "same_norm_sass", "n", "first_diff", "op_delta",
                                                                                        "stl", "ldl", "roles_changed") if k in x}, default=str)[:900])
    for r in rows:
        if r["verdict"] not in ("IDENTICAL", "SAME_ERROR"):
            print(f"  CELL {r['key']} H{r['H']} {r['lens'][:6]} {r['h0']}: {r['verdict']} " + json.dumps({k: r.get(k) for k in
                  ("err_A", "err_B", "kernels", "same_cubins", "same_log", "log_diff") if r.get(k) is not None}, default=str)[:900])
    print(f"XMOD {sum(v['identical'] for v in verdict.values())}/{len(verdict)} arms identical; {summ['kernel_pairs_byte_identical']}/"
          f"{summ['n_kernel_pairs']} kernel pairs byte-identical; {len(rows)} cells -> {report}")
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------------------------- DSL preprocess
PP = r'''
import sys, time, ast, importlib.util, resource
sys.path.insert(0, sys.argv[2])
from kda_b200 import jit
jit.install()
t0 = time.time()
sp = importlib.util.spec_from_file_location("kmod", sys.argv[1]); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
t_imp = time.time() - t0
from cutlass.base_dsl.ast_preprocessor import DSLPreprocessor
f = K._pkd
orig = f
for attr in ("_func", "fn", "func", "__wrapped__", "_original_func"):
    if hasattr(f, attr):
        orig = getattr(f, attr)
pp = DSLPreprocessor("cutlass")
t = time.time()
with pp.get_session() as s:
    tree = s.transform(orig, dict(orig.__globals__))
    t1 = time.time() - t
n = sum(1 for _ in ast.walk(tree))
print(f"PP {t_imp:.2f} {t1:.2f} {n} {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f}", flush=True)
'''


def pp(budget=6.0):
    py = os.environ.get("XMOD_PY", sys.executable)
    bad = 0
    for mod in (PERS, CPH):
        k = ROOT / "kda_b200" / mod / "kernel.py"
        r = subprocess.run([py, "-c", PP, str(k), str(ROOT)], capture_output=True, text=True)
        m = re.search(r"^PP (\S+) (\S+) (\d+) (\S+)$", r.stdout, re.M)
        if not m:
            print(f"PP {mod}: FAILED {r.stderr[-600:]}")
            bad += 1
            continue
        ti, tp, n, rss = float(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))
        ok = tp <= budget
        bad += not ok
        print(f"PP {mod:15s} kernel.py sha {hashlib.sha256(k.read_bytes()).hexdigest()[:12]}: import {ti:.1f} s, preprocess {tp:.1f} s "
              f"(budget {budget:.1f} s) {'OK' if ok else 'OVER'}, transformed AST {n} nodes, maxrss {rss:.2f} GB")
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------------------------- bitwise (B200)
def digest(o, s):
    h = hashlib.sha256()
    for x in (o, s):
        h.update(x.detach().contiguous().view(-1).view(__import__("torch").uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def bitwise(rows_path, out):
    import torch
    from kda_b200 import jit
    jit.install_hook("run")
    for tg in (OPT.get("--cache") or "").split(","):
        if tg:
            print("cache", json.dumps(jit.cache_install(tg))[:400], flush=True)
    import inputs as IN
    import kda_b200
    import specs as S
    AR = arms_mod()
    rows = json.loads(pathlib.Path(rows_path).read_text())["rows"]
    want = set(OPT["--rows"].split(",")) if "--rows" in OPT else None
    stream = torch.cuda.Stream()
    res, bad = [], 0
    for r in rows:
        if want and r["row"] not in want:
            continue
        specs = []
        eq = {s["spec"]: s.get("eq", r["denominator"]) for s in r["steps"]}      # the spec each step must equal (None: no check)
        eq[r["denominator"]] = eq[r["ctrl"]] = r["denominator"]
        for s in [r["denominator"]] + [s["spec"] for s in r["steps"]] + [r["ctrl"]]:
            if s not in specs:
                specs.append(s)
        (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(r["lens"], r["H"], r["h0"])
        got = {}
        for spec in specs:
            rec = dict(spec=spec, module=AR.module_of(AR.arm(S.resolve(spec))))
            try:
                with torch.cuda.stream(stream):
                    c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if r["h0"] == "absent" else st0, spec=S.resolve(spec),
                                           cu_seqlens=r["lens"], h0=r["h0"] != "absent")
                    outs = []
                    for _ in range(2):
                        c()
                        torch.cuda.synchronize()
                        st = c.st if c.st is not None else c.fin_box[0]
                        outs.append((c.out.clone(), st.clone()))
                    gph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gph, stream=stream):
                        c()
                    reps = []
                    for _ in range(3):
                        gph.replay()
                        torch.cuda.synchronize()
                        st = c.st if c.st is not None else c.fin_box[0]
                        reps.append((c.out.clone(), st.clone()))
                e0 = outs[0]
                rec.update(eager_stable=all(torch.equal(a, b) for x in outs[1:] for a, b in zip(x, e0)),
                           graph_eq_eager=all(torch.equal(a, b) for x in reps for a, b in zip(x, e0)), digest=digest(*e0), error=None)
                got[spec] = e0
                del gph, c
            except Exception as ex:  # noqa: BLE001
                rec.update(error=f"{type(ex).__name__}: {ex}"[:300])
            res.append(dict(rec, row=r["row"]))
            for F in jit.loaded_forks():
                AR.reset_row(F)
        den = got.get(r["denominator"])
        for x in res:
            if x["row"] != r["row"]:
                continue
            tgt = eq.get(x["spec"], r["denominator"])
            ref = got.get(tgt) if tgt is not None else None
            x["eq_to"] = tgt
            x["eq_den"] = None if tgt is None else (ref is not None and x["spec"] in got and
                                                    all(torch.equal(a, b) for a, b in zip(got[x["spec"]], ref)))
            ok = x["error"] is None and x["eager_stable"] and x["graph_eq_eager"] and x["eq_den"] is not False
            bad += not ok
            print(f"{r['row']:18s} {x['spec']:44s} {x['module']:15s} " + (f"ERROR {x['error']}" if x["error"] else
                  f"eager x2 {'==' if x['eager_stable'] else '!='} | graph x3 {'==' if x['graph_eq_eager'] else '!='} eager | "
                  + ("no eq (FP64 row)" if tgt is None else f"{'==' if x['eq_den'] else '!='} {'den ' if tgt == r['denominator'] else ''}{tgt}")
                  + f" | {x['digest']}"), flush=True)
        torch.cuda.empty_cache()
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    print(f"XMOD BITWISE {len(res) - bad}/{len(res)} arm calls bitwise (eager stable, graph == eager, == denominator / eq) -> {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = ARGS[0]
    if cmd == "build":
        sys.exit(build(ARGS[1], ARGS[2]))
    if cmd == "cmp":
        sys.exit(cmp(ARGS[1], ARGS[2], ARGS[3]))
    if cmd == "pp":
        sys.exit(pp(float(ARGS[1]) if len(ARGS) > 1 else 6.0))
    if cmd == "bitwise":
        sys.exit(bitwise(ARGS[1], ARGS[2]))
    if cmd == "cells":
        keys = OPT["--arms"].split(",") if "--arms" in OPT else None
        cl = cells(keys)
        for lens, H, h0, k, src in cl:
            print(f"{k:34s} H{H:<3d} {'+'.join(map(str, lens))[:48]:48s} {h0:6s} {','.join(src[:3])}")
        per = collections.Counter(c[3] for c in cl)
        print(f"XMOD CELLS {len(cl)} cells, {len(per)} arms: " + ", ".join(f"{k} {n}" for k, n in sorted(per.items())))
        sys.exit(0)
    raise SystemExit(__doc__)
