"""U5 portability rules, the cheap checks (README.md 'Contributing'; ksc/plan/unify/UNIFY_PLAN.md section 3).  Pure python: no torch, no GPU,
a few seconds.  (Covered elsewhere: tests/test_u4_template.py -- kernel.py == gen/emit.py output; tests/test_router_arms.py -- every routed
name is an arms.json key and none runs on persistent_cph; tests/test_levers.py -- single-lever ladder steps == their arms.)
  1. knob words: every knob key of every arms.json arm is a KNOBS key of its generator's forward.py (persistent / persistent_cph by
     arms.module_of), and the P<n>_ words decoded in persistent/gen/*.tmpl are exactly persistent forward.KNOBS' p<n> (no knob the
     decoder ignores, no decoded word the host cannot set); info: decoded words not named in ksc/plan/KNOB_RESERVATIONS.md (when the
     shared plan dir is next to the repo; the words that predate the file are expected there)
  2. levers: every levers.json lever has a known kind; a bits lever names knob words of a generator that has them (plain p<n> keys:
     persistent's KNOBS; per-generator keys: a jit.GENERATORS name and that generator's KNOBS); every lever except the world changes is
     toggled by at least one step of a bench/*.json row file; every step of bench/ladders.json (the default ablation ladders) runs an
     arms.json key (the base key of a '<key>|...' spec) and names only levers.json levers (+ the ladder field 'generator')
  3. one generator, no pasted prep copies: no file under kda_b200/ except persistent/gen/* and the generated persistent/kernel.py shares
     more than DUP_MAX of prep_copy.tmpl's long code lines; the frozen persistent_cph/kernel.py may not share more than its 12-06 count
  python tests/test_portability.py        prints PASS / FAIL / INFO lines and 'PORTABILITY <ok>/<n>'; exit 1 on any failure"""
import ast
import glob
import json
import pathlib
import re
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
pkg = types.ModuleType("kda_b200")                 # kda_b200.arms / .jit without the package __init__ (which imports torch)
pkg.__path__ = [str(ROOT / "kda_b200")]
sys.modules["kda_b200"] = pkg
from kda_b200 import arms as AR, jit  # noqa: E402

DUP_MAX = 20                                       # long prep_copy.tmpl code lines another file may share (kernel.tmpl: 7 on 12-06)
CPH_FROZEN_DUP = 329                               # persistent_cph/kernel.py's share on 12-06 (frozen: may not grow)
WORLD_LEVERS = ("world",)
LADDER_FIELDS = ("generator",)
rows = []


def check(ok, what, info=""):
    rows.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + what + (f"  [{str(info)[:600]}]" if info != "" else ""), flush=True)


def knobs_of(path):
    """the keys of forward.py's KNOBS dict (the module-level literal + KNOBS["..."] = assignments), by AST"""
    keys = set()
    for n in ast.walk(ast.parse(pathlib.Path(path).read_text())):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id == "KNOBS" and isinstance(n.value, ast.Dict):
                    keys |= {k.value for k in n.value.keys if isinstance(k, ast.Constant)}
                if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "KNOBS"
                        and isinstance(t.slice, ast.Constant)):
                    keys.add(t.slice.value)
    return keys


def decoded_words(text):
    code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    return {f"p{m}" for m in re.findall(r"\bP(\d+)_\b", code)}


GEN = {name: ROOT / "kda_b200" / name for name in jit.GENERATORS}
KNOBS = {name: knobs_of(d / "forward.py") for name, d in GEN.items()}

# 1. knob words
bad = []
for k, a in AR.ARMS.items():
    m = AR.module_of(a)
    extra = sorted(set(a.get("knobs", {})) - KNOBS[m])
    if extra:
        bad.append(f"{k} ({m}): {extra}")
check(not bad, f"knob words: every arms.json knob key ({len(AR.ARMS)} arms) is a KNOBS key of its generator", bad[:6])
tmpl = "".join((GEN["persistent"] / "gen" / f).read_text() for f in ("kernel.tmpl", "prep_copy.tmpl"))
dec = decoded_words(tmpl)
kw = {k for k in KNOBS["persistent"] if re.fullmatch(r"p\d+", k)}
check(dec == kw, f"knob words: P<n>_ decoded in persistent/gen ({len(dec)}) == persistent forward.KNOBS p<n> ({len(kw)})",
      dict(decoded_not_in_knobs=sorted(dec - kw), knobs_not_decoded=sorted(kw - dec)))
cdec = decoded_words((GEN["persistent_cph"] / "kernel.py").read_text())
ckw = {k for k in KNOBS["persistent_cph"] if re.fullmatch(r"p\d+", k)}
check(ckw <= cdec, f"knob words: persistent_cph (frozen) forward.KNOBS p<n> ({len(ckw)}) are all decoded by its kernel.py",
      sorted(ckw - cdec))
res = next((p / "ksc" / "plan" / "KNOB_RESERVATIONS.md" for p in ROOT.parents if (p / "ksc" / "plan" / "KNOB_RESERVATIONS.md").exists()),
           None)
if res is None:
    print("INFO knob reservations: ksc/plan/KNOB_RESERVATIONS.md not found next to the repo (skipped)")
else:
    named = {f"p{m}" for m in re.findall(r"\bP(\d+)_", res.read_text())}
    print(f"INFO knob reservations ({res}): decoded words named there {sorted(dec & named, key=lambda x: int(x[1:]))}; not named "
          f"(predate the file, 12-05) {sorted(dec - named, key=lambda x: int(x[1:]))}")

# 2. levers
bad, kinds = [], {}
for name, lv in AR.LEVERS.items():
    kinds[name] = lv.get("kind")
    if lv.get("kind") not in ("bits", "value", "field", "world"):
        bad.append(f"{name}: kind {lv.get('kind')!r}")
        continue
    b = lv.get("bits")
    if lv["kind"] != "bits" or b is None:
        continue
    if all(re.fullmatch(r"p\d+", k) for k in b):
        miss = sorted(set(b) - KNOBS["persistent"])
        if miss:
            bad.append(f"{name}: words {miss} not in persistent KNOBS")
    else:
        for g, words in b.items():
            if g not in jit.GENERATORS:
                bad.append(f"{name}: generator {g!r} not in jit.GENERATORS")
            elif isinstance(words, dict):
                miss = sorted(set(words) - KNOBS[g])
                if miss:
                    bad.append(f"{name}: {g} words {miss} not in its KNOBS")
check(not bad, f"levers: {len(AR.LEVERS)} levers.json entries have a known kind and name existing knob words of existing generators",
      bad[:6])
used = {}
for f in sorted(glob.glob(str(ROOT / "bench" / "*.json"))):
    try:
        d = json.loads(pathlib.Path(f).read_text())
    except (ValueError, OSError):
        continue
    if not isinstance(d, dict) or not isinstance(d.get("rows"), list):
        continue
    for r in d["rows"]:
        for s in (r.get("steps") or []) if isinstance(r, dict) else []:
            if isinstance(s, dict):
                for k in (s.get("levers") or {}):
                    used.setdefault(k, set()).add(pathlib.Path(f).name)
nonworld = [n for n, k in kinds.items() if k not in WORLD_LEVERS]
untoggled = sorted(n for n in nonworld if n not in used)
check(not untoggled, f"levers: every non-world lever is toggled by a bench row step ({len(nonworld) - len(untoggled)} / {len(nonworld)})",
      untoggled)
bad = []
L = json.loads((ROOT / "bench" / "ladders.json").read_text())["rows"]
nsteps = 0
for r in L:
    for s in [dict(spec=r["denominator"]), dict(spec=r["ctrl"])] + r["steps"]:
        nsteps += 1
        base = s["spec"].split("|", 1)[0] if isinstance(s["spec"], str) else None
        if base not in AR.ARMS:
            bad.append(f"{r['row']}: {s['spec']} (no arms.json key {base})")
        unk = sorted(k for k in (s.get("levers") or {}) if k not in AR.LEVERS and k not in LADDER_FIELDS)
        if unk:
            bad.append(f"{r['row']}: {s['spec']} levers {unk}")
check(not bad, f"levers: bench/ladders.json ({len(L)} rows, {nsteps} specs incl. den / ctrl) runs arms.json keys and names known levers",
      bad[:6])

# 3. no pasted prep copies
body = [line.strip() for line in (GEN["persistent"] / "gen" / "prep_copy.tmpl").read_text().splitlines()]
sig = {line for line in body if len(line) >= 50 and not line.startswith("#")}
bad, shares = [], {}
for f in sorted((ROOT / "kda_b200").rglob("*")):
    if f.suffix not in (".py", ".tmpl") or not f.is_file():
        continue
    rel = f.relative_to(ROOT).as_posix()
    if rel in ("kda_b200/persistent/kernel.py", "kda_b200/persistent/gen/prep_copy.tmpl"):
        continue
    n = len(sig & {line.strip() for line in f.read_text(errors="ignore").splitlines()})
    if n:
        shares[rel] = n
    lim = CPH_FROZEN_DUP if rel == "kda_b200/persistent_cph/kernel.py" else DUP_MAX
    if n > lim:
        bad.append(f"{rel}: {n} > {lim}")
check(not bad, f"one generator: no file under kda_b200/ carries a pasted prep copy ({len(sig)} signature lines of prep_copy.tmpl)",
      dict(bad=bad, shares=shares))
ok = sum(rows)
print(f"PORTABILITY {ok}/{len(rows)} {'PASS' if ok == len(rows) else 'FAIL'}")
sys.exit(0 if ok == len(rows) else 1)
