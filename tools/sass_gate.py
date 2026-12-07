"""lk8 SASS gate on a precompiled stage (no GPU kernel runs; check-mode hook maps each spec of a rows file to its kernel keys):
  per kernel: SASS instructions, STL / LDL, per-role spills (c17h rule: a role body is USETMAXREG .. the landing of its skip branch;
  real = every STL in a role + every LDL of a slot the role itself stores; prologue reloads = LDL of slots the dispatch stored),
  and for each step with levers.pair: the normalised SASS (opcodes + operands, no addresses / encodings / symbol names) of the
  persistent kernel vs its pair's kernel.
  python tools/sass_gate.py <repo> <stage> <rows.json> <out.json>   (CUOBJDUMP=<path> overrides cuobjdump)
Origin: the lk8 build gate (12-05); basis for the cross-module test tests/xmod.py (ksc/plan/unify/UNIFY_PLAN.md U5)."""
import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

repo, stage, rows_path, outp = (pathlib.Path(x) for x in sys.argv[1:5])
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(stage))
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "bench"))
sys.path.insert(0, str(repo / "tools"))
import torch  # noqa: E402
from kda_b200 import jit  # noqa: E402
import elfx  # noqa: E402

CUOBJ = os.environ.get("CUOBJDUMP", "/usr/local/cuda-13.0/bin/cuobjdump")
ROLE = {"0x98": "compute", "0xa0": "compute", "0x60": "epilogue", "0x58": "epilogue", "0x18": "wg2", "0x20": "wg2", "0x30": "prep",
        "0x38": "prep(56)", "0xb8": "compute(184)", "0x90": "compute(144)", "0x68": "epilogue(104)", "0x50": "srv(80)", "0x48": "prep72"}
CHAIN = ("compute", "epilogue", "wg2")

jit.install()
jit.spoof_b200()
torch.cuda.set_stream(torch.cuda.Stream())
jit.install_hook("check")
import inputs as IN  # noqa: E402
import kda_b200  # noqa: E402
import specs as S  # noqa: E402
from kda_b200 import arms as AR  # noqa: E402

rows = json.loads(rows_path.read_text())["rows"]
kern_of = {}
for r in rows:
    for spec in [r["denominator"]] + [s["spec"] for s in r["steps"]] + [r["ctrl"]]:
        if spec in kern_of:
            continue
        (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(r["lens"], r["H"], r["h0"])
        n0 = len(jit.CACHE_EV)
        try:
            kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if r["h0"] == "absent" else st0, spec=S.resolve(spec), cu_seqlens=r["lens"],
                               h0=r["h0"] != "absent")()
            torch.cuda.synchronize()
        except Exception as ex:  # noqa: BLE001
            print("ERROR", spec, ex)
        kern_of[spec] = [(e["module"], e["kernel"], e["hit"]) for e in jit.CACHE_EV[n0:]]
        for F in jit.loaded_forks():
            AR.reset_row(F)
import flashinfer.jit.env as JE  # noqa: E402
import flashinfer.jit.cute_dsl_core as CDC  # noqa: E402
arch = CDC._get_compile_arch()


def obj(module, kernel):
    d = JE.FLASHINFER_JIT_DIR / CDC.sanitize_symbol_name(f"{module}_{arch}_cute_dsl")
    return d / f"{kernel}.o"


def sass(module, kernel):
    """[(addr, text)] of the first kernel function of the first cubin"""
    cb = elfx.cubins(obj(module, kernel).read_bytes())
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cb[0])
        f.flush()
        out = subprocess.run([CUOBJ, "-sass", f.name], capture_output=True, text=True, check=True).stdout
    ins = []
    for x in out.splitlines():
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", x)
        if m:
            ins.append((int(m.group(1), 16), m.group(2)))
    return ins


def spills(ins):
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
    pre, out = set(), {}
    for i, x in enumerate(lines):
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
    real = {k: v["stl"] + v["ldl_own"] for k, v in out.items() if k.startswith(CHAIN)}
    return dict(roles=out, chain_real=real)


def norm(ins):
    return [re.sub(r"0x[0-9a-f]+", "#", t) if t.startswith(("BRA", "CALL", "JMP", "@")) else t for _, t in ins]


info = {}
for spec, ks in kern_of.items():
    for mod, kern, hit in ks:
        if (mod, kern) in info:
            continue
        ins = sass(mod, kern)
        ops = collections.Counter(t.split()[0] if not t.startswith("@") else t.split()[1] for _, t in ins)
        info[(mod, kern)] = dict(n=len(ins), stl=sum(v for o, v in ops.items() if o.startswith("STL")),
                                 ldl=sum(v for o, v in ops.items() if o.startswith("LDL")), sp=spills(ins), norm=norm(ins), hit=hit)
res = dict(specs={}, pairs=[])
for spec, ks in kern_of.items():
    res["specs"][spec] = [dict(module=m, kernel=k, hit=info[(m, k)]["hit"], n=info[(m, k)]["n"], stl=info[(m, k)]["stl"],
                               ldl=info[(m, k)]["ldl"], spills=info[(m, k)]["sp"]) for m, k, _ in ks]
    for m, k, _ in ks:
        i = info[(m, k)]
        print(f"{spec:52s} {m[-14:]:>14s}/{k[-8:]} hit {i['hit']!s:5s} sass {i['n']:6d} STL {i['stl']:3d} LDL {i['ldl']:3d} "
              f"chain_real {i['sp']['chain_real']} roles {i['sp']['roles']}")
for r in rows:
    for s in r["steps"]:
        p = s["levers"].get("pair")
        if not p or p not in kern_of or s["spec"] not in kern_of:
            continue
        a, b = kern_of[s["spec"]], kern_of[p]
        if len(a) != 1 or len(b) != 1:
            res["pairs"].append(dict(row=r["row"], spec=s["spec"], pair=p, note=f"kernels {len(a)} / {len(b)}"))
            continue
        x, y = info[a[0][:2]], info[b[0][:2]]
        same = x["norm"] == y["norm"]
        dif = None
        if not same:
            cx, cy = collections.Counter(t.split()[0] for t in x["norm"]), collections.Counter(t.split()[0] for t in y["norm"])
            dif = {o: cx[o] - cy[o] for o in set(cx) | set(cy) if cx[o] != cy[o]}
            dif = dict(sorted(dif.items(), key=lambda kv: -abs(kv[1]))[:16])
        res["pairs"].append(dict(row=r["row"], spec=s["spec"], pair=p, same_sass=same, n=(x["n"], y["n"]), stl=(x["stl"], y["stl"]),
                                 ldl=(x["ldl"], y["ldl"]), chain_real=(x["sp"]["chain_real"], y["sp"]["chain_real"]), op_delta=dif))
        print(f"PAIR {r['row']:16s} {s['spec']:46s} vs {p:40s} SASS {'IDENTICAL' if same else 'DIFFERENT'} n {x['n']}/{y['n']} "
              f"STL {x['stl']}/{y['stl']} LDL {x['ldl']}/{y['ldl']}" + (f" delta {dif}" if dif else ""))
outp.write_text(json.dumps(res, indent=1, default=str))
