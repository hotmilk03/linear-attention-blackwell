"""U2a gate (c), dry mode (any CUDA GPU, spoofed B200; CuTe kernels are not run): the persistent PKH twins
route:pkh<m>_x5mnq1_w2@persistent against the persistent_cph arms route:pkh<m>_x5mnq1_w2 on every row of the PKH rounds (after U3:
the routed key route:pkh<m>_x5mnq1_w2, now on persistent, against its '@cph' alias)
(tests/pkh_rows.py pkh1 / pkh2 / pkh3) x m 32 / 40 / 48 / 56 / 64, same inputs, one eager call each:
  1. what _pkh32_sched returned (wrapped in both modules): plan tensors soff / schain / spt0 / sptn / ssrc / sdst (contents), grid,
     the workspace buffer's shape, p31 / p32 (0 / 0 = the k8 fallback);
  2. the workspace words the call wrote: the int64 DUMP base table [:npc], the int32 header (HDR_OFF / 4 .. + HDR_W), the counter block;
  3. HY['routed'] / HY['meta'] of the arm's key;
  4. the launch log (tests/launchlog.py): fwd calls (knobs on the common words -- cph's p41 / persistent's p42-p44 must be 0 --, HY
     except srv_cap / si / ramp (persistent-only host options: listed, not compared), argument metadata incl. integer-tensor
     contents), CuTe kernel calls (argument metadata; the kernel / module names differ by construction);
  5. once per row (m = the row's first PKH arm, else 48): a CUDA graph of each call captured after the eager call and replayed.
  CUTE_DSL_ARCH=sm_100a python tests/pkh_twins.py [out.json]      exit 1 on any difference"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests")]
import launchlog as LL  # noqa: E402
LL.install()
import torch  # noqa: E402
from kda_b200 import jit, arms as AR  # noqa: E402
jit.spoof_b200()
STREAM = torch.cuda.Stream()
torch.cuda.set_stream(STREAM)      # the call objects' workspaces bind to it; graphs are captured on it too
jit.install_hook("check")
import inputs as IN  # noqa: E402
import kda_b200  # noqa: E402
from kda_b200.persistent import forward as FP, hyplan32 as HP  # noqa: E402
from kda_b200.persistent_cph import forward as FC  # noqa: E402
from pkh_rows import ROUNDS  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else None
MS = (32, 40, 48, 56, 64)
SEEN = {}
HY3 = {}            # module -> the HY (srv_cap, si, ramp) seen at its fwd calls (not compared: cph has no such options)
DIFFS = {}          # the first differing launch log / graph log pair (written to <out>.diffs.json)


def wrap(F, tag):
    f = F._pkh32_sched

    def w(*a, **k):
        r = f(*a, **k)
        SEEN[tag] = r
        return r
    F._pkh32_sched = w


wrap(FP, "persistent")
wrap(FC, "persistent_cph")


def snap(F, tag, key):
    r = SEEN.pop(tag, None)
    if r is None:
        return dict(called=False)
    soff, schain, spt0, sptn, ssrc, sdst, grid, buf, p31, p32 = r
    d = dict(called=True, plan=[t.tolist() for t in (soff, schain, spt0, sptn, ssrc, sdst)], grid=int(grid), p31=int(p31), p32=int(p32),
             buf=list(buf.shape), routed=F.HY["routed"].get(key))
    if int(p31):
        ent = F.HY["last"]
        w32, w64 = buf.view(-1).view(torch.int32), buf.view(-1).view(torch.int64)
        hw = HP.HDR_OFF // 4
        d.update(bases=w64[:ent["npc"]].tolist(), hdr=w32[hw:hw + HP.HDR_W].tolist(),
                 cnt=bool((w32[ent["lay"]["cnt"] // 4:ent["lay"]["ring"] // 4] == 0).all()), lay=ent["lay"],
                 meta=json.loads(json.dumps(F.HY["meta"].get(key), default=str)))
    return d


def norm_log(L, mod):
    """launch-log entries of one call, module-neutral"""
    own = {"persistent": ("p42", "p43", "p44"), "persistent_cph": ("p41",)}[mod]
    out, bad = [], []
    for e in L:
        if e["kind"] == "fwd":
            kn = dict(e["knobs"])
            for w_ in own:
                if kn.pop(w_, 0):
                    bad.append(f"{mod} {w_} = {e['knobs'][w_]}")
            hy = {k: v for k, v in e["hy"].items() if k not in ("srv_cap", "si", "ramp")}
            out.append(dict(kind="fwd", fn=e["fn"], knobs=kn, hy=hy, args=e["args"], kw=e["kw"]))
            HY3.setdefault(mod, set()).add(tuple(e["hy"].get(k) for k in ("srv_cap", "si", "ramp")))     # info: cph never sets them
        elif e["kind"] in ("cute", "cute_cap"):
            out.append(dict(kind=e["kind"], args=e["args"], kw=e.get("kw")))
        else:
            out.append(e)
    return out, bad


def call(spec, lens, H, h0, inp, st0, graph):
    a = AR.arm(spec)
    F = FP if AR.module_of(a) == "persistent" else FC
    SEEN.clear()
    n0 = len(LL.LOG)
    err = None
    try:
        q, k, v, g, beta, A_log, dt, cu = inp
        c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if h0 == "absent" else st0, spec=spec, cu_seqlens=lens, h0=h0 != "absent")
        c()
        torch.cuda.synchronize()
        s = snap(F, AR.module_of(a), a["hy"]["key"])
        L, bad = norm_log(LL.LOG[n0:], AR.module_of(a))
        gr = None
        if graph:
            gph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gph, stream=STREAM):
                c()
            gph.replay()
            torch.cuda.synchronize()
            gr = norm_log(LL.LOG[n0 + len(L):], AR.module_of(a))[0]
    except Exception as ex:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        err = f"{type(ex).__name__}: {ex}"[:300]
        s, L, bad, gr = {}, [], [], None
    for F_ in (FP, FC):
        AR.reset_row(F_)
    return dict(err=err, sched=s, log=L, bad=bad, graph=gr)


res, nbad, npair = [], 0, 0
for rnd, rows in ROUNDS.items():
    for rid, lens, H, h0, arms in rows:
        pk = [int(s[len("route:pkh"):].split("_")[0]) for s in arms if s.startswith("route:pkh")]
        gm = pk[0] if pk else 48
        (inp, st0) = IN.make_batch(lens, H, h0)
        for m in MS:
            key = f"route:pkh{m}_x5mnq1_w2"
            c_spec = key + "@cph" if (key + "@cph") in AR.ARMS else key                  # U3: the old cph arm is the '@cph' alias
            p_spec = key if AR.module_of(AR.arm(key)) == "persistent" else key + "@persistent"   # U3: the routed key itself
            r_c = call(c_spec, lens, H, h0, inp, st0, m == gm)
            r_p = call(p_spec, lens, H, h0, inp, st0, m == gm)
            npair += 1
            why = []
            if r_c["err"] or r_p["err"]:
                why.append(f"error cph {r_c['err']} / persistent {r_p['err']}")
            for part in ("sched", "log", "graph"):
                if r_c[part] != r_p[part]:
                    if part == "sched":
                        ks = sorted(k for k in set(r_c["sched"]) | set(r_p["sched"]) if r_c["sched"].get(k) != r_p["sched"].get(k))
                        why.append(f"sched differs in {ks}")
                    else:
                        A, B = r_c[part] or [], r_p[part] or []
                        fd = sorted({f"{i}:{x.get('kind')}.{k}" for i, (x, y) in enumerate(zip(A, B)) for k in set(x) | set(y)
                                     if x.get(k) != y.get(k)})
                        why.append(f"{part} differs ({len(A)} / {len(B)} entries; fields {fd[:8]})")
                        DIFFS.setdefault(part, (A, B))
            if r_c["bad"] or r_p["bad"]:
                why.append(f"own knob words set: {r_c['bad'] + r_p['bad']}")
            s = r_p["sched"]
            routed = bool(s.get("p31"))
            nbad += bool(why)
            line = (f"{rnd:5s} {rid:14s} H{H:<3d} B{len(lens):<3d} m{m:<3d} {'PKH' if routed else 'k8 ':3s} "
                    f"grid {s.get('grid')} npc {len((s.get('bases') or []))} cute {sum(1 for e in r_p['log'] if e['kind'] == 'cute')} "
                    f"graph {'yes' if r_p['graph'] is not None else '-'}: {'SAME' if not why else 'DIFF ' + '; '.join(why)}")
            if not routed and s.get("routed"):
                line += f"  [{(s['routed'] or {}).get('why')}]"
            print(line, flush=True)
            res.append(dict(round=rnd, row=rid, H=H, B=len(lens), m=m, routed=routed, same=not why, why=why))
if OUT:
    pathlib.Path(OUT).write_text(json.dumps(res, indent=1))
    pathlib.Path(OUT + ".diffs.json").write_text(json.dumps(DIFFS, indent=1, default=str))
nr = sum(r["routed"] for r in res)
print(f"HY (srv_cap, si, ramp) at the fwd calls (not compared): {dict((k, sorted(map(str, v))) for k, v in HY3.items())}")
print(f"PKH TWINS {npair - nbad}/{npair} pairs identical ({nr} routed PKH, {npair - nr} k8 fallback); {'PASS' if not nbad else 'FAIL'}")
sys.exit(1 if nbad else 0)
