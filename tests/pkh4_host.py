"""pkh4 host twin check, dry mode (any CUDA GPU, spoofed B200; CuTe kernels are not run): the PKH-RAH arms
route:pkh<m>_rahWTME_x5mnq1_w3 on the box rows (bench/pkh4a.json) + H24 / H32 rows x m 16..36, one eager call each, against what the
planner says they must be (as tests/pkh_twins.py does for the stage-1 twins):
  1. what _pkh32_sched returned: plan tensors soff / schain / spt0 / sptn / ssrc / sdst == hyplan32.build_packed(rah=True, D 3, J0 1,
     ramp 3, mask 31) of the call's chains, grid = SM count, p31 / p32 (routed: the arm's; else 0 / 0 = the k8 launch);
  2. the workspace words the call wrote: the int64 DUMP base table [:npc], the int32 header (H_PKN + j, H_U = the U ring, H_WARM ...) ==
     the plan's, the counter block zeroed, the buffer >= the layout (incl. the U ring);
  3. HY['meta'] (mode pkh, rah True, ramp 3, pkh_m, first_min) / HY['routed'];
  4. the compile arguments (_get_compiled): p32 79 (PKH), p40 RA | RAH, p37 = the arm's, has_split False when routed; p31 = p32 = p40 =
     p42 = 0 on the k8 fallback; the fwd launch log (knobs, HY ramp 3 / slots 3 / pkh_m) and the CuTe call's argument metadata == the
     unpacked route:rahWTME_x5mnq1_w3 call on the same row except the plan / workspace arguments;
  5. keys: every (row, m) and the row's PKH-WS / unpacked RA arms own distinct workspace buffers; a repeated m after another m reuses
     its entry and rewrites its header; once per row a CUDA graph is captured after the eager call (same plan tensors / buffer) and
     replayed;
  6. fallbacks: mask 15 (p31) and a first piece < 5 J0 ([64, 64, 4096] x H16, m 36) route to k8 with the reason, RA dropped.
  CUTE_DSL_ARCH=sm_100a python tests/pkh4_host.py [out.json]      exit 1 on any difference"""
import copy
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
torch.cuda.set_stream(STREAM)
jit.install_hook("check")
import inputs as IN  # noqa: E402
import kda_b200  # noqa: E402
from kda_b200.persistent import forward as FP, hyplan32 as HP  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else None
MS = (16, 20, 24, 28, 32, 36)
RA = "route:rahWTME_x5mnq1_w3"
P40 = 2147485696
SEEN, COMP = {}, []

_f = FP._pkh32_sched


def _w(*a, **k):
    r = _f(*a, **k)
    SEEN["r"] = r
    return r


FP._pkh32_sched = _w
_g = FP._get_compiled


def _gc(*a, **k):
    COMP.append({x: (int(k[x]) if x != "has_split" else bool(k[x])) for x in ("p31", "p32", "p37", "p40", "p42", "has_split") if x in k})
    return _g(*a, **k)


FP._get_compiled = _gc
box = json.loads((ROOT / "bench" / "pkh4a.json").read_text())["rows"]
ROWS = [(r["row"], r["lens"], r["H"], r["h0"]) for r in box if len(r["lens"]) > 1]
ROWS += [("a2:24", [12288, 2048, 1024, 1024], 24, "mixed"), ("cp16b:24", [12288, 2048, 1024, 512, 256, 256], 24, "mixed"),
         ("cp3:32", [6144, 1024, 1024], 32, "mixed")]


def float_args(L):
    """the CuTe calls' argument metadata without integer tensors (plan), the hybrid workspace (float32 [rows, 160]: its rows follow the
    layout) and plain ints (grid / sizes)"""
    out = []
    for e in L:
        if e["kind"] in ("cute", "cute_cap"):
            out.append([x for x in e["args"] if isinstance(x, dict) and not str(x.get("dt", "")).startswith(("int", "uint"))
                        and not (len(x.get("t") or []) == 2 and (x.get("t") or [0, 0])[1] == 160)])
    return out


def call(spec, lens, H, h0, inp, st0, graph=False):
    a = AR.arm(spec) if isinstance(spec, str) else spec
    SEEN.clear()
    COMP.clear()
    n0 = len(LL.LOG)
    q, k, v, g, beta, A_log, dt, cu = inp
    c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if h0 == "absent" else st0, spec=spec, cu_seqlens=lens, h0=h0 != "absent")
    c()
    torch.cuda.synchronize()
    r = SEEN.get("r")
    L = LL.LOG[n0:]
    d = dict(spec=spec if isinstance(spec, str) else a["name"], sched=r, comp=list(COMP), log=L, key=a["hy"]["key"],
             meta=copy.deepcopy(FP.HY["meta"].get(a["hy"]["key"])), routed=copy.deepcopy(FP.HY["routed"].get(a["hy"]["key"])),
             last=FP.HY.get("last"))
    if r is not None and int(r[8]):
        buf = r[7]
        ent = FP.HY["last"]
        w32, w64 = buf.view(-1).view(torch.int32), buf.view(-1).view(torch.int64)
        hw = HP.HDR_OFF // 4
        d.update(hdr=w32[hw:hw + HP.HDR_W].tolist(), bases=w64[:ent["npc"]].tolist(),
                 cnt0=bool((w32[ent["lay"]["cnt"] // 4:ent["lay"]["ring"] // 4] == 0).all()), buf_bytes=buf.numel() * 4,
                 buf_ptr=buf.data_ptr(), plan_ptr=r[0].data_ptr(), lay=ent["lay"])
    if graph and r is not None:
        SEEN.clear()
        n1 = len(LL.LOG)
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph, stream=STREAM):
            c()
        gph.replay()
        torch.cuda.synchronize()
        rg = SEEN.get("r")
        d["graph"] = dict(same_plan=rg is not None and rg[0].data_ptr() == r[0].data_ptr() and rg[7].data_ptr() == r[7].data_ptr()
                          and int(rg[8]) == int(r[8]) and int(rg[9]) == int(r[9]),
                          same_args=float_args(LL.LOG[n1:]) == float_args(L))
    return d


bad, res = [], []


def check(ok, msg):
    if not ok:
        bad.append(msg)
        if len(bad) <= 30:
            print("FAIL", msg, flush=True)
    return ok


for rid, lens, H, h0 in ROWS:
    AR.reset_row(FP)                              # no state from the previous row (HY routed uses setdefault)
    inp, st0 = IN.make_batch(lens, H, h0)
    nch = len(lens) * H
    ref = call(RA, lens, H, h0, inp, st0)
    ws = call("route:pkh32_x5mnq1_w2", lens, H, h0, inp, st0)
    bufs = {}
    gm = 24                                       # the graph-capture m of the row
    first = {}
    for m in MS:
        if m >= nch:
            continue
        spec = f"route:pkh{m}_rahWTME_x5mnq1_w3"
        d = call(spec, lens, H, h0, inp, st0, graph=(m == gm))
        tag = f"{rid} m{m}"
        ch = [lens[c_ // H] for c_ in range(nch)]
        want = H % 8 == 0 and HP.pkh_first_min([x // 32 for x in ch], m) >= 5 and 148 - m >= 16
        r = d["sched"]
        routed = r is not None and bool(int(r[8]))
        check(routed == want, f"{tag}: routed {routed}, planner says {want} ({d['routed']})")
        line = dict(row=rid, H=H, m=m, routed=routed)
        if routed:
            P = HP.build_packed(list(range(nch)), ch, 148, 31, m, "inst", 3, 1, 3, rah=True)
            plan_ok = [t.tolist() for t in r[:6]] == [P[k] for k in ("soff", "schain", "spt0", "sptn", "ssrc", "sdst")]
            check(plan_ok, f"{tag}: plan tensors != build_packed(rah=True)")
            check(int(r[6]) == 148 and int(r[8]) == 125 and int(r[9]) == 79, f"{tag}: grid / p31 / p32 {r[6]} / {r[8]} / {r[9]}")
            check(d["hdr"] == P["hdr"], f"{tag}: header words != plan "
                  f"{[(i, a_, b_) for i, (a_, b_) in enumerate(zip(d['hdr'], P['hdr'])) if a_ != b_][:5]}")
            check(d["hdr"][HP.H_U] == P["layout"]["u"] > 0 and all(d["hdr"][HP.H_PKN + j] == P["cta_total"][j] for j in range(P["nch"])),
                  f"{tag}: H_U / H_PKN")
            check(d["bases"] == P["bases"] and d["cnt0"], f"{tag}: DUMP bases / counters")
            check(d["buf_bytes"] >= P["layout"]["total"] and d["lay"] == P["layout"], f"{tag}: buffer {d['buf_bytes']} < layout "
                  f"{P['layout']['total']} or layout differs")
            mt = d["meta"] or {}
            check(mt.get("mode") == "pkh" and mt.get("rah") is True and mt.get("ramp") == 3 and mt.get("pkh_m") == m
                  and mt.get("first_min") == P["first_min"] and mt.get("wr") == 3 and mt.get("warm") == 1, f"{tag}: meta {mt}")
            cp = d["comp"][-1] if d["comp"] else {}
            check(cp.get("p32") == 79 and cp.get("p40") == P40 and cp.get("p37") == 4358147 and cp.get("p42") == 0
                  and cp.get("has_split") is False, f"{tag}: compile args {cp}")
            fw = [e for e in d["log"] if e["kind"] == "fwd"]
            # the launch log records a fixed HY subset (key / wr / ring / slots / groups / srv_cap / si / ramp / ph_*): pkh_m is checked in meta
            check(len(fw) == 1 and fw[0]["knobs"].get("p40") == P40 and fw[0]["knobs"].get("p32") == 79 and fw[0]["hy"].get("ramp") == 3
                  and fw[0]["hy"].get("slots") == 3 and fw[0]["hy"].get("key") == f"k_pkh{m}_rahWTME_x5mnq1_w3",
                  f"{tag}: fwd log {fw[0]['knobs'].get('p40') if fw else None} {fw[0]['hy'] if fw else None}")
            if (ref["meta"] or {}).get("mode") == "v2":          # the unpacked RA call routed (v2 hybrid): same inputs / outputs
                check(float_args(d["log"]) == float_args(ref["log"]) and len(float_args(d["log"])) == 1,
                      f"{tag}: CuTe float argument metadata != the unpacked RA call's")
                line["args_eq_ra"] = True
            bufs[m] = d["buf_ptr"]
            first.setdefault(m, d["buf_ptr"])
            line.update(npc=P["npc"], ppc=P["ppc"], first_min=P["first_min"], u=P["layout"]["u"], total=P["layout"]["total"],
                        makespan=P["makespan"], nsrv=P["nsrv"])
            if "graph" in d:
                check(d["graph"]["same_plan"] and d["graph"]["same_args"], f"{tag}: graph capture {d['graph']}")
                line["graph"] = d["graph"]
        else:
            cp = d["comp"][-1] if d["comp"] else {}
            check(all(cp.get(x) == 0 for x in ("p31", "p32", "p40", "p42")), f"{tag}: fallback compile args {cp}")
        res.append(line)
        print(json.dumps(line), flush=True)
    # keys: distinct buffers per m and per arm; a repeated m reuses its entry and rewrites its header
    others = [x["buf_ptr"] for x in (ref, ws) if "buf_ptr" in x]
    check(len(set(bufs.values())) == len(bufs) and not (set(bufs.values()) & set(others)),
          f"{rid}: workspace buffers shared across m / arms ({bufs}, others {others})")
    if 24 in bufs and 28 in bufs:
        d = call("route:pkh24_rahWTME_x5mnq1_w3", lens, H, h0, inp, st0)
        P = HP.build_packed(list(range(nch)), [lens[c_ // H] for c_ in range(nch)], 148, 31, 24, "inst", 3, 1, 3, rah=True)
        check(d.get("buf_ptr") == first[24] and d.get("hdr") == P["hdr"], f"{rid}: m24 after the other m does not reuse / rewrite its entry")
# fallbacks
AR.reset_row(FP)
lens, H = [64, 64, 4096], 16
inp, st0 = IN.make_batch(lens, H, "mixed")
d = call("route:pkh36_rahWTME_x5mnq1_w3", lens, H, "mixed", inp, st0)     # 16 x 128 + 32 x 2 chunks: CTA 36's first piece 2
check(d["sched"] is not None and int(d["sched"][8]) == 0 and "first piece" in str((d["routed"] or {}).get("why"))
      and (d["routed"] or {}).get("rah_dropped") is True and all((d["comp"][-1] if d["comp"] else {}).get(x) == 0 for x in ("p31", "p32", "p40")),
      f"fallback first piece < 5: {d['routed']} {d['comp']}")
print("fallback first piece:", (d["routed"] or {}).get("why"), d["comp"][-1] if d["comp"] else None, flush=True)
a = copy.deepcopy(AR.arm("route:pkh24_rahWTME_x5mnq1_w3"))
a["knobs"]["p31"] = 1 | (15 << 2)
a["hy"]["key"] = "k_pkh24_rahWTME_x5mnq1_w3|mask15"
a["name"] = "pkh24_rahWTME_x5mnq1_w3|mask15"
lens, H = [12288, 2048, 1024, 1024], 16
inp, st0 = IN.make_batch(lens, H, "mixed")
try:
    d = call(a, lens, H, "mixed", inp, st0)
    check(d["sched"] is not None and int(d["sched"][8]) == 0 and "mask 31" in str((d["routed"] or {}).get("why"))
          and all((d["comp"][-1] if d["comp"] else {}).get(x) == 0 for x in ("p31", "p32", "p40")), f"fallback mask 15: {d['routed']} {d['comp']}")
    print("fallback mask 15:", (d["routed"] or {}).get("why"), d["comp"][-1] if d["comp"] else None, flush=True)
except Exception as ex:  # noqa: BLE001
    check(False, f"fallback mask 15 raised {type(ex).__name__}: {ex}")
if OUT:
    pathlib.Path(OUT).write_text(json.dumps(dict(rows=res, failures=bad), indent=1))
nr = sum(r["routed"] for r in res)
print(f"PKH4 HOST {len(res) - sum(1 for b in bad if ' m' in b)}/{len(res)} PKH-RAH calls consistent ({nr} routed, {len(res) - nr} k8 "
      f"fallback); {len(bad)} failures; {'PASS' if not bad else 'FAIL'}")
sys.exit(1 if bad else 0)
