"""U3 host-path smoke (module switch persistent_cph -> persistent): dry on any CUDA GPU (CUTE_DSL_ARCH=sm_100a, spoofed B200, kernels
no-ops) or real on the B200 (--real --cache <tgz>: kernels run, outputs compared).
  1. imports: kda_b200 (both generators: jit.generator('persistent'), jit.generator('persistent_cph') -- persistent_cph stays importable
     for the CP-H / cph0 worlds and the '@cph' aliases), kda_b200.cph (CPHCall, CPH0Call), e2e/vllm_kda.py, e2e/ops.py;
  2. call objects: for every moved arm ('<key>@cph' exists) at one of its cells, make_call through the router (spec None) where the
     cell is routed, else spec=<key>: the call's spec, world, generator module (persistent) and forward module (persistent.forward), and
     kda_b200.reusable(c) (route / cp / ph worlds: True); the '@cph' alias makes a persistent_cph call; no moved arm has a P44_ SG path
     (arms.json "sg": false -> api._sg_arm None: GDN inputs keep the v-1 host expansion); the unmoved worlds keep their generator
     (cph / cph0: persistent_cph);
  3. refresh / reuse at H4 2K / 4K: the routed arms (int, 12-06: PH + the cpx correction, routes.json; PHCall) and the old CP-H arms
     (routes.json spec_cph, spec= forced; CPHCall): reusable(c) True; new inputs written into the call's tensors + c.refresh() -> the
     same launches (tests/launchlog.py) as a fresh call (dry); --real: outputs / states bitwise equal to a fresh call's;
  4. e2e/vllm_kda.py's arm resolution: e2e/ops.resolve_spec (the plugin's fallback) and arms.route_batch on the plugin's shapes (Kimi TP1-8
     H 4 / 8 / 16 / 32 at B = 1 2K..32K and B > 1 mixes; SMALL_H H 1 / 2 / 4) -> arms.json keys, the moved ones on persistent.
  CUTE_DSL_ARCH=sm_100a python tests/u3_smoke.py                         dry (any CUDA GPU)
  CUTE_DSL_ARCH=sm_100a python tests/u3_smoke.py --precompile <out.tgz>  dry + compile / export every kernel it touches, pack them (the box
                                                                         cache: e2e/remote_u3.sh U3_MODE=precompile)
  python tests/u3_smoke.py --real --cache a.tgz[,b.tgz]                   B200 (real kernels; section 3 also compares outputs bitwise)
prints 'U3 SMOKE <ok>/<n>'; exit 1 on any failure"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests"), str(ROOT / "e2e")]
REAL = "--real" in sys.argv
CACHE = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cache=")), None)
if "--cache" in sys.argv:
    CACHE = sys.argv[sys.argv.index("--cache") + 1]
PRE = sys.argv[sys.argv.index("--precompile") + 1] if "--precompile" in sys.argv else None
import builtins  # noqa: E402
IMP0 = builtins.__import__
import launchlog as LL  # noqa: E402
LL.install()
import torch  # noqa: E402

RES = []


def check(ok, what):
    RES.append((bool(ok), what))
    print(("PASS " if ok else "FAIL ") + what, flush=True)


from kda_b200 import jit  # noqa: E402
if REAL:
    jit.install_hook("run")
    if CACHE:
        for t in CACHE.split(","):
            print("cache", json.dumps(jit.cache_install(t))[:300])
else:
    jit.spoof_b200()
    torch.cuda.set_stream(torch.cuda.Stream())
    jit.install_hook("precompile" if PRE else "check")
import kda_b200  # noqa: E402
from kda_b200 import arms as AR, cph as CPH  # noqa: E402
import inputs as IN  # noqa: E402
import compare as CMP  # noqa: E402

# 1. imports
FP, FC = jit.generator("persistent"), jit.generator("persistent_cph")
check(FP.__name__ == "kda_b200.persistent.forward" and FC.__name__ == "kda_b200.persistent_cph.forward",
      "imports: both generator forward modules (persistent_cph importable)")
check(hasattr(CPH, "CPHCall") and hasattr(CPH, "CPH0Call") and callable(getattr(CPH.CPHCall, "refresh", None)),
      "imports: kda_b200.cph CPHCall (with refresh) / CPH0Call")
try:
    import vllm_kda as VK  # noqa: E402  (vllm is imported lazily inside its functions)
    import ops as OPS  # noqa: E402
    check(True, "imports: e2e/vllm_kda.py, e2e/ops.py")
except Exception as ex:  # noqa: BLE001
    VK = OPS = None
    check(False, f"imports: e2e/vllm_kda.py / e2e/ops.py: {type(ex).__name__}: {ex}")

builtins.__import__ = IMP0          # launchlog's import hook (forward modules wrapped above) scans sys.modules on every import: slow compiles

# 2. call objects of the moved arms
MOVED = sorted(k[:-4] for k in AR.ARMS if k.endswith("@cph"))
check(bool(MOVED), f"{len(MOVED)} moved arms ('<key>@cph' aliases)")
CELL = {}
for c in AR.ROUTES_OLD:
    if c["spec"] in MOVED and c["spec"] not in CELL:
        CELL[c["spec"]] = (list(c["lens"]), c["H"], c["h0"], True)          # routed: make_call(spec=None) must pick it
for k in MOVED:
    if k not in CELL:
        CELL[k] = ([2048, 2048], 16, "random", False) if AR.arm(k)["world"] == "route" else ([2048], 4, "random", False)
if "route:pkh48_x5mnq1_w2" in MOVED:
    CELL["route:pkh48_x5mnq1_w2"] = ([3008, 2048, 1216, 960, 640, 320, 128, 64], 16, "random", True)    # pkh1 mix8k:16 (router: pkh48)


def mk(lens, H, h0, spec):
    (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(lens, H, h0)
    return kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if h0 == "absent" else st0, spec=spec, cu_seqlens=lens, h0=h0 != "absent")


for key in MOVED:
    lens, H, h0, routed = CELL[key]
    try:
        c = mk(lens, H, h0, None if routed else key)
        c()
        torch.cuda.synchronize()
        a = AR.arm(c.spec)
        ok = c.spec == key and AR.module_of(a) == "persistent" and c.F is FP and (kda_b200.reusable(c) == (a["world"] in ("route", "cp", "ph")))
        c2 = mk(lens, H, h0, key + "@cph")
        c2()
        torch.cuda.synchronize()
        ok2 = AR.module_of(AR.arm(c2.spec)) == "persistent_cph" and c2.F is FC
        check(ok and ok2, f"call {key} at {'+'.join(map(str, lens))[:40]} H{H} {h0} ({'routed' if routed else 'spec='}): spec {c.spec}, "
              f"module {AR.module_of(a)}, forward {c.F.__name__.split('.')[1]}, reusable {kda_b200.reusable(c)}; @cph -> "
              f"{c2.F.__name__.split('.')[1]}")
    except Exception as ex:  # noqa: BLE001
        check(False, f"call {key}: {type(ex).__name__}: {ex}"[:300])
    for F in jit.loaded_forks():
        AR.reset_row(F)
from kda_b200 import api as API  # noqa: E402
sg_open = [k for k in MOVED if AR.arm(k).get("sg") is not False or API._sg_arm(AR.arm(k), 1) is not None]
check(not sg_open, f"GDN: no P44_ SG path on any moved arm (arms.json sg false -> api._sg_arm None: the v-1 host expansion, as on "
      f"persistent_cph) {sg_open[:4]}")
for spec in ("cph:v1anf_x5rnq1_w3@4", "cph:v1anf_x5mnq1_w2@6", "cph0:x4mq1_w2@4"):
    check(AR.module_of(AR.arm(spec)) == "persistent_cph", f"unmoved world arm {spec} stays on persistent_cph")

# 3. refresh / reuse at H4 2K / 4K: the routed PH + cpx arms (routes.json) and the old CP-H arms (spec_cph, forced)
H4 = {c["T"]: c for c in AR.ROUTES if c["H"] == 4 and c["T"] in (2048, 4096)}
for T, force, world in [(T, f, w) for T in (2048, 4096) for f, w in ((False, "ph"), (True, "cph"))]:
    spec = H4[T]["spec_cph"] if force else AR.route_of(4, T)
    try:
        (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_inputs(T, 4, True)
        own = [x.clone() for x in (q, k, v, g, beta, A_log, dt)]
        st_own = st0.clone()
        c = kda_b200.make_call(*own, initial_state=st_own, spec=spec if force else None)
        c()
        torch.cuda.synchronize()
        (q1, k1, v1, g1, b1, A1, d1, _), s1 = IN.make_batch([T], 4, "random")
        A1, d1 = A1 * 0.9, d1 + 0.01
        for x, y in zip(own + [st_own], (q1, k1, v1, g1, b1, A1, d1, s1)):
            x.copy_(y)
        c.refresh()
        n0 = len(LL.LOG)
        c()
        torch.cuda.synchronize()
        la = [CMP.norm(x) for x in LL.LOG[n0:]]
        out_a = (c.out.clone(), c.st.clone()) if REAL else None
        c2 = kda_b200.make_call(*(x.clone() for x in (q1, k1, v1, g1, b1, A1, d1)), initial_state=s1.clone(), spec=spec if force else None)
        n2 = len(LL.LOG)
        c2()
        torch.cuda.synchronize()
        lb = [CMP.norm(x) for x in LL.LOG[n2:]]
        same = la == lb
        if REAL:
            same = same and torch.equal(out_a[0], c2.out) and torch.equal(out_a[1], c2.st)
        check(c.spec == spec and AR.arm(spec)["world"] == world and kda_b200.reusable(c) and same and bool(la),
              f"{type(c).__name__} reuse H4 T{T} ({'spec=' if force else 'routed '}{spec}): reusable {kda_b200.reusable(c)}, "
              f"refresh + reuse == fresh call ({len(la)} launches{', outputs bitwise' if REAL else ''})")
    except Exception as ex:  # noqa: BLE001
        check(False, f"reuse H4 T{T} {spec}: {type(ex).__name__}: {ex}"[:300])
    for F in jit.loaded_forks():
        AR.reset_row(F)

# 4. the plugin's arm resolution (e2e/vllm_kda.py -> arms.route_batch, else e2e/ops.resolve_spec)
if OPS is not None:
    bad = []
    n = 0
    shapes = [([T], H) for H in (4, 8, 16, 32, 48, 64, 96) for T in (2048, 4096, 8192, 16384, 32768)]
    shapes += [([T], H) for H in (1, 2, 4) for T in (2048, 4096)]                                   # SMALL_H (B = 1)
    shapes += [(l, H) for H in (8, 16, 24, 32) for l in ([3008, 2048, 1216, 960, 640, 320, 128, 64], [4096, 2048, 1024, 512, 512],
                                                          [6144, 1024, 512, 256, 256], [1024] * 16, [2048] * 4)]
    for lens, H in shapes:
        n += 1
        s = AR.route_batch(lens, H, True) or OPS.resolve_spec(lens, H)
        if s not in AR.ARMS:
            bad.append(f"{lens[:4]} H{H}: {s}")
            continue
        m = AR.module_of(AR.arm(s))
        if (s in MOVED and m != "persistent") or (AR.arm(s)["world"] in ("cph", "cph0") and m != "persistent_cph"):
            bad.append(f"{lens[:4]} H{H}: {s} on {m}")
        if len(lens) == 1 and H == 4 and lens[0] in H4 and (s != H4[lens[0]]["spec"] or AR.arm(s)["world"] != "ph" or m != "persistent"):
            bad.append(f"{lens[:4]} H{H}: {s} on {m} (routes.json: the PH + cpx arm)")
    check(not bad, f"plugin arm resolution: {n} shapes -> arms.json keys, moved arms on persistent, H4 2K / 4K -> PH + cpx on persistent "
          f"{bad[:4]}")
if PRE:
    kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
    man = jit.cache_pack(pathlib.Path(os.environ["FLASHINFER_WORKSPACE_BASE"]), pathlib.Path(PRE), kern)
    print(f"U3 SMOKE PRECOMPILE {len(kern)} kernels -> {PRE} (arch {man['arch']})")
ok = sum(r[0] for r in RES)
print(f"U3 SMOKE {ok}/{len(RES)} {'PASS' if ok == len(RES) else 'FAIL'}")
sys.exit(0 if ok == len(RES) else 1)
