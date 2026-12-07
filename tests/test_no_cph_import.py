"""persistent_cph is frozen and loaded lazily (U3 4d, 12-06; ksc/plan/unify/U3_BUILD_NOTES.md): the package's default paths never import
the persistent_cph generator -- only a cph / cph0 world arm or a '<key>@cph' alias does (jit.generator), and then it gets the same build
hook.  Each part runs in its own subprocess (sys.modules is per process):
  import   import kda_b200 + jit.install_hook('check') + arms.route_batch on every routes.json / routes_old.json row and B > 1 router
           profiles + jit.cache_install of a tarball that lists persistent_cph (only its package __init__ may load: the spec lookup)
           -> 'kda_b200.persistent_cph.forward' / '.kernel' not in sys.modules                                            (no GPU)
  routed   (CUDA; spoofed B200, CuTe kernels no-ops) dry make_call + call on every routes.json cell, the routes_old.json B = 1 rows and
           B > 1 rows, then the vLLM plugin path (e2e/vllm_kda._ours_v3, incl. H4 2K / 4K, KDA_PLUGIN_SMALL_H) -> the same, and not
           even the package 'kda_b200.persistent_cph'
  control  (CUDA) make_call on cph:v1anf_x5rnq1_w3@4 -> persistent_cph imported, its build hook installed (check mode: a CACHE_EV event
           of module kda_b200_persistent_cph), hylife installed
  gdn      (CUDA + vLLM 0.33: run with ext/vl033venv) the GDN plugin e2e/vllm_gdn.py, its dry 'ours' flow (_dry: pooled prep + our kernel
           on the GO shapes 16/32 x 2K / 8K / 16K / 8100, fallbacks elsewhere) -> no persistent_cph module; prints the arm per GO shape
  python tests/test_no_cph_import.py [--cache a.tgz]     (parts routed / control are skipped without CUDA)
Prints PASS / FAIL lines and 'NO-CPH-IMPORT <ok>/<n>'; exit 1 on any failure."""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CPH = ("kda_b200.persistent_cph.forward", "kda_b200.persistent_cph.kernel")


def part_import(cache):
    sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests")]
    import kda_b200
    from kda_b200 import arms as AR, jit
    jit.install()
    jit.install_hook("check")
    n = 0
    for c in AR.ROUTES:
        AR.route_batch([c["T"]], c["H"], True)
        n += 1
    for c in AR.ROUTES_OLD:
        AR.route_batch(list(c["lens"]), c["H"], c["h0"] != "absent")
        n += 1
    from pkh_rows import ROUNDS
    for rnd in ROUNDS.values():
        for _, lens, H, h0, _ in rnd:
            AR.route_batch(list(lens), H, h0 != "absent")
            n += 1
    rec = jit.cache_install(cache) if cache else None
    return dict(n=n, cph=sorted(m for m in sys.modules if m.startswith("kda_b200.persistent_cph")), kda=kda_b200.__name__,
                cache=None if rec is None else {k: rec.get(k) for k in ("installed", "reason", "objects")})


def part_routed(cache):
    sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests"), str(ROOT / "e2e")]
    os.environ["KDA_PLUGIN_SMALL_H"] = "1"
    import torch
    from triton.runtime import driver
    cap = tuple(torch.cuda.get_device_capability())
    driver.active.get_device_capability = lambda d=None, _c=cap: _c     # the plugin's Triton pack builds for the real GPU
    from kda_b200 import arms as AR, jit
    jit.install()
    if cache:
        jit.cache_install(cache)
    jit.spoof_b200()
    torch.cuda.set_stream(torch.cuda.Stream())
    jit.install_hook("check")
    import kda_b200
    import inputs as IN
    errs, n = [], 0
    cells = [([c["T"]], c["H"], "random") for c in AR.ROUTES]
    cells += [(list(c["lens"]), c["H"], c["h0"]) for c in AR.ROUTES_OLD]
    for lens, H, h0 in cells:
        try:
            (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(lens, H, h0)
            c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if h0 == "absent" else st0, cu_seqlens=lens, h0=h0 != "absent")
            c()
            torch.cuda.synchronize()
            n += 1
        except Exception as ex:  # noqa: BLE001
            errs.append(f"{lens[:4]} H{H}: {type(ex).__name__}: {ex}"[:200])
        for F in jit.loaded_forks():
            AR.reset_row(F)
    import vllm_kda as VK
    VK.MODE = "ours"
    D = 128
    for H, lens in ((4, [2048]), (4, [4096]), (4, [3000]), (16, [8192]), (8, [16384]), (16, [3008, 2048, 1216, 960, 640, 320, 128, 64])):
        T = sum(lens)
        big = torch.randn(1, T, 3 * H * D + H, device="cuda").bfloat16()
        q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
        beta = big[..., 3 * H * D:]
        graw = torch.randn(1, T, H, D, device="cuda").bfloat16()
        A = torch.log(torch.linspace(1, 16, H, device="cuda"))
        dt = torch.linspace(-4, 1, H * D, device="cuda")
        st = 0.1 * torch.randn(len(lens), H, D, D, device="cuda")
        cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(len(lens))], dtype=torch.int32, device="cuda")
        try:
            with torch.inference_mode():
                for _ in range(2):
                    VK.patched(q, k, v, graw, beta, A, dt, initial_state=st, output_final_state=True, use_qk_l2norm_in_kernel=True,
                               cu_seqlens=cu)
            torch.cuda.synchronize()
            n += 1
        except Exception as ex:  # noqa: BLE001
            errs.append(f"plugin {lens[:4]} H{H}: {type(ex).__name__}: {ex}"[:200])
    VK.reset()
    return dict(n=n, errors=errs[:6], plugin_errors=VK.STATS.get("errors", [])[:4], fallback=VK.STATS.get("fallback"),
                cph=sorted(m for m in sys.modules if m.startswith("kda_b200.persistent_cph")))


def part_control(cache):
    sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests")]
    import torch
    from kda_b200 import jit, hylife
    jit.install()
    if cache:
        jit.cache_install(cache)
    jit.spoof_b200()
    torch.cuda.set_stream(torch.cuda.Stream())
    jit.install_hook("check")
    import kda_b200
    import inputs as IN
    before = sorted(m for m in sys.modules if m.startswith("kda_b200.persistent_cph"))
    (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_inputs(2048, 4, True)
    n0 = len(jit.CACHE_EV)
    c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, st0, spec="cph:v1anf_x5rnq1_w3@4")
    c()
    torch.cuda.synchronize()
    FC = sys.modules.get("kda_b200.persistent_cph.forward")
    ev = [e["module"] for e in jit.CACHE_EV[n0:]]
    return dict(before=before, imported=FC is not None, hooked=bool(FC and getattr(FC, "_kda_hooked", False)),
                hylife=bool(FC and hylife.life(FC) is not None), events=ev, generator=c.F.__name__)


def part_gdn(cache):
    sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "tests"), str(ROOT / "e2e")]
    import vllm_gdn as VG
    ok, recs = VG._dry(["16/32:8192", "16/32:2048", "16/32:16384", "16/32:8100", "16/16:8192", "16/48:8192"], cache=cache)
    return dict(ok=bool(ok), arms={r["shape"]: (r["spec"], r["why"], r.get("sg"), r.get("gvm")) for r in recs},
                cph=sorted(m for m in sys.modules if m.startswith("kda_b200.persistent_cph")))


def run_part(name, cache):
    env = dict(os.environ, CUTE_DSL_ARCH=os.environ.get("CUTE_DSL_ARCH", "sm_100a"))
    r = subprocess.run([sys.executable, __file__, "--part", name] + (["--cache", cache] if cache else []), capture_output=True, text=True,
                       env=env, timeout=1800)
    line = [x for x in r.stdout.splitlines() if x.startswith("PART ")]
    if r.returncode or not line:
        return dict(error=f"rc {r.returncode}: {(r.stderr or r.stdout)[-600:]}")
    return json.loads(line[-1][5:])


def main():
    cache = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else None
    if "--part" in sys.argv:
        name = sys.argv[sys.argv.index("--part") + 1]
        res = {"import": part_import, "routed": part_routed, "control": part_control, "gdn": part_gdn}[name](cache)
        print("PART " + json.dumps(res, default=str), flush=True)
        return 0
    rows = []

    def check(ok, what, info=""):
        rows.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + what + (f"  [{str(info)[:400]}]" if info != "" else ""), flush=True)

    a = run_part("import", cache)
    check("error" not in a and not [m for m in a.get("cph", []) if m in CPH],
          f"import: import kda_b200 + install_hook + route_batch on {a.get('n')} rows"
          f"{' + cache_install' if cache else ''}: no persistent_cph generator module imported", a)
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        cuda = False
    if not cuda:
        print("SKIP routed / control: no CUDA device")
    else:
        b = run_part("routed", cache)
        check("error" not in b and not b.get("cph") and not b.get("errors") and not b.get("plugin_errors"),
              f"routed: {b.get('n')} dry routed calls + plugin calls (SMALL_H H4 2K / 4K / 3000, cp2SJ, sf, B > 1 mix): "
              f"no persistent_cph module (not even the package) imported", b)
        c = run_part("control", cache)
        check("error" not in c and not c.get("before") and c.get("imported") and c.get("hooked") and c.get("hylife")
              and "kda_b200_persistent_cph" in (c.get("events") or []),
              "control: a cph arm imports persistent_cph on demand, with the build hook and HY lifetime installed", c)
    try:
        import importlib.util
        has_vllm = importlib.util.find_spec("vllm") is not None
    except Exception:  # noqa: BLE001
        has_vllm = False
    if not (cuda and has_vllm):
        print("SKIP gdn: needs CUDA and vLLM (run with ext/vl033venv)")
    else:
        d = run_part("gdn", cache)
        check("error" not in d and d.get("ok") and not d.get("cph"),
              "gdn: the GDN plugin's dry 'ours' flow (e2e/vllm_gdn.py) imports no persistent_cph module", d)
    ok = sum(rows)
    print(f"NO-CPH-IMPORT {ok}/{len(rows)} {'PASS' if ok == len(rows) else 'FAIL'}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
