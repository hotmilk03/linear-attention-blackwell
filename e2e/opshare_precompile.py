"""opshare: the kda_b200 kernel cache for the whole-model rounds (every CuTe kernel 'ours' needs for the opshare scenarios), and its check.

  CUTE_DSL_ARCH=sm_100a python e2e/opshare_precompile.py build <stage dir> <out.tgz> [--H 32,16,8] [--scen chunk2k,chunk8k,...]
  CUTE_DSL_ARCH=sm_100a python e2e/opshare_precompile.py check <stage dir> <cache.tgz> [--H ...] [--scen ...]
  ... [--rows all|<fair0 row,...>]   (fair0 step rows, 12-06: every KDA call of every step of each row -- e2e/fair0_scen.py calls -- at each
                                      --H, each lens list our call can get: split / unsplit / churn; replaces --scen when given)

Cells: the call the plugin (e2e/vllm_kda.py _ours_v3, MODE 'ours') makes for each scenario at each per-GPU head count -- padded lengths and
arm from e2e/pack_inputs.padded_route, else arms.route_batch (PKH default-on) / ops.resolve_spec on the padded lengths, h0 present.  build:
compile + export on a spoofed B200 (any CUDA GPU), pack -> tgz (jit.cache_pack).  check: a fresh FlashInfer JIT dir, jit.cache_install(tgz)
(source shas / arch / pins must match), then every cell's kernels must be cache hits (jit hook 'check': hit / miss only, no launch).
Exit 1 on any error / miss."""
import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "e2e"))

SCEN_DEFAULT = "chunk2k,chunk8k,chunk16k,mixu8k"
H_DEFAULT = "32,16,8"


def cells(Hs, scen):
    from kda_b200 import arms as AR
    import ops as OPS
    import pack_inputs as PK
    from vllm_model import SCEN
    out = []
    for H in Hs:
        for s in scen:
            pl, sp = PK.padded_route(SCEN[s], H)
            spec = sp or AR.route_batch(list(pl), H, True) or OPS.resolve_spec(list(pl), H)
            out.append(dict(scen=s, H=H, lens=list(pl), spec=spec))
    return out


def row_cells(Hs, rows):
    """fair0 step rows: the cells of e2e/fair0_scen.calls (the plugin's split rule applied), deduplicated per (H, lens)"""
    from kda_b200 import arms as AR
    import ops as OPS
    import pack_inputs as PK
    import fair0_scen as FS
    out, seen = [], set()
    for c in FS.calls(FS.row_names(rows), Hs):
        for lens in c["ours"]:
            key = (c["H"], tuple(lens))
            if not lens or key in seen:
                continue
            seen.add(key)
            pl, sp = PK.padded_route(list(lens), c["H"])
            spec = sp or AR.route_batch(list(pl), c["H"], True) or OPS.resolve_spec(list(pl), c["H"])
            out.append(dict(scen=f"{c['row']}#{c['step']}", H=c["H"], lens=list(pl), spec=spec))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("build", "check", "list"))
    ap.add_argument("stage")
    ap.add_argument("tgz")
    ap.add_argument("--H", default=H_DEFAULT)
    ap.add_argument("--scen", default=None, help=f"default {SCEN_DEFAULT} (none with --rows unless given: then both)")
    ap.add_argument("--scen-H", default="", help="--H of the --scen cells when both are given (default --H)")
    ap.add_argument("--rows", default="", help="fair0 step rows (e2e/fair0_scen.py names or 'all'); replaces --scen")
    ap.add_argument("--nocp", action="store_true", help="also the cells of mode ours:nocp (e2e/opshare.py nocp_spec)")
    a = ap.parse_args()
    stage = pathlib.Path(a.stage).resolve()
    stage.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(stage))
    Hs = [int(x) for x in a.H.split(",")]
    scen = (a.scen if a.scen is not None else ("" if a.rows else SCEN_DEFAULT)).split(",")
    scen = [x for x in scen if x]
    Hs_scen = [int(x) for x in (a.scen_H or a.H).split(",")]
    cl = (row_cells(Hs, a.rows) if a.rows else []) + (cells(Hs_scen, scen) if scen else [])
    if a.nocp:
        from opshare import nocp_spec
        cl += [dict(c, spec=nocp_spec(c["spec"]), scen=c["scen"] + ":nocp") for c in cl if nocp_spec(c["spec"]) != c["spec"]]
    if a.what == "list":
        for c in cl:
            print(json.dumps(c))
        return 0
    import torch
    from kda_b200 import arms as AR, jit
    jit.install()
    jit.spoof_b200()
    torch.cuda.set_stream(torch.cuda.Stream())
    if a.what == "check":
        rec = jit.cache_install(a.tgz)
        print("cache_install", json.dumps({k: v for k, v in rec.items() if k != "versions"})[:600], flush=True)
        if not rec.get("installed"):
            print("OPSHARE_CACHE_CHECK FAIL: not installed")
            return 1
    jit.install_hook("precompile" if a.what == "build" else "check")
    import inputs as IN
    import kda_b200
    errs, miss = 0, 0
    seen = set()
    for c in cl:
        key = (tuple(c["lens"]), c["H"], c["spec"])
        if key in seen:
            print(f"H{c['H']} {c['scen']}: same cell as above ({c['spec']})")
            continue
        seen.add(key)
        (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(list(c["lens"]), c["H"], "random")
        n0 = len(jit.CACHE_EV)
        try:
            kda_b200.make_call(q, k, v, g, beta, A_log, dt, st0, spec=c["spec"], cu_seqlens=list(c["lens"]))()
            torch.cuda.synchronize()
            err = None
        except Exception as ex:  # noqa: BLE001
            err = f"{type(ex).__name__}: {ex}"[:300]
            errs += 1
        host = []
        if a.what == "check" and err is None:          # host cost of a FRESH call (construction + launch, kernels no-ops): the plugin
            import time                               # builds non-route worlds (cp:, sf:, ph:, cph:) anew on every layer call
            for _ in range(3):
                t = time.perf_counter()
                kda_b200.make_call(q, k, v, g, beta, A_log, dt, st0, spec=c["spec"], cu_seqlens=list(c["lens"]))()
                torch.cuda.synchronize()
                host.append((time.perf_counter() - t) * 1e3)
        ev = jit.CACHE_EV[n0:]
        m = sum(not e["hit"] for e in ev)
        if a.what == "check":
            miss += m
        for F in jit.loaded_forks():
            AR.reset_row(F)
        torch.cuda.empty_cache()
        print(f"H{c['H']} {c['scen']} B{len(c['lens'])} T{sum(c['lens'])} {c['spec']}: {len(ev)} kernels, {m} not cached"
              f" {sum(e.get('s', 0) for e in ev):.0f} s" + (f"; fresh call host {sorted(host)[1]:.2f} ms" if host else "")
              + (f"  ERROR {err}" if err else ""), flush=True)
    if a.what == "build":
        kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
        man = jit.cache_pack(stage, a.tgz, kern)
        print(f"OPSHARE_CACHE_BUILD {len(kern)} kernels -> {a.tgz} (arch {man['arch']}); cells {len(seen)}; errors {errs}")
        return 1 if errs else 0
    print(f"OPSHARE_CACHE_CHECK {'PASS' if not (errs or miss) else 'FAIL'}: cells {len(seen)}, kernel misses {miss}, errors {errs}")
    return 1 if (errs or miss) else 0


if __name__ == "__main__":
    sys.exit(main())
