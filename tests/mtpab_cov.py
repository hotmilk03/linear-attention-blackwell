"""mtpab: which kda_b200 arms / CuTe kernels the 2x2 box cells reach on the GLM-5.3-Flash TP4-rank stand-in (KDA H16), and whether a kernel
cache tarball holds them.  ksc/plan/e2e_share/MTP_ABLATION.md section 5.

  python tests/mtpab_cov.py arms                       CPU only: the prefill-lens tuples the cells produce (e2e/mtpab_model.py's scheduler,
                                                       MTP off / on) -> padded route -> arm.  Two call forms: 'split' (1-token decodes out:
                                                       what the plugin routes under churn and at n >= n_min) and, for MTP-off mixed steps,
                                                       'unsplit' ([1] x n + chunks: split rule 'fit' below n_min once the lens repeat)
  CUTE_DSL_ARCH=sm_100a python tests/mtpab_cov.py check --cache <tgz,...> [--precompile <out.tgz>]
                                                       any CUDA GPU, spoofed B200 (CuTe kernels are no-ops): every tuple through
                                                       vllm_kda.patched on the GLM gate path (lower bound -5, A_log / dt_bias, raw beta;
                                                       MODE 'ours' for split tuples, 'ours:nosplit' for unsplit ones) -> 'KERNELS seen n,
                                                       not in the installed cache m'; --precompile: compile the seen kernels for sm_100a
                                                       and pack them (the gate P recipe of results/mixs/gateP.sh)"""
import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "e2e"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
H = 16


def lens_tuples(chunk=8192, k=3, alpha=3.0):
    """{(form, lens tuple): set of 'cell/mtp'} from the model's scheduler (FCFS chunked prefill, running decodes first)"""
    import mtpab_model as M
    seen = {}
    for name, c, P, N, R in M.CELLS:
        for sk in (0, k):
            run, wait, nxt, done = [], [], 0, 0
            while done < R:
                while len(run) + len(wait) < c and nxt < R:
                    wait.append(dict(left=P, out=0.0))
                    nxt += 1
                dec = [r for r in run if r["out"] > 0]
                room = chunk - len(dec) * (sk + 1)
                chunks = []
                for r in wait:
                    if room <= 0:
                        break
                    t = min(r["left"], room)
                    chunks.append(t)
                    room -= t
                    r["left"] -= t
                for r in [r for r in wait if r["left"] == 0]:
                    wait.remove(r)
                    r["out"] = 1.0
                    run.append(r)
                for r in dec:
                    r["out"] += alpha if sk else 1.0
                for r in [r for r in run if r["out"] >= N]:
                    run.remove(r)
                    done += 1
                tag = f"{name}/{'on' if sk else 'off'}"
                long_ = [x for x in chunks if x > 1]      # a 1-token prompt tail is split out like a decode (SPLIT_L 1)
                if long_:
                    seen.setdefault(("split", tuple(long_)), set()).add(tag)
                    if not sk and dec:
                        seen.setdefault(("unsplit", tuple([1] * len(dec) + chunks)), set()).add(tag)
    return seen


def arms():
    from kda_b200 import arms as AR
    import pack_inputs as PK
    from ops import resolve_spec
    by_arm = {}
    for (form, lens), where in lens_tuples().items():
        plens, s0 = PK.padded_route(list(lens), H, 64)
        a = s0 or AR.route_batch(list(plens), H, True) or resolve_spec(list(plens), H)
        e = by_arm.setdefault((form, str(a)), dict(n=0, where=set(), rep=None, all=[]))
        e["n"] += 1
        e["where"] |= where
        e["all"].append(list(lens))
        if e["rep"] is None or (len(lens), sum(lens)) > (len(e["rep"]), sum(e["rep"])):
            e["rep"] = list(lens)
    return by_arm


def check(a):
    import torch
    import mix_split as MS
    from kda_b200 import jit
    import vllm_kda as VK
    jit.install()
    for c in a.cache.split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    MS.spoof(jit, "precompile" if a.precompile else "check")
    VK.install()
    for (form, arm), e in sorted(arms().items()):
        VK.MODE = "ours" if form == "split" else "ours:nosplit"
        n0 = len(jit.CACHE_EV)
        for lens in (e["all"] if a.all else [e["rep"]]):
            q, k, v, graw, beta, A, dt, h0, cu = MS.inputs(lens, H, seed=len(lens))
            VK.reset()
            with torch.inference_mode():
                for _ in range(2):
                    VK.patched(q, k, v, graw, beta, A, dt, initial_state=h0.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True,
                               cu_seqlens=cu, lower_bound=-5.0, out=None)
            torch.cuda.synchronize()
        print(json.dumps(dict(form=form, arm=arm, rep=e["rep"] if len(e["rep"]) <= 6 else f"{len(e['rep'])} seqs, T {sum(e['rep'])}",
                              tuples=e["n"], kernel_events=len(jit.CACHE_EV) - n0, errors=VK.STATS["errors"][-2:])), flush=True)
    miss = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV if not e["hit"]})
    print(f"KERNELS seen {len({e['kernel'] for e in jit.CACHE_EV})}, not in the installed cache {len(miss)}: {miss[:8]}", flush=True)
    if a.precompile:
        stage = pathlib.Path(os.environ["FLASHINFER_WORKSPACE_BASE"])
        kern = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV})
        man = jit.cache_pack(stage, a.precompile, kern)
        print(f"PRECOMPILE {len(kern)} kernels -> {a.precompile} (arch {man['arch']})", flush=True)
        return 0
    return len(miss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("arms", "check"))
    ap.add_argument("--cache", default="")
    ap.add_argument("--precompile", default="")
    ap.add_argument("--all", type=int, default=1, help="check: every lens tuple (1) or one per arm (0)")
    a = ap.parse_args()
    if a.what == "arms":
        for (form, arm), e in sorted(arms().items()):
            print(json.dumps(dict(form=form, arm=arm, tuples=e["n"], rep=e["rep"] if len(e["rep"]) <= 8 else f"{len(e['rep'])} seqs",
                                  where=sorted(e["where"]))))
        return
    sys.exit(1 if check(a) else 0)


if __name__ == "__main__":
    main()
