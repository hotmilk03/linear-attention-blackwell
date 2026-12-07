"""Graph regime with MODE 'ours' on any GPU (ksc/plan/e2e/GRAPH_TTFT.md): the tiny Kimi in vLLM 0.33 with breakable CUDA graphs that
cover the prefill steps (e2e/vllm_model.py --regime graph); after LLM() the CuTe stack is spoofed to a B200 (tests/mix_split.py spoof: the
CuTe kernels are no-ops, Triton builds for the real GPU), so the plugin's v3 path (pack / _pack_conv2, make_call, ITS OWN CUDA graph
capture and replay) and P + D run inside vLLM's eager break while vLLM replays its graph segments.  Outputs are garbage (no-op kernels)
and not checked; our conv is (CHECK pass: bitwise vs vLLM's conv).  --cache: CuTe kernel hits / misses of the calls against tarballs.

  CUTE_DSL_ARCH=sm_100a python tests/graph_spoof.py --model stage/kimi48_cfg --out <dir> [--scen chunk2k,chunk8k] [--cache <tgz>]

Checks per scenario (timed reps): every KDA call inside a piecewise replay (cg_pw == calls, cg_none == cg_cap == 0), every call ours
(no fallback, no new plugin error), the plugin's own graph replayed (graphed == calls), P + D on every call (pd_calls == calls) with our
conv bitwise vLLM's (pd ndiff 0); vLLM's own mode (MODE vllm) also inside the replay; the engine's breakable entries cover the steps.
Prints one line per check and 'GRAPHSPOOF <ok>/<n>'; exit 1 on any failure."""
import argparse
import collections
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "e2e"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
if "tilelang" not in sys.modules:       # vLLM's JIT monitor (on when not enforce_eager) would import it: tvm-ffi clash (vllm_model.py)
    sys.modules["tilelang"] = None


class Res:
    def __init__(s):
        s.rows, s.bad = [], 0

    def check(s, name, ok, info=""):
        s.rows.append(dict(check=name, ok=bool(ok), info=str(info)[:400]))
        s.bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}"[:500], flush=True)


def counters(VK):
    return {k: v for k, v in VK.STATS.items() if isinstance(v, int) and not isinstance(v, bool)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scen", default="chunk2k,chunk8k")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cache", default="", help="kernel cache tarball(s): report CuTe hits / misses of the ours calls")
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    a = ap.parse_args()
    import torch
    import vllm_model as VM
    import vllm_kda as VK
    from kda_b200 import jit
    jit.install()
    VK.install()
    from vllm import LLM, SamplingParams
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = VM.tiny_dir(a.model, out / "kimi48_tiny")
    scen = [s for s in a.scen.split(",") if s]
    mx = max(sum(VM.SCEN[s]) for s in scen)
    cs = VM.capture_sizes("auto", scen, 0)
    llm = LLM(model=model, trust_remote_code=True, load_format="dummy", skip_tokenizer_init=True, max_model_len=max(mx, 4096) + 64,
              max_num_batched_tokens=mx + 64, max_num_seqs=32, enable_prefix_caching=False, enforce_eager=False,
              compilation_config=dict(cudagraph_capture_sizes=cs, max_cudagraph_capture_size=max(cs)), gpu_memory_utilization=a.gpu_mem,
              seed=0)
    info = VM.graph_info(llm)
    print(json.dumps(dict(kind="graph", **info)), flush=True)
    R = Res()
    ent = {e["num_tokens"]: e for e in info.get("breakable_entries", []) if e.get("graphs")}
    R.check(f"breakable entries cover the steps {cs}", all(t in ent for t in cs), {t: ent.get(t) for t in cs})
    for c in a.cache.split(","):                    # before the spoof (as tests/mtpab_cov.py check)
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    import mix_split as MS
    MS.spoof(jit, "check")                           # after LLM(): vLLM booted, captured and picked its backends on the real GPU
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False)
    g = torch.Generator().manual_seed(0)
    rows = []
    for s in scen:
        VK.reset()
        prompts = [dict(prompt_token_ids=torch.randint(10, 4000, (n,), generator=g).tolist()) for n in VM.SCEN[s]]
        VK.MODE, VK.CHECK = "ours", True             # check pass: our conv vs vLLM's conv (o is garbage: no-op kernels)
        VK.STATS["check"].clear()
        e0 = len(VK.STATS["errors"])
        llm.generate(prompts, sp, use_tqdm=False)
        llm.generate(prompts, sp, use_tqdm=False)
        VK.CHECK = False
        pdc = [c for c in VK.STATS["check"] if "pd_qkv_ndiff" in c]
        R.check(f"{s}: check pass: P + D calls with our conv bitwise vLLM's", pdc and sum(c["pd_qkv_ndiff"] + c["pd_state_ndiff"] for c in pdc)
                == 0, f"pd calls {len(pdc)} ndiff {[(c['pd_qkv_ndiff'], c['pd_state_ndiff']) for c in pdc][:4]}")
        for m in ("vllm", "ours"):                   # warm-up (the plugin's fresh build + its graph capture happen in the check pass)
            VK.MODE = m
            llm.generate(prompts, sp, use_tqdm=False)
        per = {m: collections.Counter() for m in ("vllm", "ours")}
        n0 = len(jit.CACHE_EV)
        for r in range(a.reps):
            for m in (("vllm", "ours") if r % 2 == 0 else ("ours", "vllm")):
                VK.MODE = m
                c0 = counters(VK)
                llm.generate(prompts, sp, use_tqdm=False)
                torch.cuda.synchronize()
                per[m].update({k: v - c0.get(k, 0) for k, v in counters(VK).items() if v != c0.get(k, 0)})
        errs = VK.STATS["errors"][e0:]
        o, v = per["ours"], per["vllm"]
        R.check(f"{s}: ours: every KDA call inside a piecewise replay", o["calls"] > 0 and o["cg_pw"] == o["calls"] and not o["cg_none"]
                and not o["cg_cap"], dict(o))
        R.check(f"{s}: ours: every call ours, the plugin's own graph replayed, P + D on every call, no error / fallback",
                o["ours"] == o["calls"] and o["graphed"] == o["calls"] and o["pd_calls"] == o["calls"] and not o["fallback"] and not errs,
                f"ours {o['ours']} graphed {o['graphed']} pd {o['pd_calls']} fallback {o['fallback']} errors {errs[:2]}")
        R.check(f"{s}: vllm: every KDA call inside a piecewise replay", v["calls"] > 0 and v["cg_pw"] == v["calls"] and not v["cg_none"]
                and not v["cg_cap"], dict(v))
        ev = jit.CACHE_EV[n0:]
        rows.append(dict(scen=s, ours=dict(o), vllm=dict(v), errors=errs[:3], cute_events=len(ev),
                         cute_miss=sorted({f"{e['module']}/{e['kernel']}" for e in ev if not e["hit"]})))
        print(json.dumps(rows[-1]), flush=True)
    if a.cache:
        miss = sorted({f"{e['module']}/{e['kernel']}" for e in jit.CACHE_EV if not e["hit"]})
        R.check(f"CuTe kernels of the ours calls all in {a.cache}", not miss, f"seen {len({e['kernel'] for e in jit.CACHE_EV})}, miss {miss[:6]}")
    json.dump(dict(graph=info, rows=rows, checks=R.rows), open(out / "graph_spoof.json", "w"), indent=1)
    print(f"GRAPHSPOOF {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    return R.bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
