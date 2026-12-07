"""Whole-model prefill of a Qwen GDN model (Qwen3.5 dense / MoE text configs, Qwen3-Next) in vLLM 0.33.0: vLLM's GDN prefill vs ours
(e2e/vllm_gdn.py), one process -- the GDN copy of e2e/vllm_model.py (Kimi), so the KDA harness stays as it is on e2e-kda.

  python e2e/vllm_gdn_model.py --model <dir with config.json> --out <jsonl> [--tiny] [--modes vllm,ours] [--check] [--check-fp32 N]

Dummy weights (load_format='dummy'), token ids in (no tokenizer), max_tokens = 1, prefix caching off, max_num_batched_tokens = the largest
scenario (one prefill step per request set).  Per scenario: vllm_gdn.reset(); with --check, two checked generate calls per non-vllm mode
(the second meets the reused / graphed path); a warm-up per mode; then --reps timed generate calls, modes alternating (position bias),
TTFT = the synchronised wall time of the call.  Config: a Qwen3.5 multimodal config.json is reduced to its text_config with the text-only
architecture (as e2e/opshare_cfg.py); --tiny keeps the GDN / attention head counts and widths but 4 layers (3 GDN + 1 full attention),
vocab 4096 and <= 16 experts (plumbing checks on any GPU).

PATH: every PATH dir holding a `ninja` is dropped before LLM() (e2e17 / b200r4: ninja at engine start flips vLLM's MoE backend to
FlashInfer TRTLLM and its JIT / cubin download eats the run); the plugin puts the venv's bin back at the first GDN op call (FlashInfer's
GDN JIT).  meta records ninja before / after and, for MoE configs, the box script checks the log for 'TRITON Unquantized MoE backend'."""
import argparse
import json
import os
import pathlib
import shutil
import statistics
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")       # the engine runs in this process: the patch reaches the layers
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

K = 1024
SCEN = {"chunk2k": [2 * K], "chunk8k": [8 * K], "chunk16k": [16 * K], "one2000": [2000], "one8100": [8100], "one16100": [16100],
        "mixu8k": [3000, 2048, 1200, 900, 600, 300, 100, 44], "pack16x1k": [K] * 16}
TEXT_ARCH = {"qwen3_5": ("Qwen3_5ForCausalLM", "qwen3_5_text"), "qwen3_5_moe": ("Qwen3_5MoeForCausalLM", "qwen3_5_moe_text")}


SYSTEM_DIRS = ("/usr/bin", "/bin", "/usr/local/bin", "/usr/sbin", "/sbin")


def strip_ninja():
    """PATH without any `ninja` (as e2e-kda remote_pd.sh nonj): a dir holding one is dropped, except system dirs (gcc etc. live there:
    Triton's launcher build needs them), which are replaced by a mirror of symlinks without ninja.  Returns the dirs changed."""
    import tempfile
    keep, gone = [], []
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if not d or not os.path.exists(os.path.join(d, "ninja")):
            keep.append(d)
            continue
        if d in SYSTEM_DIRS:
            m = os.path.join(tempfile.gettempdir(), f"nonj_{os.getpid()}" + d.replace("/", "_"))
            os.makedirs(m, exist_ok=True)
            for f in os.listdir(d):
                if f != "ninja" and not os.path.exists(os.path.join(m, f)):
                    try:
                        os.symlink(os.path.join(d, f), os.path.join(m, f))
                    except OSError:
                        pass
            keep.append(m)
            gone.append(f"{d} -> {m}")
        else:
            gone.append(d)
    os.environ["PATH"] = os.pathsep.join(keep)
    return gone


def text_config(c):
    """a Qwen3.5 multimodal config -> its text_config with the text-only architecture (e2e/opshare_cfg.py); others as they are"""
    mt = c.get("model_type")
    if mt in TEXT_ARCH and "text_config" in c:
        t = dict(c["text_config"])
        t["architectures"], t["model_type"] = [TEXT_ARCH[mt][0]], TEXT_ARCH[mt][1]
        if "tie_word_embeddings" not in t and "tie_word_embeddings" in c:
            t["tie_word_embeddings"] = c["tie_word_embeddings"]
        return t
    return c


def prepare_dir(src, dst, tiny):
    """dst/config.json: the text config of src (a dir with config.json, or a config.json), 4 layers when tiny"""
    src = pathlib.Path(src)
    c = json.load(open(src / "config.json" if src.is_dir() else src))
    c = text_config(c)
    if tiny:
        n = 4
        c["num_hidden_layers"] = n
        if "layer_types" in c:
            c["layer_types"] = ["linear_attention"] * (n - 1) + ["full_attention"]
        if "full_attention_interval" in c:
            c["full_attention_interval"] = n
        c["vocab_size"] = 4096
        for kk in ("num_experts", "n_routed_experts"):
            if c.get(kk):
                c[kk] = min(int(c[kk]), 16)
        if c.get("num_experts_per_tok"):
            c["num_experts_per_tok"] = min(int(c["num_experts_per_tok"]), 4)
        c["mtp_num_hidden_layers"] = 0
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    json.dump(c, open(dst / "config.json", "w"), indent=1)
    return str(dst), c


def describe(model):
    """GDN layers, their head counts and the prefill backend vLLM chose (run inside the engine via llm.apply_model)"""
    n_la = n_attn = 0
    info = {}
    for name, m in model.named_modules():
        cls = type(m).__name__
        if cls == "QwenGatedDeltaNetAttention":
            n_la += 1
            info.setdefault("gdn", dict(backend=getattr(m, "gdn_prefill_backend", None), H_qk=m.num_k_heads // m.tp_size,
                                        H_v=m.num_v_heads // m.tp_size, dk=m.head_k_dim, dv=m.head_v_dim,
                                        interleaved=getattr(m, "gqa_interleaved_layout", None)))
        elif cls.endswith("Attention") and "GatedDeltaNet" not in cls and hasattr(m, "attn"):
            n_attn += 1
    return dict(n_gdn=n_la, n_attn=n_attn, **info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="dir with config.json (or a config.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--modes", default="vllm,ours")
    ap.add_argument("--scen", default="chunk8k,chunk16k,chunk2k")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--check", action="store_true", help="checked passes per scenario first (vllm_gdn.CHECK)")
    ap.add_argument("--check-fp32", type=int, default=0, help="fp64 sequential reference on the first N checked calls (T <= 4096)")
    ap.add_argument("--check-scale", type=float, default=1.0)
    ap.add_argument("--eager", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.8)
    ap.add_argument("--cache", default="", help="kda_b200 kernel cache tarball(s), comma separated")
    ap.add_argument("--gdn-backend", default="auto", help="vLLM --gdn-prefill-backend (auto / flashinfer / triton)")
    ap.add_argument("--policy", default=None, help="vllm_gdn.POLICY (go / all)")
    ap.add_argument("--keep-ninja", action="store_true")
    a = ap.parse_args()
    import torch
    import vllm_gdn as VG
    if a.policy:
        VG.POLICY = a.policy
    ninja0 = shutil.which("ninja")
    stripped = [] if a.keep_ninja else strip_ninja()
    if any(m.startswith("ours") for m in a.modes.split(",")):
        from kda_b200 import jit
        jit.install()
        for c in a.cache.split(","):
            if c:
                print(json.dumps({k: v for k, v in jit.cache_install(c).items() if k != "versions"})[:400], flush=True)
        jit.install_hook("run")
    VG.install()
    from vllm import LLM, SamplingParams
    model, cfg = prepare_dir(a.model, pathlib.Path(a.out).parent / (pathlib.Path(a.model).name + ("_tiny" if a.tiny else "_text")), a.tiny)
    scen = [s for s in a.scen.split(",") if s]
    mx = max(sum(SCEN[s]) for s in scen)
    kw = {}
    if a.gdn_backend != "auto":
        kw["gdn_prefill_backend"] = a.gdn_backend
    t0 = time.time()
    llm = LLM(model=model, trust_remote_code=True, load_format="dummy", skip_tokenizer_init=True, max_model_len=max(mx, 4096) + 64,
              max_num_batched_tokens=mx + 64, max_num_seqs=32, enable_prefix_caching=False, enforce_eager=bool(a.eager),
              gpu_memory_utilization=a.gpu_mem, seed=0, **kw)
    boot = time.time() - t0
    try:
        desc = llm.apply_model(describe)[0]
    except Exception as ex:  # noqa: BLE001
        desc = dict(error=f"{type(ex).__name__}: {ex}"[:200])
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False)
    out = open(a.out, "a")
    import vllm
    meta = dict(kind="meta", model=model, arch=(cfg.get("architectures") or [None])[0], moe=bool(cfg.get("num_experts")), tiny=a.tiny,
                boot_s=round(boot, 1), torch=torch.__version__, vllm=vllm.__version__, gpu=torch.cuda.get_device_name(), eager=a.eager,
                desc=desc, gdn_backend_req=a.gdn_backend, policy=VG.POLICY, min_t=VG.MIN_T, gvm=VG.GVM, cap=VG.CAP,
                ninja_at_start=ninja0, path_stripped=stripped, ninja_at_llm=None if a.keep_ninja else "stripped",
                ninja_after=shutil.which("ninja"), prep_sha_ok=VG.STATS.get("prep_sha_ok"))
    print(json.dumps(meta), flush=True)
    out.write(json.dumps(meta) + "\n")
    modes = a.modes.split(",")
    g = torch.Generator().manual_seed(0)
    for s in scen:
        VG.reset()
        if a.deadline and time.time() > a.deadline:
            print("deadline: stop before", s, flush=True)
            break
        lens = SCEN[s]
        prompts = [dict(prompt_token_ids=torch.randint(10, 4000, (n,), generator=g).tolist()) for n in lens]
        rec = dict(kind="scen", scen=s, lens=lens if len(lens) <= 8 else f"{lens[0]}x{len(lens)}", T=sum(lens))
        VG.CHECK_SCALE = a.check_scale
        for cm in ([m for m in modes if m != "vllm"] if a.check else []):
            VG.MODE, VG.CHECK, VG.CHECK_FP32 = cm, True, a.check_fp32
            VG.STATS["check"].clear()
            VG.STATS["fp32_done"] = 0
            llm.generate(prompts, sp, use_tqdm=False)
            llm.generate(prompts, sp, use_tqdm=False)     # the second pass meets the reused / graphed path
            VG.CHECK = False
            ch = VG.STATS["check"]
            sfx = "_" + cm.replace(":", "_")
            rec["check_calls" + sfx] = len(ch)
            for f_ in ("o_rel", "state_rel", "o_rel_model", "state_rel_model", "gate_clamped"):
                rec[f"check_{f_}_max" + sfx] = max((c[f_] for c in ch), default=None)
            f32 = [c for c in ch if "fp32_pass" in c]
            if f32:
                rec["check_fp32" + sfx] = dict(n=len(f32), all_pass=all(c["fp32_pass"] for c in f32),
                                               err_orig=max(c["err_orig"] for c in f32), err_ours=max(c["err_ours"] for c in f32),
                                               st_err_orig=max(c["st_err_orig"] for c in f32), st_err_ours=max(c["st_err_ours"] for c in f32))
            rec["check_by_path" + sfx] = {p: max(c["o_rel"] for c in ch if c.get("path") == p) for p in {c.get("path") for c in ch}}
        times = {m: [] for m in modes}
        before = json.loads(json.dumps(VG.summary()))
        for m in modes:                                    # warm-up (JIT / plans / the shape's call object + graph)
            VG.MODE = m
            llm.generate(prompts, sp, use_tqdm=False)
            if m.startswith("ours"):
                llm.generate(prompts, sp, use_tqdm=False)
        CNT = ("calls", "ours", "fallback", "inplace", "copied", "graphed", "captured", "fresh", "rebuild", "eager", "l2", "l2_miss")
        per = {m: dict.fromkeys(CNT, 0) for m in modes}            # the timed calls' plugin counters, per mode
        for r in range(a.reps):
            for m in (modes if r % 2 == 0 else modes[::-1]):
                VG.MODE = m
                c0 = {k_: VG.STATS.get(k_, 0) for k_ in CNT}
                torch.cuda.synchronize()
                t = time.perf_counter()
                llm.generate(prompts, sp, use_tqdm=False)
                torch.cuda.synchronize()
                times[m].append((time.perf_counter() - t) * 1e3)
                for k_ in CNT:
                    per[m][k_] += VG.STATS.get(k_, 0) - c0[k_]
        rec["timed_counts"] = per
        after = VG.summary()
        rec.update({f"ms_{m}": round(statistics.median(v), 3) for m, v in times.items()})
        rec.update({f"ms_{m}_all": [round(x, 3) for x in v] for m, v in times.items()})
        for m in times:
            if m != "vllm" and "vllm" in times:
                rec[f"ratio_{m}_vllm"] = round(statistics.median(times[m]) / statistics.median(times["vllm"]), 4)
            if m.endswith(":l2") and m[:-3] in times:      # GDN L2: the A / B against the same mode with the prep (ours:l2 / ours)
                rec[f"ratio_{m}_{m[:-3]}"] = round(statistics.median(times[m]) / statistics.median(times[m[:-3]]), 4)
        for k_ in ("calls", "ours", "fallback", "prep_pooled", "prep_orig", "inplace", "copied", "fresh", "rebuild", "captured", "graphed",
                   "eager", "evicted", "prep_l2", "l2", "l2_fill", "l2_miss"):
            rec["d_" + k_] = (after.get(k_) or 0) - (before.get(k_) or 0)
        rec["d_fb"] = {k_: v_ - before["fb"].get(k_, 0) for k_, v_ in after["fb"].items() if v_ != before["fb"].get(k_, 0)}
        rec["d_l2fb"] = {k_: v_ - before["l2fb"].get(k_, 0) for k_, v_ in after["l2fb"].items() if v_ != before["l2fb"].get(k_, 0)}
        rec.update(arm=after.get("arm"), sg=after.get("sg"), gvm=after.get("gvm"), errors=VG.STATS["errors"][-3:], l2_ptrs=after.get("l2_ptrs"))
        print(json.dumps({k: v for k, v in rec.items() if not k.endswith("_all")}), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()
    out.write(json.dumps(dict(kind="stats", **VG.summary(), shapes=VG.STATS["shapes"], all_errors=VG.STATS["errors"][:20])) + "\n")
    out.close()


if __name__ == "__main__":
    main()
