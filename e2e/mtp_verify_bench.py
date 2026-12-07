#!/usr/bin/env python3
"""mtpv (12-05): lever (c) "MTP / speculative verify" -- cost model + B200 microbench of vLLM 0.33's GDN verify path.

Design + prior art: ksc/plan/e2e_share/MTP_VERIFY.md.  PREREG: results/mtpv/PREREG_MTPV.md.  Box phase: e2e/remote_mtpv.sh.

Sections (any subset, in this order; each one checks --deadline before every cell and skips what does not fit):

  --model        $0, no GPU, no torch: the bandwidth / FLOP model of one verify call and of one MTP decode step (tables of PREREG).
  --kernels      times the verify-path kernels at the model's shapes, CUDA graphs, L2-cold (rotating state slots), and reports
                 achieved bandwidth = model bytes / time and the fraction of the box's copy bandwidth:
                   cuda     vllm._custom_ops.fused_gdn_decode_post_conv_mtp  (vLLM 0.33's default MTP verify on CUDA: K=V=128, bf16,
                            T <= 8; reads the state of the last accepted token, stores the state after EVERY token into its own
                            pool slot = per-position rollback; gated RMSNorm fused)
                   triton   fused_sigmoid_gating_delta_rule_update            (vLLM's Triton fallback, same state traffic, core only)
                   tport    fused_gdn_decode_post_conv_mtp_triton             (the ROCm Triton port of `cuda`, same contract;
                            cross-check only unless named in --arms)
                   conv     causal_conv1d_update, spec form                   (runs before cuda / triton in vLLM's verify; its byte
                            count is an upper bound -- the token rows stay in L2 -- read its time, not its GB/s)
                   decode1  fused_recurrent_gated_delta_rule_packed_decode    (non-spec decode, T = 1: the reference per-token cost)
                   fi_pp    flashinfer gated_delta_rule_mtp, ssm_state_indices (FlashInfer, same per-position contract)
                   fi_ro    flashinfer gated_delta_rule_mtp, frozen state      (state read only, no rollback record: verify floor)
                   fi_rep   flashinfer gated_delta_rule_mtp, cache_replayssm   (SM100: frozen state + raw k/v/g/beta window, tcgen05 TF32 for T 4..8)
                   fi_cmt   flashinfer gated_delta_rule_replayssm_commit       (folds the accepted prefix into the FP32 checkpoint; 1 layer)
                 + bw_copy / bw_read (1 GiB torch copy / sum) as the achievable-bandwidth reference.
                 A first, small cell per row cross-checks the arms (outputs and stored / committed states) and records rel. diffs.
  --step         a whole MTP decode step of Qwen3.5 (dummy weights, eager, vLLM in-process): torch.profiler CUDA kernel time per
                 category (GDN verify core, GDN conv, GEMM, attention, MoE, other) over the decode steps only (a max_tokens=1 run
                 is subtracted), -> the verify share of the step that the model predicts.

  python e2e/mtp_verify_bench.py --model                                   # tables, any machine
  python e2e/mtp_verify_bench.py --kernels --step --out /root/fq/out/mtpv --deadline <epoch>
  python e2e/mtp_verify_bench.py --kernels --quick --step --step-model q35_0p8b --out /tmp/mtpv_smoke   # 5090 flow check

  Order of --kernels: device bandwidth, then every --rows row with vLLM's arms (a cross-check first), then the FlashInfer arms on
  --fi-rows (CuTe-DSL JIT, slowest, dropped first by the deadline).  5090 flow check (12-05): results/mtpv/smoke5090/.

Bytes model (per verify call, one GDN layer, per GPU; S = dk*dv*state bytes = 64 KiB FP32 / 32 KiB BF16 per (request, value head)):
  pp (vLLM / fla / FlashInfer scatter): B*HVl*S*(1+T)   read the accepted state once, write T states
  fi_ro: B*HVl*S                       replay verify (FlashInfer ReplaySSM, vLLM RecoverSSM): B*HVl*S + small window records
  commit (fold-every-commit): 2*B*HVl*S + window reads                fold-at-next-verify: 2*B*HVl*S        ring (deferred flush): ~B*HVl*S
  + activations (q, k, v, a, b, z, out: bf16) -- small.
"""
import argparse
import json
import math
import os
import pathlib
import statistics
import sys
import time

# ----------------------------------------------------------------------------------------------------------------------------
# configs.  [V] = read from a config.json: local HF_HOME (Qwen3.5-0.8B / 4B) or ksc/plan/mixed/<repo>.json (27B, 35B-A3B, 397B,
# Qwen3-Next-80B).  sb = SSM state bytes per element in vLLM 0.33: Qwen3.5 configs say mamba_ssm_dtype float32 (vLLM
# model_executor/models/config.py:953-966); Qwen3-Next has none -> "auto" = model dtype bf16 (mamba_utils.py:102-110).
# ----------------------------------------------------------------------------------------------------------------------------
CFG = {
    "q35_0p8b": dict(name="Qwen3.5-0.8B", hidden=1024, layers=24, n_lin=18, Hk=16, HV=16, nq=8, nkv=2, hd=256, ffn=3584,
                     vocab=248320, sb=4, tps=(1,)),
    "q35_4b": dict(name="Qwen3.5-4B", hidden=2560, layers=32, n_lin=24, Hk=16, HV=32, nq=16, nkv=4, hd=256, ffn=9216,
                   vocab=248320, sb=4, tps=(1,)),
    "q35_27b": dict(name="Qwen3.5-27B", hidden=5120, layers=64, n_lin=48, Hk=16, HV=48, nq=24, nkv=4, hd=256, ffn=17408,
                    vocab=248320, sb=4, tps=(1, 2)),
    "q35_35b": dict(name="Qwen3.5-35B-A3B", hidden=2048, layers=40, n_lin=30, Hk=16, HV=32, nq=16, nkv=2, hd=256, E=256, ek=8,
                    moe=512, shared=512, vocab=248320, sb=4, tps=(1,)),
    "qnext80b": dict(name="Qwen3-Next-80B-A3B", hidden=2048, layers=48, n_lin=36, Hk=16, HV=32, nq=16, nkv=2, hd=256, E=512,
                     ek=10, moe=512, shared=512, vocab=151936, sb=2, tps=(2,)),
    "q35_397b": dict(name="Qwen3.5-397B-A17B", hidden=4096, layers=60, n_lin=45, Hk=16, HV=64, nq=32, nkv=2, hd=256, E=512,
                     ek=10, moe=1024, shared=1024, vocab=248320, sb=4, tps=(8,)),
}
DK = DV = 128
CONVW = 4
# B200 (per GPU): HBM3e 8 TB/s, dense BF16 2.25 PFLOP/s, FP8 4.5 [P, NVIDIA datasheet]; FP32 CUDA-core ~148 SM x 128 lanes x 2 x
# ~1.95 GHz = 74 TFLOP/s [I]; L2 ~126 MB [P].
B200 = dict(bw=8.0e12, bf16=2.25e15, fp8=4.5e15, fp32=74e12, l2=126e6, sms=148)
FLOP_TOK_HEAD = 7 * DK * DV      # decay scale + S.k + rank-1 update + S.q (FMA = 2) ~ 115 kFLOP per (token, value head)  [I]

SCHEMES = {   # state passes per (request, value head) per step, in units of S, as a function of T (verify tokens per request)
    "pp": lambda T: 1 + T,        # vLLM 0.33 default: read accepted, write every position
    "commit": lambda T: 3,        # FlashInfer ReplaySSM fold-every-commit: verify read + commit read + write
    "fold": lambda T: 2,          # fold the accepted prefix at the next verify: read + write once
    "ring": lambda T: 1,          # deferred flush (ring of raw inputs, ReplaySSM / FlashInfer ucache style): ~read only
    "decode1": lambda T: 2,       # non-spec decode, T = 1
}


def mk(key, tp):
    c = dict(CFG[key])
    c["key"], c["tp"] = key, tp
    c["HVl"], c["Hkl"] = c["HV"] // tp, max(1, c["Hk"] // tp)
    c["nkvl"] = max(1, c["nkv"] // tp)
    c["n_att"] = c["layers"] - c["n_lin"]
    c["S"] = DK * DV * c["sb"]
    c["conv_dim"] = (2 * c["Hk"] * DK + c["HV"] * DV) // tp
    return c


def act_bytes(c, N, k_spec):
    """q, k, v, z, a, b in + out (bf16) + conv state rows, per GDN layer, N tokens."""
    per_tok = 2 * (2 * c["Hkl"] * DK + 3 * c["HVl"] * DV + 2 * c["HVl"])
    return N * per_tok


def verify_bytes(c, B, T, scheme):
    return B * c["HVl"] * c["S"] * SCHEMES[scheme](T) + act_bytes(c, B * T, T - 1)


def gemm_t(params, ntok, wb, hw):
    """time of reading `params` weights once and doing 2*ntok*params FLOPs."""
    peak = hw["bf16"] if wb >= 2 else hw["fp8"]
    return max(params * wb / hw["bw"], 2.0 * ntok * params / peak)


def moe_active(E, ek, ntok):
    return E * (1.0 - (1.0 - ek / E) ** ntok)


def step_model(c, B, k, L, scheme="pp", wb=2, hw=B200):
    """One MTP decode step on one GPU: target verify of N = B*(k+1) tokens + k MTP draft passes (pass 1 over N tokens as vLLM's
    proposer does after a verify, passes 2..k over B tokens).  Every component = max(bytes / BW, FLOP / peak); no overlap, no
    host gaps, no collectives (TP all-reduces are not in the model).  Returns component times (s)."""
    tp, h = c["tp"], c["hidden"]
    T = k + 1
    N = B * T
    t = {}
    # GDN layers: projections, core, conv
    p_lin = h * (2 * c["Hk"] * DK + 2 * c["HV"] * DV) + h * 2 * c["HV"] + c["HV"] * DV * h
    t["lin_proj"] = c["n_lin"] * gemm_t(p_lin / tp, N, wb, hw)
    by = verify_bytes(c, B, T, scheme)
    fl = N * c["HVl"] * FLOP_TOK_HEAD
    core_fp32 = scheme == "pp"          # vLLM's verify kernels are CUDA-core; the replay kernels use tcgen05
    t["lin_core"] = c["n_lin"] * max(by / hw["bw"], fl / hw["fp32"] if core_fp32 else 0.0)
    conv_b = B * c["conv_dim"] * (CONVW - 1 + k) * 2 * 2 + N * c["conv_dim"] * 2 * 2
    t["lin_conv"] = c["n_lin"] * conv_b / hw["bw"]
    # full-attention layers (attn_output_gate: q_proj is 2x)
    p_att = h * 2 * c["nq"] * c["hd"] / tp + 2 * h * c["hd"] * c["nkvl"] + c["nq"] * c["hd"] * h / tp   # KV heads replicate at tp > nkv
    t["att_proj"] = c["n_att"] * gemm_t(p_att, N, wb, hw)
    kv_tok = 2 * c["nkvl"] * c["hd"] * 2
    t["att_kv"] = c["n_att"] * B * L * kv_tok / hw["bw"]
    # FFN / MoE
    if c.get("E"):
        p_exp = 3 * h * c["moe"]
        p_fix = h * c["E"] + 3 * h * c["shared"] + h

        def ffn(ntok):
            byt = (p_fix + moe_active(c["E"], c["ek"], ntok) * p_exp) * wb / tp
            flp = 2.0 * ntok * (p_fix + c["ek"] * p_exp) / tp
            return max(byt / hw["bw"], flp / (hw["bf16"] if wb >= 2 else hw["fp8"]))
    else:
        def ffn(ntok):
            return gemm_t(3 * h * c["ffn"] / tp, ntok, wb, hw)
    t["ffn"] = c["layers"] * ffn(N)
    t["lm_head"] = gemm_t(h * c["vocab"] / tp, N, 2, hw)
    # MTP drafts: fc (2h -> h) + one full-attention decoder layer with the model's FFN / MoE + the shared lm_head
    mtp = 0.0
    for i in range(k):
        n = N if i == 0 else B
        mtp += gemm_t(2 * h * h / tp, n, wb, hw) + gemm_t(p_att, n, wb, hw) + B * L * kv_tok / hw["bw"] + ffn(n) \
            + gemm_t(h * c["vocab"] / tp, n, 2, hw)
    t["mtp"] = mtp
    return t


def share_row(c, B, k, L, wb=2):
    t = step_model(c, B, k, L, "pp", wb)
    tot = sum(t.values())
    out = dict(model=c["name"], tp=c["tp"], B=B, k=k, L=L, wb=wb, step_ms=tot * 1e3, core_ms=t["lin_core"] * 1e3,
               share=t["lin_core"] / tot, conv_share=t["lin_conv"] / tot,
               parts={kk: round(v * 1e3, 3) for kk, v in t.items()})
    for s in ("commit", "fold", "ring"):
        if s == "commit" and k + 1 < 3:
            continue
        ts = step_model(c, B, k, L, s, wb)
        out["gain_" + s] = 1.0 - sum(ts.values()) / tot
    return out


def model_tables(a):
    rows = []
    Bs, ks = (16, 64, 128, 256), (1, 2, 4, 8)
    print("## M1. one verify call, one GDN layer, per GPU: bytes (MB) and roofline time at 8 TB/s (us)\n")
    print("| model | TP | HV/GPU | state | B | " + " | ".join(f"k={k} pp MB / us" for k in ks) + " | ro (any k) us | commit us | fold us |")
    print("|---|---:|---:|---|---:|" + "---:|" * len(ks) + "---:|---:|---:|")
    for key in ("q35_27b", "q35_35b", "qnext80b", "q35_397b"):
        for tp in CFG[key]["tps"]:
            c = mk(key, tp)
            for B in Bs:
                cells = []
                for k in ks:
                    by = verify_bytes(c, B, k + 1, "pp")
                    cells.append(f"{by / 1e6:.0f} / {by / B200['bw'] * 1e6:.0f}")
                    rows.append(dict(kind="call", model=c["name"], tp=tp, B=B, k=k, T=k + 1,
                                     pp_bytes=by, pp_us=by / B200["bw"] * 1e6,
                                     ro_us=verify_bytes(c, B, k + 1, "ring") / B200["bw"] * 1e6,
                                     fp32_floor_us=B * (k + 1) * c["HVl"] * FLOP_TOK_HEAD / B200["fp32"] * 1e6))
                ro = B * c["HVl"] * c["S"] / B200["bw"] * 1e6
                print(f"| {c['name']} | {tp} | {c['HVl']} | {'fp32' if c['sb'] == 4 else 'bf16'} | {B} | " + " | ".join(cells)
                      + f" | {ro:.0f} | {2 * ro:.0f} | {2 * ro:.0f} |")
    print("\nFP32 CUDA-core floor of a pp call (7*dk*dv FLOP per token-head at 74 TFLOP/s) vs its bandwidth time: "
          "pp kernels stay bandwidth-bound by (1+T)*S / (T*115 kFLOP) * 74e12/8e12 = "
          + ", ".join(f"T={T}: x{(1 + T) * 65536 / (T * FLOP_TOK_HEAD) * 74e12 / 8e12:.1f}" for T in (2, 3, 5, 9))
          + " (FP32 state).  A replay verify (state read once) at T=9 needs 9*115k FLOP per 64 KiB: x"
          + f"{65536 / (9 * FLOP_TOK_HEAD) * 74e12 / 8e12:.2f} -> CUDA-core bound, hence tcgen05 in FlashInfer / vLLM RecoverSSM.\n")
    print("## M2. MTP decode step on one B200 (model): GDN verify core share (pp = vLLM 0.33) and the step gain of other schemes\n")
    print("| model | TP | B | k | ctx | step ms | GDN core ms | core share | conv share | gain commit | gain fold | gain ring |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in ("q35_27b", "q35_35b", "qnext80b", "q35_397b", "q35_4b"):
        for tp in CFG[key]["tps"]:
            c = mk(key, tp)
            for L in (8192, 32768):
                for B in (16, 64, 128, 256):
                    for k in (1, 2, 4):
                        r = share_row(c, B, k, L)
                        rows.append(dict(kind="step", **r))
                        if L == 32768 and k != 2:
                            continue
                        g = lambda s: f"{100 * r['gain_' + s]:.1f} %" if ("gain_" + s) in r else "-"
                        print(f"| {c['name']} | {tp} | {B} | {k} | {L // 1024}K | {r['step_ms']:.2f} | {r['core_ms']:.2f} | "
                              f"{100 * r['share']:.1f} % | {100 * r['conv_share']:.1f} % | {g('commit')} | {g('fold')} | {g('ring')} |")
    print("\nFP8 weights (same, wb = 1): core share at ctx 8K, k=2")
    for key in ("q35_35b", "qnext80b", "q35_397b"):
        for tp in CFG[key]["tps"]:
            c = mk(key, tp)
            print("  " + c["name"] + f" TP{tp}: " + ", ".join(
                f"B{B} {100 * share_row(c, B, 2, 8192, wb=1)['share']:.1f} %" for B in (16, 64, 128, 256)))
    if a.out:
        p = pathlib.Path(a.out + "_model.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=1))
        print(f"\n-> {p}")
    return rows


# ----------------------------------------------------------------------------------------------------------------------------
# GPU microbench
# ----------------------------------------------------------------------------------------------------------------------------
def left(a):
    return (a.deadline - time.time()) if a.deadline else 1e9


def emit(a, rec):
    rec["t"] = round(time.time(), 1)
    line = json.dumps(rec)
    print(line, flush=True)
    if a.out:
        with open(a.out + ("_step.jsonl" if rec.get("kind") == "step" or rec.get("section") == "step" else "_kernels.jsonl"), "a") as f:
            f.write(line + "\n")


def time_graph(torch, fns, rounds, reps):
    """fns: list of R zero-arg callables (rotating buffers).  Warm (compile) eagerly, capture one CUDA graph of all R calls,
    replay reps times per round; returns (us per call medians over rounds, 'graph' | 'eager')."""
    for f in fns:
        f()
    torch.cuda.synchronize()
    mode = "graph"
    g = None
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for f in fns:
                f()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for f in fns:
                f()
        torch.cuda.synchronize()
    except Exception as e:      # capture refused: time eagerly (launch overhead included; flagged)
        mode = "eager:" + type(e).__name__
        g = None
        torch.cuda.synchronize()
    run = g.replay if g is not None else (lambda: [f() for f in fns])
    run()
    torch.cuda.synchronize()
    out = []
    for _ in range(rounds):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            run()
        e1.record()
        e1.synchronize()
        out.append(e0.elapsed_time(e1) * 1e3 / reps / len(fns))
    return out, mode


def bw_ref(torch, a):
    n = (1 << 30) // 4
    x = torch.empty(n, dtype=torch.float32, device="cuda").normal_()
    y = torch.empty_like(x)
    us_c, _ = time_graph(torch, [lambda: y.copy_(x)], 5, 5)
    acc = torch.empty((), dtype=torch.float32, device="cuda")
    us_r, _ = time_graph(torch, [lambda: torch.sum(x, dim=0, out=acc)], 5, 5)
    copy = 2 * n * 4 / (statistics.median(us_c) * 1e-6)
    read = n * 4 / (statistics.median(us_r) * 1e-6)
    del x, y
    torch.cuda.empty_cache()
    return copy, read


class Cell:
    """All tensors of one (model, TP, B, T) cell; R replicas with disjoint pool slots (L2-cold rotation)."""

    def __init__(self, torch, c, B, T, R, state_dtype, need_rep):
        dev = "cuda"
        self.c, self.B, self.T, self.R = c, B, T, R
        H, HV = c["Hkl"], c["HVl"]
        self.H, self.HV = H, HV
        N = B * T
        self.N = N
        g = torch.Generator(device=dev)
        g.manual_seed(1234 + B * 31 + T)
        qkv_w = 2 * H * DK + HV * DV
        self.qkv_w = qkv_w
        # vLLM's layout: mixed_qkvz [N, qkv + z] and ba [N, 2 HV]; the op sees views (strided, as in forward_cuda)
        self.qkvz = [torch.randn(N, qkv_w + HV * DV, device=dev, dtype=torch.bfloat16, generator=g) for _ in range(R)]
        self.ba = [torch.randn(N, 2 * HV, device=dev, dtype=torch.bfloat16, generator=g) for _ in range(R)]
        self.A_log = torch.log(torch.empty(HV, device=dev).uniform_(1.0, 16.0, generator=g)).float()
        self.dt_bias = (torch.randn(HV, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        self.norm_w = torch.ones(DV, device=dev, dtype=torch.bfloat16)
        # pool: slot 0 = null; replica r: per-position slots 1 + r*B*T + [0, B*T), src slots for FlashInfer after them
        self.n_pp = R * B * T
        self.n_slots = 1 + self.n_pp + R * B
        self.state = torch.empty(self.n_slots, HV, DV, DK, device=dev, dtype=state_dtype)
        self.state.normal_(0.0, 0.05, generator=g)
        self.sidx = [(1 + r * B * T + torch.arange(B * T, device=dev, dtype=torch.int32)).view(B, T).contiguous()
                     for r in range(R)]
        self.src = [(1 + self.n_pp + r * B + torch.arange(B, device=dev, dtype=torch.int32)).contiguous() for r in range(R)]
        self.cu = torch.arange(0, N + 1, T, device=dev, dtype=torch.int32)
        self.acc = torch.randint(1, T + 1, (B,), device=dev, dtype=torch.int32, generator=g)
        self.out = torch.empty(N, HV, DV, device=dev, dtype=torch.bfloat16)
        # conv (SD layout: cache [slots, 3 + k, dim], kernels see the (dim, state_len) transpose)
        self.conv_cache = torch.randn(1 + R * B, CONVW - 1 + (T - 1), qkv_w, device=dev, dtype=torch.bfloat16, generator=g)
        self.conv_w = torch.randn(qkv_w, CONVW, device=dev, dtype=torch.bfloat16, generator=g) * 0.3
        self.conv_idx = [(1 + r * B + torch.arange(B, device=dev, dtype=torch.int32)).contiguous() for r in range(R)]
        # FlashInfer dense views [B, T, H, K] etc. (contiguous copies; FlashInfer's own contract)
        self.fq, self.fk, self.fv, self.fa, self.fb = [], [], [], [], []
        for r in range(R):
            m = self.qkvz[r][:, :qkv_w]
            self.fq.append(m[:, :H * DK].reshape(B, T, H, DK).contiguous())
            self.fk.append(m[:, H * DK:2 * H * DK].reshape(B, T, H, DK).contiguous())
            self.fv.append(m[:, 2 * H * DK:].reshape(B, T, HV, DV).contiguous())
            b, a_ = self.ba[r].chunk(2, dim=-1)
            self.fa.append(a_.reshape(B, T, HV).contiguous())
            self.fb.append(b.reshape(B, T, HV).contiguous())
        self.fout = torch.empty(B, T, HV, DV, device=dev, dtype=torch.bfloat16)
        if need_rep:
            P = self.n_slots
            self.rawv = torch.zeros(P, HV, T, DV, device=dev, dtype=torch.bfloat16)
            self.rawk = torch.zeros(P, H, T, DK, device=dev, dtype=torch.bfloat16)
            self.rg = torch.zeros(P, HV, T, device=dev, dtype=torch.float32)
            self.rbeta = torch.zeros(P, HV, T, device=dev, dtype=torch.float32)

    def views(self, r):
        m = self.qkvz[r]
        mixed_qkv, z = m.split([self.qkv_w, self.HV * DV], dim=-1)
        b, a_ = self.ba[r].chunk(2, dim=-1)
        return mixed_qkv, z.reshape(self.N, self.HV, DV), b, a_


def arm_fns(torch, mods, cell, arm):
    """R zero-arg callables for an arm, or raise NotImplementedError(reason)."""
    c, B, T, H, HV = cell.c, cell.B, cell.T, cell.H, cell.HV
    fns = []
    for r in range(cell.R):
        mixed_qkv, z, b, a_ = cell.views(r)
        if arm == "cuda":
            if T > 8 or not mods.get("cuda"):
                raise NotImplementedError("T > 8 or op not built")
            fns.append(lambda mixed_qkv=mixed_qkv, z=z, b=b, a_=a_, r=r: mods["cuda"](
                mixed_qkv=mixed_qkv, a=a_, b=b, A_log=cell.A_log, dt_bias=cell.dt_bias, state_indices=cell.sidx[r],
                cu_seqlens=cell.cu, num_accepted_tokens=cell.acc, state=cell.state, output_gate=z, norm_weight=cell.norm_w,
                out=cell.out, scale=DK ** -0.5, norm_eps=1e-6, output_gate_activation="silu"))
        elif arm == "tport":
            fns.append(lambda mixed_qkv=mixed_qkv, z=z, b=b, a_=a_, r=r: mods["tport"](
                mixed_qkv=mixed_qkv, a=a_, b=b, A_log=cell.A_log, dt_bias=cell.dt_bias, state_indices=cell.sidx[r],
                cu_seqlens=cell.cu, num_accepted_tokens=cell.acc, state=cell.state, output_gate=z, norm_weight=cell.norm_w,
                out=cell.out, scale=DK ** -0.5, norm_eps=1e-6, output_gate_activation="silu"))
        elif arm == "triton":
            q = mixed_qkv[:, :H * DK].reshape(1, cell.N, H, DK)
            k = mixed_qkv[:, H * DK:2 * H * DK].reshape(1, cell.N, H, DK)
            v = mixed_qkv[:, 2 * H * DK:].reshape(1, cell.N, HV, DV)
            bc, ac = b.contiguous(), a_.contiguous()
            fns.append(lambda q=q, k=k, v=v, bc=bc, ac=ac, r=r: mods["triton"](
                A_log=cell.A_log, a=ac, b=bc, dt_bias=cell.dt_bias, q=q, k=k, v=v, initial_state=cell.state,
                inplace_final_state=True, cu_seqlens=cell.cu, ssm_state_indices=cell.sidx[r], num_accepted_tokens=cell.acc,
                use_qk_l2norm_in_kernel=True))
        elif arm == "conv":
            cs = cell.conv_cache.transpose(-1, -2)
            fns.append(lambda mixed_qkv=mixed_qkv, r=r, cs=cs: mods["conv"](
                mixed_qkv, cs, cell.conv_w, None, "silu", conv_state_indices=cell.conv_idx[r], num_accepted_tokens=cell.acc,
                query_start_loc=cell.cu, max_query_len=T, validate_data=False))
        elif arm == "decode1":
            if T != 1:
                raise NotImplementedError("decode1 runs at T = 1")
            fns.append(lambda mixed_qkv=mixed_qkv, b=b, a_=a_, r=r: mods["decode1"](
                mixed_qkv=mixed_qkv, a=a_, b=b, A_log=cell.A_log, dt_bias=cell.dt_bias, scale=DK ** -0.5,
                initial_state=cell.state, out=cell.out.unsqueeze(1), ssm_state_indices=cell.sidx[r].view(-1),
                use_qk_l2norm_in_kernel=True))
        elif arm.startswith("fi_"):
            if cell.state.dtype != torch.float32 or not mods.get("fi_mtp"):
                raise NotImplementedError("FlashInfer MTP entry needs an FP32 pool")
            kw = dict(q=cell.fq[r], k=cell.fk[r], v=cell.fv[r], initial_state=cell.state, initial_state_indices=cell.src[r],
                      A_log=cell.A_log, a=cell.fa[r], dt_bias=cell.dt_bias, b=cell.fb[r], scale=DK ** -0.5, output=cell.fout,
                      use_qk_l2norm=True)
            if arm == "fi_pp":
                if T < 2:
                    raise NotImplementedError("T < 2")
                kw.update(ssm_state_indices=cell.sidx[r], disable_state_update=False)
            elif arm == "fi_ro":
                kw.update(disable_state_update=True)
            elif arm in ("fi_rep", "fi_cmt"):
                if T < 3 or not mods.get("sm100"):
                    raise NotImplementedError("ReplaySSM needs SM100 and T >= 3")
                kw.update(disable_state_update=True, cache_replayssm=True, replayssm_rawv=cell.rawv, replayssm_rawk=cell.rawk,
                          replayssm_g=cell.rg, replayssm_beta=cell.rbeta)
            if arm == "fi_cmt":
                ck = cell.state.unsqueeze(0)
                fns.append(lambda r=r, ck=ck: mods["fi_commit"](
                    ck, cell.rawv.unsqueeze(0), cell.rawk.unsqueeze(0), cell.rg.unsqueeze(0), cell.rbeta.unsqueeze(0),
                    cell.src[r], cell.acc, use_qk_l2norm=True, null_block_id=0))
            else:
                fns.append(lambda kw=kw: mods["fi_mtp"](**kw))
        else:
            raise NotImplementedError(arm)
    return fns


def arm_bytes(cell, arm):
    c, B, T = cell.c, cell.B, cell.T
    S, HV, H = c["S"], cell.HV, cell.H
    act = act_bytes(c, B * T, T - 1)
    win = B * T * (HV * DV * 2 + H * DK * 2 + HV * 8)
    if arm in ("cuda", "tport", "triton", "fi_pp"):
        return B * HV * S * (1 + T) + act
    if arm == "fi_ro":
        return B * HV * S + act
    if arm == "fi_rep":
        return B * HV * S + act + win
    if arm == "fi_cmt":
        return 2 * B * HV * S + win
    if arm == "decode1":
        return 2 * B * HV * S + act_bytes(c, B, 0)
    if arm == "conv":
        return B * c["conv_dim"] * (CONVW - 1 + T - 1) * 2 * 2 + B * T * c["conv_dim"] * 2 * 2
    return 0


def load_mods(torch, a):
    mods, notes = {}, {}
    try:
        from vllm import _custom_ops as ops
        if hasattr(torch.ops._C, "fused_gdn_decode_post_conv_mtp"):
            mods["cuda"] = ops.fused_gdn_decode_post_conv_mtp
        else:
            notes["cuda"] = "torch.ops._C.fused_gdn_decode_post_conv_mtp missing"
    except Exception as e:
        notes["cuda"] = repr(e)[:200]
    try:
        from vllm.third_party.flash_linear_attention.ops import (fused_sigmoid_gating_delta_rule_update,
                                                                fused_recurrent_gated_delta_rule_packed_decode)
        from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import fused_gdn_decode_post_conv_mtp_triton
        mods["triton"], mods["decode1"], mods["tport"] = (fused_sigmoid_gating_delta_rule_update,
                                                          fused_recurrent_gated_delta_rule_packed_decode,
                                                          fused_gdn_decode_post_conv_mtp_triton)
    except Exception as e:
        notes["triton"] = repr(e)[:200]
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
        mods["conv"] = causal_conv1d_update
    except Exception as e:
        notes["conv"] = repr(e)[:200]
    if not a.no_fi:
        try:
            from flashinfer.gdn_decode import gated_delta_rule_mtp, gated_delta_rule_replayssm_commit
            mods["fi_mtp"], mods["fi_commit"] = gated_delta_rule_mtp, gated_delta_rule_replayssm_commit
        except Exception as e:
            notes["fi"] = repr(e)[:200]
    cap = torch.cuda.get_device_capability()
    mods["sm100"] = cap[0] == 10
    return mods, notes


def rel(x, y):
    x, y = x.float(), y.float()
    return float((x - y).abs().max() / y.abs().max().clamp_min(1e-30))


def cross_check(torch, mods, c, a):
    """Small cell (B 4, T 4 or 3): arms against each other from identical pools; records rel. max diffs (no fail-fast)."""
    B, T = 4, 4
    res = dict(kind="check", model=c["name"], tp=c["tp"], B=B, T=T)
    try:
        cell = Cell(torch, c, B, T, 1, torch.float32 if c["sb"] == 4 else torch.bfloat16, need_rep=True)
        # every arm starts from the same pool contents; copy the accepted-position state into the FlashInfer src slots too
        # (vLLM's kernels read slot sidx[n, acc-1]; FlashInfer reads src[n])
        acc_slot = cell.sidx[0].gather(1, (cell.acc.long() - 1).view(-1, 1)).view(-1).long()
        cell.state[cell.src[0].long()] = cell.state[acc_slot]
        pool0 = cell.state.clone()
        got = {}
        for arm in ("cuda", "tport", "triton", "fi_pp", "fi_ro", "fi_rep"):
            cell.state.copy_(pool0)
            cell.out.zero_()
            cell.fout.zero_()
            try:
                ret = arm_fns(torch, mods, cell, arm)[0]()
            except NotImplementedError as e:
                res[arm] = "skip: " + str(e)
                continue
            except Exception as e:
                res[arm] = "error: " + repr(e)[:300]
                continue
            torch.cuda.synchronize()
            if arm in ("cuda", "tport"):
                o = cell.out.clone()
            elif arm == "triton":
                o = ret[0].reshape(cell.N, cell.HV, DV).clone()
            else:
                o = cell.fout.reshape(cell.N, cell.HV, DV).clone()
            pos = cell.state[cell.sidx[0].view(-1).long()].clone()      # the T per-position states
            got[arm] = (o, pos)
            if arm == "fi_rep" and mods.get("fi_commit"):
                try:
                    arm_fns(torch, mods, cell, "fi_cmt")[0]()
                    torch.cuda.synchronize()
                    got["fi_cmt"] = cell.state[cell.src[0].long()].clone()       # folded accepted state
                except Exception as e:
                    res["fi_cmt"] = "error: " + repr(e)[:300]
        if "cuda" in got and "tport" in got:
            res["cuda_vs_tport_out"] = rel(got["cuda"][0], got["tport"][0])
            res["cuda_vs_tport_states"] = rel(got["cuda"][1], got["tport"][1])
        for arm in ("fi_pp",):
            if arm in got and "triton" in got:
                res[arm + "_vs_triton_out"] = rel(got[arm][0], got["triton"][0])
                res[arm + "_vs_triton_states"] = rel(got[arm][1], got["triton"][1])
        for arm in ("fi_ro", "fi_rep"):
            if arm in got and "triton" in got:
                res[arm + "_vs_triton_out"] = rel(got[arm][0], got["triton"][0])
        if "cuda" in got and "triton" in got:
            res["cuda_vs_triton_states"] = rel(got["cuda"][1], got["triton"][1])
        if "fi_cmt" in got and "triton" in got:
            # triton stored h_t at sidx[n, t]; the committed state must equal h at the last accepted position
            pos = got["triton"][1].view(B, T, cell.HV, DV, DK)
            want = pos[torch.arange(B, device="cuda"), cell.acc.long() - 1]
            res["fi_cmt_vs_triton_state"] = rel(got["fi_cmt"], want)
        del cell
    except Exception as e:
        res["error"] = repr(e)[:300]
    torch.cuda.empty_cache()
    emit(a, res)


def bench_kernels(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.cuda.get_device_properties(0)
    mods, notes = load_mods(torch, a)
    copy, read = bw_ref(torch, a)
    emit(a, dict(kind="device", name=dev.name, sms=dev.multi_processor_count, cap=list(torch.cuda.get_device_capability()),
                 mem_gb=round(dev.total_memory / 2 ** 30, 1), bw_copy=copy, bw_read=read, arms=sorted(k for k in mods if mods[k]),
                 notes=notes))
    l2 = getattr(dev, "L2_cache_size", 0) or B200["l2"]
    rows = a.rows.split(",")
    Bs = [int(x) for x in a.B.split(",")]
    ks = [int(x) for x in a.k.split(",")]
    arms_main = [x for x in a.arms.split(",") if not x.startswith("fi_")]
    arms_fi = [x for x in a.arms.split(",") if x.startswith("fi_")]
    plan = []
    fiB = [int(x) for x in a.fi_B.split(",")]
    fik = [int(x) for x in a.fi_k.split(",")]
    fi_rows = [x for x in a.fi_rows.split(",") if x]
    # pass 1: vLLM's arms on every row (priority order; no JIT beyond Triton); pass 2: FlashInfer's arms on the FI rows (CuTe-DSL
    # compiles, ~10 s each on a cold cache: they go last so the deadline drops them, not the vLLM rows)
    for row in rows:
        key, tp = row.split("@")
        c = mk(key, int(tp))
        for B in Bs:
            plan.append((c, B, 1, ["decode1"]))
            for k in ks:
                plan.append((c, B, k + 1, arms_main))
    for row in fi_rows if arms_fi else []:
        key, tp = row.split("@")
        c = mk(key, int(tp))
        for B in fiB:
            for k in fik:
                plan.append((c, B, k + 1, arms_fi))
    checked = set()
    for c, B, T, arms in plan:
        if left(a) < 25:
            emit(a, dict(kind="skip", why="deadline", model=c["name"], tp=c["tp"], B=B, T=T, arms=arms))
            continue
        if (c["key"], c["tp"]) not in checked and T > 1 and not a.no_check:
            checked.add((c["key"], c["tp"]))
            cross_check(torch, mods, c, a)
        per_call = B * c["HVl"] * c["S"] * (1 + T)
        R = max(1, min(16, math.ceil(3 * l2 / per_call)))
        sdt = torch.float32 if c["sb"] == 4 else torch.bfloat16
        try:
            cell = Cell(torch, c, B, T, R, sdt, need_rep=any(x in ("fi_rep", "fi_cmt") for x in arms))
        except torch.OutOfMemoryError as e:
            emit(a, dict(kind="skip", why="oom", model=c["name"], tp=c["tp"], B=B, T=T))
            torch.cuda.empty_cache()
            continue
        for arm in arms:
            if left(a) < 15:
                break
            rec = dict(kind="arm", arm=arm, model=c["name"], tp=c["tp"], HV=c["HVl"], H=c["Hkl"],
                       state="fp32" if c["sb"] == 4 else "bf16", B=B, T=T, k=T - 1, R=R)
            t0 = time.time()
            try:
                fns = arm_fns(torch, mods, cell, arm)
                us, mode = time_graph(torch, fns, a.rounds, a.reps)
            except NotImplementedError as e:
                rec.update(status="skip", why=str(e))
                emit(a, rec)
                continue
            except Exception as e:
                rec.update(status="error", why=repr(e)[:400])
                emit(a, rec)
                torch.cuda.synchronize()
                continue
            med = statistics.median(us)
            by = arm_bytes(cell, arm)
            rec.update(status="ok", mode=mode, us=round(med, 2), us_all=[round(x, 2) for x in us], bytes=by,
                       gbps=round(by / (med * 1e-6) / 1e9, 1), frac_copy=round(by / (med * 1e-6) / copy, 3),
                       roof_us=round(by / B200["bw"] * 1e6, 2), wall_s=round(time.time() - t0, 1))
            emit(a, rec)
        del cell
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------------------
# whole decode step (vLLM in-process, dummy weights)
# ----------------------------------------------------------------------------------------------------------------------------
TEXT_CFG = {
    "q35_0p8b": dict(hidden_size=1024, intermediate_size=3584, num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2,
                     linear_num_value_heads=16, tie_word_embeddings=True, arch="Qwen3_5ForCausalLM", model_type="qwen3_5_text"),
    "q35_4b": dict(hidden_size=2560, intermediate_size=9216, num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4,
                   linear_num_value_heads=32, tie_word_embeddings=True, arch="Qwen3_5ForCausalLM", model_type="qwen3_5_text"),
    "q35_35b": dict(hidden_size=2048, num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2, linear_num_value_heads=32,
                    num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512,
                    router_aux_loss_coef=0.001, mlp_only_layers=[], tie_word_embeddings=False, arch="Qwen3_5MoeForCausalLM",
                    model_type="qwen3_5_moe_text"),
}
COMMON = dict(attention_bias=False, attention_dropout=0.0, attn_output_gate=True, dtype="bfloat16", eos_token_id=248044,
              full_attention_interval=4, head_dim=256, hidden_act="silu", initializer_range=0.02, linear_conv_kernel_dim=4,
              linear_key_head_dim=128, linear_num_key_heads=16, linear_value_head_dim=128, max_position_embeddings=262144,
              mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False, rms_norm_eps=1e-6, use_cache=True, vocab_size=248320,
              mamba_ssm_dtype="float32",
              rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25))

CATS = [("gdn_verify", ("gdn_decode_post_conv_mtp", "fused_sigmoid_gating_delta_rule_update", "_gdn_mtp_")),
        ("gdn_decode1", ("packed_decode",)),
        ("gdn_conv", ("causal_conv1d",)),
        ("gdn_prefill", ("chunk_", "gdn_prefill", "solve_tril", "kkt", "wy_", "chunk_gated")),
        ("attention", ("flash", "fmha", "attention", "attn", "paged", "xqa", "mla")),
        ("moe", ("moe", "expert", "topk", "routing", "fused_moe")),
        ("gemm", ("gemm", "nvjet", "cutlass", "xmma", "matmul", "cublas", "sm100_", "sm90_", "splitk")),
        ("norm_act", ("norm", "silu", "gelu", "act_and_mul", "rotary", "rope")),
        ("sampling", ("sample", "argmax", "softmax", "logit", "rejection", "top_k", "top_p", "gumbel"))]


def cat_of(name):
    n = name.lower()
    for cat, keys in CATS:
        if any(k in n for k in keys):
            return cat
    return "other"


def write_cfg(key, d):
    t = dict(COMMON)
    spec = dict(TEXT_CFG[key])
    arch, mt = spec.pop("arch"), spec.pop("model_type")
    t.update(spec)
    n = t["num_hidden_layers"]
    t["layer_types"] = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n)]
    t["architectures"], t["model_type"] = [arch], mt
    p = pathlib.Path(d)
    p.mkdir(parents=True, exist_ok=True)
    (p / "config.json").write_text(json.dumps(t, indent=1))
    return str(p)


def bench_step(a):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    from torch.profiler import ProfilerActivity, profile
    from vllm import LLM, SamplingParams
    key = a.step_model
    cdir = write_cfg(key, (a.out or "/tmp/mtpv") + f"_cfg_{key}")
    P, G = a.step_prompt, a.step_gen
    for B in [int(x) for x in a.step_B.split(",")]:
        for k in [int(x) for x in a.step_k.split(",")]:
            if left(a) < a.step_need:
                emit(a, dict(kind="skip", why="deadline", section="step", B=B, k=k))
                continue
            t0 = time.time()
            rec = dict(kind="step", model=key, B=B, k=k, prompt=P, gen=G)
            try:
                kw = dict(speculative_config=dict(method="mtp", num_speculative_tokens=k)) if k else {}
                llm = LLM(model=cdir, load_format="dummy", skip_tokenizer_init=True, enforce_eager=bool(a.step_eager),
                          max_model_len=P + G + 64, max_num_seqs=B, max_num_batched_tokens=max(8192, B * P + 64),   # prefill = one step (opshare rule)
                          gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=False, seed=0, **kw)
                rec["startup_s"] = round(time.time() - t0, 1)
                g = torch.Generator().manual_seed(0)
                prompts = [dict(prompt_token_ids=torch.randint(100, 200000, (P,), generator=g).tolist()) for _ in range(B)]
                sp1 = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False)
                spG = SamplingParams(max_tokens=1 + G, temperature=0.0, ignore_eos=True, detokenize=False)
                llm.generate(prompts, spG, use_tqdm=False)          # warm-up (Triton JIT, allocator)
                agg = {}
                walls = {}
                for tag, sp in (("p", sp1), ("pd", spG)):
                    torch.cuda.synchronize()
                    w0 = time.time()
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        o = llm.generate(prompts, sp, use_tqdm=False)
                        torch.cuda.synchronize()
                    walls[tag] = time.time() - w0
                    d = {}
                    for ev in prof.key_averages():
                        us = getattr(ev, "device_time_total", None)
                        if us is None:
                            us = getattr(ev, "cuda_time_total", 0)
                        if not us or ev.key.startswith("cuda"):      # runtime API rows, not kernels
                            continue
                        cat = cat_of(ev.key)
                        e = d.setdefault(ev.key, [cat, 0.0, 0])
                        e[1] += us
                        e[2] += ev.count
                    agg[tag] = d
                    if tag == "pd":
                        rec["out_tokens"] = sum(len(x.outputs[0].token_ids) for x in o)
                # decode-only = pd - p, per kernel then per category
                cats, kern = {}, {}
                for name, (cat, us, cnt) in agg["pd"].items():
                    us0, cnt0 = (agg["p"].get(name, [cat, 0.0, 0])[1:])
                    dus, dcnt = us - us0, cnt - cnt0
                    if dus <= 0:
                        continue
                    cats[cat] = cats.get(cat, 0.0) + dus
                    kern[name] = (cat, round(dus, 1), dcnt)
                tot = sum(cats.values())
                n_lin = sum(1 for i in range(TEXT_CFG[key]["num_hidden_layers"]) if (i + 1) % 4 != 0)
                ver = [v for n_, v in kern.items() if v[0] == "gdn_verify"]
                n_ver = sum(v[2] for v in ver)
                rec.update(decode_gpu_ms=round(tot / 1e3, 2), wall_p_s=round(walls["p"], 3), wall_pd_s=round(walls["pd"], 3),
                           shares={c_: round(v / tot, 4) for c_, v in sorted(cats.items(), key=lambda x: -x[1])},
                           # eager runs many unfused elementwise kernels ("other") that a compiled / graphed engine fuses away
                           shares_ex_other={c_: round(v / max(1e-9, tot - cats.get("other", 0.0)), 4)
                                            for c_, v in sorted(cats.items(), key=lambda x: -x[1]) if c_ != "other"},
                           verify_launches=n_ver, steps_est=round(n_ver / max(1, n_lin), 1),
                           top=sorted(([n_[:90], *v] for n_, v in kern.items()), key=lambda x: -x[2])[:25])
                if rec["steps_est"]:
                    rec["gpu_ms_per_step"] = round(tot / 1e3 / rec["steps_est"], 3)
                    rec["wall_ms_per_step"] = round((walls["pd"] - walls["p"]) * 1e3 / rec["steps_est"], 3)
                cm = mk(key, 1)
                pr = share_row(cm, B, max(k, 1), P + G // 2) if k else None
                if pr:
                    rec["model_share"] = round(pr["share"], 4)
                    rec["model_step_ms"] = round(pr["step_ms"], 3)
                del llm
            except Exception as e:
                import traceback
                rec["error"] = repr(e)[:500]
                rec["tb"] = traceback.format_exc()[-1500:]
            rec["wall_s"] = round(time.time() - t0, 1)
            emit(a, rec)
            try:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="store_true", help="print the cost-model tables ($0, no GPU)")
    ap.add_argument("--kernels", action="store_true")
    ap.add_argument("--step", action="store_true")
    ap.add_argument("--out", default="", help="output prefix: <out>_kernels.jsonl, <out>_model.json")
    ap.add_argument("--deadline", type=float, default=0, help="epoch seconds; cells that do not fit are skipped and recorded")
    ap.add_argument("--rows", default="q35_35b@1,q35_27b@1,qnext80b@2,q35_397b@8,q35_27b@2", help="priority order")
    ap.add_argument("--B", default="16,64,128,256")
    ap.add_argument("--k", default="1,2,4,7,8", help="draft tokens; T = k + 1 verify tokens per request")
    ap.add_argument("--arms", default="cuda,triton,conv,fi_pp,fi_ro,fi_rep,fi_cmt")
    ap.add_argument("--fi-rows", default="q35_35b@1")
    ap.add_argument("--fi-B", default="64,256")
    ap.add_argument("--fi-k", default="2,4,7")
    ap.add_argument("--no-fi", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="5090 flow check: one row, B 16 / 64, k 1 / 4, rounds 2")
    ap.add_argument("--step-model", default="q35_4b", choices=sorted(TEXT_CFG))
    ap.add_argument("--step-B", default="64")
    ap.add_argument("--step-k", default="3,0", help="draft tokens per step; 0 = no speculation (reference)")
    ap.add_argument("--step-prompt", type=int, default=1024)
    ap.add_argument("--step-gen", type=int, default=48)
    ap.add_argument("--step-need", type=float, default=150, help="seconds left needed to start one step config")
    ap.add_argument("--step-eager", type=int, default=1, help="1: enforce_eager (fast start); 0: compiled + CUDA graphs")
    ap.add_argument("--gpu-mem", type=float, default=0.6)
    a = ap.parse_args()
    if a.quick:
        a.rows, a.B, a.k, a.rounds, a.reps = "q35_35b@1", "16,64", "1,4", 2, 5
        a.fi_rows, a.fi_B, a.fi_k = "q35_35b@1", "16", "4"
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.model or not (a.kernels or a.step):
        model_tables(a)
    if a.kernels:
        bench_kernels(a)
    if a.step:
        bench_step(a)


if __name__ == "__main__":
    main()
