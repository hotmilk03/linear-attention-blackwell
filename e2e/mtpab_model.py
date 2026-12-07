#!/usr/bin/env python3
"""mtpab (12-06, $0, no GPU, no torch): gain model of the 2x2 ablation {vllm, ours} x {MTP off, MTP on} on GLM-5.3-Flash.

Plan: ksc/plan/e2e_share/MTP_ABLATION.md.  PREREG: results/mtpab/PREREG_MTPAB.md.  Driver: e2e/mtp_ablation.py.  Box: e2e/remote_mtpab.sh.

  python e2e/mtpab_model.py [--draws 200] [--targets s16,s45,tp4] [--regimes eager,graph] [--k 3 --alpha 3.0] [--md out.md --json out.json]

Per cell (c concurrent requests, prompt P, output N), arm (vllm = FlashKDA, ours) and MTP setting: TTFT, TPOT (= (E2EL - TTFT) / (N - 1)),
E2EL, output tokens / s, the share of our saving in E2EL, from a closed-loop simulation of vLLM's chunked-prefill scheduler whose step time
is max-like(GPU, host).
Targets (per GPU; all are one TP4 rank: KDA H16, DSA 16 heads, MoE 288 x 512 FP8, vocab / 4):
  s16  the box stand-in: 16 layers (12 KDA + 4 DSA, every MLP MoE) + the MTP layer, no mHC, no all-reduce
       (e2e/mtp_ablation.py build-cfg --rank-of 4 --layers 16 --mlp-sparse 1 --mhc 0)
  s45  the full-depth stand-in (45 layers: 34 KDA + 11 DSA, 42 MoE + 3 dense) -- fits one B200 (82 GB) but boots too slowly for a vast box
  tp4  the real TP4 deployment: s45 + 2 all-reduces per layer + mHC (hc_mult 4)
Regimes (vLLM 0.33 breakable CUDA graphs, the default for Glm5Next: config/vllm.py:76-129, 842-857, compilation mode NONE):
  eager  decode / verify steps replay graphs; prefill / mixed steps above the largest capture size run eagerly -> host per decoder layer
         (MoE routing, projections, norms in Python) competes with GPU time (ksc/plan/e2e/INPLACE_IDLE.md: Kimi TP1 8K LA layers sit at
         the host / GPU boundary, GPU-only savings convert with f 0.25-0.9).  ours adds host per KDA call (plugin ~0.2-0.45 ms) where
         FlashKDA is one launch (~0.1 ms).
  graph  capture sizes include the prefill token counts (2048 / 8192): non-attention segments replay, only the eager breaks (KDA
         `_forward` incl. the prefill op, DSA attention) cost host -> GPU-bound.
Uncertain inputs have lo / mid / hi values (lo / hi = the corners that make our gain small / large); tables: median [p10, p90] over
--draws uniform draws of that box (one draw = every cell, so ratios and shifts keep their correlations).

Mechanism (vLLM 0.33.0 code, MTP_ABLATION.md section 1):
  - ours replaces only the prefill KDA op (Glm5NextLinearAttention._flashkda_prefill, the default FlashKDA for this bounded-gate model);
    decode and every spec-verify token run vLLM's Triton fused_recurrent_kda in BOTH arms -> pure decode / verify steps are the same code.
  - MTP on: target verify of (k + 1) tokens per request + k drafter passes (MTP layer = 1 DSA + 1 MoE decoder layer, no KDA, no mHC); the
    drafter's first pass runs over every token of the step, prefill chunks included (V2 TargetDependentARSpeculator.propose).
  - mixed steps: MTP off -> running decodes ride in the prefill op as 1-token sequences (plugin split rule 'fit'); MTP on -> they are spec
    rows and never reach the prefill op (gdn_attn.py spec / non-spec split).
  - plugin under serving: a new bucket key (padded lens, granule 64) builds a call object (3-5.5 ms host, MIX_SPLIT.md sections 6, 10);
    a new raw lens inside a known bucket only builds a pack map.

Inputs (measured, B200):
  KDA sublayer per layer (projections + conv + op + o-norm/gate + o-proj), GLM shapes, e2e10 results/e2e10/sub.jsonl (12-04, graph b2b):
    H16 FlashKDA 280.5 / 914.4 / 1750.2 us, ours 225.1 / 651.2 / 1211.9 us at 2K / 8K / 16K (one sequence);
    H32 FlashKDA 407.6 / 1381.8 / 2760.1, ours 347.7 / 1122.2 / 2204.2;  H8 FlashKDA 215.8 / 673.0 / 1291.6, ours 165.8 / 392.5 / 720.4.
  GPU-side calibration kappa (in-model GPU d / sublayer d): Kimi-48B TP1 8K 14.30 / (20 x 0.735) = 0.97, 16K 0.90; TP2 8K 10.24 /
    (20 x 0.454) = 1.13, 16K 0.93 (those TTFT deltas are eager, but the Kimi vLLM arm was GPU-bound: its op is 4 Triton kernels).
Everything else (MoE / DSA / host / bandwidth) is a parameter with a range, printed with the tables."""
import argparse
import json
import math

# ------------------------------------------------------------------------------------------------ the model (published config fields)
HID, VOCAB = 4096, 154880
E, TOPK, NSH, MOE_I, DENSE_I = 288, 8, 1, 2048, 12288
H_LIN, D = 64, 128
H_ATT, QLR, KVLR, QK_NOPE, V_HD, IDX_H, IDX_D, TOPK_ATT = 64, 1536, 512, 256, 256, 32, 128, 2048
FULL = dict(kda=34, dsa=11, moe=42, dense=3)


def params_total():
    """parameter count of the published GLM-5.3-Flash text model (+ MTP layer), from config.json fields (no weights read)"""
    exp = E * 3 * HID * MOE_I
    moe_layer = exp + NSH * 3 * HID * MOE_I + E * HID
    dense_layer = 3 * HID * DENSE_I
    kda = 3 * HID * H_LIN * D + H_LIN * D * HID + HID * H_LIN + 2 * (HID * D + D * H_LIN * D) + 3 * H_LIN * D * 4
    dsa = (HID * (QLR + KVLR) + QLR * H_ATT * QK_NOPE + KVLR * H_ATT * (QK_NOPE + V_HD) + H_ATT * V_HD * HID
           + QLR * IDX_H * IDX_D + HID * (IDX_D + IDX_H))
    emb = 2 * VOCAB * HID
    mtp = dsa + moe_layer + 2 * HID * HID
    tot = FULL["moe"] * moe_layer + FULL["dense"] * dense_layer + FULL["kda"] * kda + FULL["dsa"] * dsa + emb
    experts = (FULL["moe"] + 1) * (exp + NSH * 3 * HID * MOE_I) + FULL["dense"] * dense_layer
    return dict(total_b=tot / 1e9, with_mtp_b=(tot + mtp) / 1e9, experts_fp8_b=experts / 1e9, bf16_rest_b=(tot + mtp - experts) / 1e9,
                kda_layer_m=kda / 1e6, dsa_layer_m=dsa / 1e6, moe_layer_b=moe_layer / 1e9,
                active_b=(FULL["moe"] * (TOPK + NSH) * 3 * HID * MOE_I + FULL["dense"] * dense_layer + FULL["kda"] * kda
                          + FULL["dsa"] * dsa + emb / 2) / 1e9)


def fit_gpus():
    """weights per GPU in the checkpoint format (FP8 experts + BF16 rest) and what is left of a 179 GiB B200 at 0.9 utilisation"""
    p = params_total()
    w = p["experts_fp8_b"] * 1.0 + p["bf16_rest_b"] * 2.0
    return dict(weights_total_gb=round(w, 1),
                per_tp={tp: dict(weights_gb=round(w / tp, 1), left_gb=round(179 * 1.0737 * 0.9 - w / tp, 1)) for tp in (1, 2, 4, 8)})


# ------------------------------------------------------------------------------------------------ measured KDA sublayer (e2e10)
SUB = {
    16: dict(vllm=[(2048, 280.5), (8192, 914.4), (16384, 1750.2)], ours=[(2048, 225.1), (8192, 651.2), (16384, 1211.9)]),
    32: dict(vllm=[(2048, 407.6), (8192, 1381.8), (16384, 2760.1)], ours=[(2048, 347.7), (8192, 1122.2), (16384, 2204.2)]),
    8: dict(vllm=[(2048, 215.8), (8192, 673.0), (16384, 1291.6)], ours=[(2048, 165.8), (8192, 392.5), (16384, 720.4)]),
}


def kda_sub(H, arm, T):
    """us per KDA layer for prefill chunk(s) of T tokens: piecewise linear through the measured points; below 2K linear to a 40 / 30 us
    floor at T -> 0 (a guess; only small tail chunks of the load cells live there)"""
    pts = SUB[H][arm]
    if T <= pts[0][0]:
        f = 40.0 if arm == "vllm" else 30.0
        return f + (pts[0][1] - f) * T / pts[0][0]
    for (t0, u0), (t1, u1) in zip(pts, pts[1:]):
        if T <= t1:
            return u0 + (u1 - u0) * (T - t0) / (t1 - t0)
    (t0, u0), (t1, u1) = pts[-2], pts[-1]
    return u1 + (u1 - u0) * (T - t1) / (t1 - t0)


# ------------------------------------------------------------------------------------------------ parameters (lo / mid / hi)
PAR = {   # 'lo' = small gain for ours; 'hi' = large
    "lo": dict(kappa=0.85, kappa_short=0.6, bw=5.0e12, fp8=1.8e15, bf16=1.5e15, attn=1.0e15, dsa_fix=0.10, other_tok=0.40e-6,
               gap=0.05, host_layer=2.4e-3, host_flash=0.06e-3, host_plugin=0.45e-3, seg_kda=0.35e-3, seg_dsa=0.45e-3,
               host_fix=1.5e-3, softp=3.0, seg_dec=0.15e-3, fix_dec=0.9e-3, host_spec=1.15, host_draft=0.7e-3, kov_dec=1.5e-3,
               rebuild=5.5e-3, newmap=0.5e-3, mtp_pf_vis=1.0),
    "mid": dict(kappa=1.0, kappa_short=0.85, bw=6.0e12, fp8=1.4e15, bf16=1.2e15, attn=0.8e15, dsa_fix=0.08, other_tok=0.25e-6,
                gap=0.03, host_layer=1.8e-3, host_flash=0.08e-3, host_plugin=0.33e-3, seg_kda=0.25e-3, seg_dsa=0.30e-3,
                host_fix=1.0e-3, softp=4.0, seg_dec=0.10e-3, fix_dec=0.6e-3, host_spec=1.10, host_draft=0.4e-3, kov_dec=1.0e-3,
                rebuild=4.5e-3, newmap=0.25e-3, mtp_pf_vis=0.5),
    "hi": dict(kappa=1.10, kappa_short=1.1, bw=6.5e12, fp8=0.9e15, bf16=0.9e15, attn=0.6e15, dsa_fix=0.05, other_tok=0.15e-6,
               gap=0.02, host_layer=1.3e-3, host_flash=0.12e-3, host_plugin=0.22e-3, seg_kda=0.18e-3, seg_dsa=0.20e-3,
               host_fix=0.6e-3, softp=6.0, seg_dec=0.07e-3, fix_dec=0.4e-3, host_spec=1.0, host_draft=0.25e-3, kov_dec=0.6e-3,
               rebuild=3.0e-3, newmap=0.1e-3, mtp_pf_vis=0.0),
}
PAR_DOC = dict(
    kappa="GPU-side d / sublayer d for chunks >= 4K (Kimi calibration 0.90-1.13)", kappa_short="the same below 4K",
    bw="achieved HBM bandwidth (B/s)", fp8="FP8 block-scaled grouped GEMM throughput, MoE (FLOP/s)", bf16="BF16 GEMM, DSA projections",
    attn="sparse MLA + indexer", dsa_fix="ms per DSA layer per step, fixed", other_tok="s per token per 45 layers for norms / residual",
    gap="idle fraction left after the host / GPU max", host_layer="eager prefill: host s per decoder layer outside the KDA op call "
    "(Kimi TP1 eager: LA layer CPU 3.41 ms profiled, ~0.5 ms of it profiler; GLM merges q/k/v/b/f_a/g_a into one GEMM and one conv)",
    host_flash="host s of vLLM's _flashkda_prefill (workspace + contiguous + one launch)",
    host_plugin="host s of the plugin per KDA call (Kimi ours la_op CPU 481 us profiled, ~300 us of pure Python)",
    seg_kda="graph regime: host s of the KDA eager break (vLLM _forward around the op)", seg_dsa="graph regime: DSA eager break",
    host_fix="host s per step outside layers (scheduler, input prep, sampler)", softp="p of the soft max (G^p + H^p)^(1/p)",
    seg_dec="decode: host s per eager break per layer (breakable graph replay)", fix_dec="decode: fixed host s per step",
    host_spec="verify step host factor", host_draft="host s per drafter pass", kov_dec="decode GPU launch / tail overhead (s)",
    rebuild="ours: host s for a new bucket key (call object build + capture)", newmap="ours: host s for a new raw lens in a known bucket",
    mtp_pf_vis="fraction of the drafter's pass over the final prefill chunk inside TTFT (V2 starts the sampled-token D2H copy before "
    "propose(): 0 = hidden, 1 = serial)")

TARGETS = {   # layer counts per GPU and the TP4 extras
    "s16": dict(kda=12, dsa=4, moe=16, dense=0, tp4=False),
    "s45": dict(FULL, tp4=False),
    "tp4": dict(FULL, tp4=True),
}
TP = 4
HL = H_LIN // TP
EXP_B = 3 * HID * (MOE_I // TP) * 1.0
DENSE_B = 3 * HID * (DENSE_I // TP) * 1.0
KDA_PROJ_B = (3 * HID * HL * D + HL * D * HID + HID * HL + 2 * HID * D + 2 * D * HL * D) * 2.0
DSA_PROJ = (HID * (QLR + KVLR) + QLR * (H_ATT // TP) * QK_NOPE + KVLR * (H_ATT // TP) * (QK_NOPE + V_HD) + (H_ATT // TP) * V_HD * HID
            + QLR * IDX_H * IDX_D + HID * (IDX_D + IDX_H))
DSA_PROJ_B = DSA_PROJ * 2.0
HEAD_B = VOCAB // TP * HID * 2.0
EH_B = 2 * HID * HID * 2.0
STATE_B = HL * D * D * 4.0
KV_TOK_B = KVLR + 128 + 64


def touched(T):
    return E * (1 - (1 - TOPK / E) ** T) if T > 0 else 0.0


def moe_layer(T, p):
    return max((touched(T) + NSH) * EXP_B / p["bw"], T * (TOPK + NSH) * 2 * 3 * HID * (MOE_I // TP) / p["fp8"]) + 15e-6


def dense_layer(T, p):
    return max(DENSE_B / p["bw"], T * 2 * DENSE_B / p["fp8"]) + 10e-6


def dsa_layer(T, ctx, p):
    proj = max(DSA_PROJ_B / p["bw"], 2 * T * DSA_PROJ / p["bf16"])
    att = 2 * T * (H_ATT // TP) * min(ctx, TOPK_ATT) * (KVLR + KVLR) / p["attn"]
    idx = 2 * T * IDX_H * IDX_D * ctx / (2 * p["attn"])
    kv = T * min(ctx, TOPK_ATT) * KV_TOK_B / p["bw"] if T < 512 else 0.0
    return proj + att + idx + kv + p["dsa_fix"] * 1e-3


def other(T, p, nl):
    return T * p["other_tok"] * nl / 45 + 0.3e-3


def kda_decode_layer(n, T_each, p):
    return n * STATE_B * (1 + max(T_each, 1)) / p["bw"] + 6e-6


def kda_prefill(arm, chunks, p, nk):
    T = sum(chunks)
    if T == 0:
        return 0.0
    v = kda_sub(HL, "vllm", T)
    if arm == "vllm":
        return nk * v * 1e-6
    o = kda_sub(HL, "ours", T)
    kap = p["kappa"] if T >= 4096 else p["kappa_short"]
    d = (v - o) * kap * (1.0 if len(chunks) == 1 else 0.5)    # B > 1 routes: e2e10 pack16x1k / mix8k gains ~ half the B = 1 gain
    return nk * (v - d) * 1e-6


def soft(g, h, p):
    q = p["softp"]
    return (g ** q + h ** q) ** (1 / q)


def draft_pass(T, ctx, p):
    return moe_layer(T, p) + dsa_layer(T, ctx, p) + max(EH_B / p["bw"], T * EH_B / p["bf16"]) + HEAD_B / p["bw"] + other(T, p, 1) + 0.15e-3


def prefill_step(arm, chunks, ctx, n_dec, spec_k, p, tg, regime):
    """a step with prefill chunk(s) (+ n_dec running requests' decode / verify tokens): soft max of GPU and host"""
    nk, nd_, nm, nde = tg["kda"], tg["dsa"], tg["moe"], tg["dense"]
    nl = nk + nd_
    T = sum(chunks) + n_dec * (spec_k + 1)
    g = kda_prefill(arm, chunks, p, nk)
    if n_dec:
        g += nk * kda_decode_layer(n_dec, spec_k + 1, p)
    g += nm * moe_layer(T, p) + nde * dense_layer(T, p) + nd_ * dsa_layer(T, ctx, p) + other(T, p, nl) + HEAD_B / p["bw"]
    op_host = p["host_plugin"] if arm == "ours" else p["host_flash"]
    if regime == "eager":
        h = nl * p["host_layer"] + nk * op_host + p["host_fix"]
    else:
        h = nk * (p["seg_kda"] + op_host) + nd_ * p["seg_dsa"] + p["host_fix"]
    if spec_k:
        nreq = n_dec + len(chunks)
        g += draft_pass(T, ctx, p) + (spec_k - 1) * draft_pass(nreq, ctx, p)
        h += (p["host_layer"] + p["seg_dsa"] if regime == "eager" else p["seg_dsa"]) + spec_k * p["host_draft"]
    if tg["tp4"]:
        g += tp4_extra(T, p, nl)
        h += (2 * nl * 15e-6) if regime == "eager" else 0.0
    return soft(g, h, p) * (1 + p["gap"])


def decode_step(n, ctx, spec_k, p, tg):
    """a pure decode / verify step: graphs replay, the eager breaks (KDA _forward, DSA attention) cost host"""
    nk, nd_, nm, nde = tg["kda"], tg["dsa"], tg["moe"], tg["dense"]
    nl = nk + nd_
    T = n * (spec_k + 1)
    g = (nm * moe_layer(T, p) + nde * dense_layer(T, p) + nk * (KDA_PROJ_B / p["bw"] + kda_decode_layer(n, spec_k + 1, p))
         + nd_ * dsa_layer(T, ctx, p) + other(T, p, nl) + HEAD_B / p["bw"] + p["kov_dec"] * nl / 45)
    h = (nl * p["seg_dec"] + p["fix_dec"]) * (p["host_spec"] if spec_k else 1.0)
    if spec_k:
        g += spec_k * draft_pass(n, ctx, p)
        h += spec_k * p["host_draft"]
    if tg["tp4"]:
        g += tp4_extra(T, p, nl)
    return max(g, h)


def tp4_extra(T, p, nl):
    """the real TP4 terms the stand-ins lack: 2 all-reduces per layer of T x 4096 bf16 (NVLink5, ~0.9 TB/s bus) + mHC (hc_mult 4)"""
    by = T * HID * 2
    return 2 * nl * (2 * 3 / 4 * by / 0.9e12 + 18e-6) + nl * 2 * 1.5 * by * 4 / p["bw"] + nl * 2 * 4e-6


# ------------------------------------------------------------------------------------------------ closed-loop serving simulation
def simulate(arm, c, P, N, R, spec_k, alpha, p, tg, regime, budget=8192, max_seqs=64, lru=None):
    """vLLM-like scheduler: running decodes first (1 or k + 1 tokens each), then waiting / partial prompts FCFS in the remaining budget.
    A first token comes at the end of the step that finishes its prompt; with MTP each verify step yields alpha tokens on average.  ours:
    + p['rebuild'] for a bucket key (each chunk padded up to 64) not among the last 8, else + p['newmap'] for an unseen raw lens."""
    t = 0.0
    nxt, done, run, wait = 0, [], [], []
    lru = dict(keys=[], raw=set()) if lru is None else lru
    st = dict(n=0, mixed=0, rebuild=0)
    while len(done) < R:
        while len(run) + len(wait) < c and nxt < R:
            wait.append(dict(i=nxt, t0=t, left=P, ttft=None, out=0.0))
            nxt += 1
        dec = [r for r in run if r["ttft"] is not None]
        nd = len(dec)
        room = budget - nd * (spec_k + 1)
        chunks, fin = [], []
        for r in wait:
            if room <= 0 or nd + len(chunks) >= max_seqs:
                break
            take = min(r["left"], room)
            chunks.append(take)
            room -= take
            r["left"] -= take
            if r["left"] == 0:
                fin.append(r)
        hide = 0.0
        if chunks:
            dt = prefill_step(arm, chunks, P / 2, nd, spec_k, p, tg, regime)
            if arm == "ours":
                key = tuple(-(-x // 64) * 64 for x in chunks)
                if key in lru["keys"]:
                    lru["keys"].remove(key)
                    if tuple(chunks) not in lru["raw"]:
                        dt += p["newmap"]
                else:
                    dt += p["rebuild"]
                    st["rebuild"] += 1
                lru["keys"].append(key)
                del lru["keys"][:-8]
                lru["raw"].add(tuple(chunks))
            if spec_k and fin:
                hide = (1 - p["mtp_pf_vis"]) * draft_pass(chunks[-1], P / 2, p) * (1 + p["gap"])
            st["mixed"] += bool(nd)
        else:
            dt = decode_step(nd, P / 2 + N / 2, spec_k, p, tg)
        t += dt
        st["n"] += 1
        for r in dec:
            r["out"] += alpha if spec_k else 1.0
        for r in fin:
            r["ttft"] = t - hide - r["t0"]
            r["out"] = 1.0
            wait.remove(r)
            run.append(r)
        for r in [r for r in run if r["out"] >= N]:
            r["e2e"] = t - r["t0"]
            run.remove(r)
            done.append(r)
    ttft = sum(r["ttft"] for r in done) / len(done)
    e2e = sum(r["e2e"] for r in done) / len(done)
    return dict(ttft_ms=ttft * 1e3, tpot_ms=(e2e - ttft) / (N - 1) * 1e3, e2e_ms=e2e * 1e3, tok_s=R * N / t, wall_s=t, steps=st["n"],
                mixed_steps=st["mixed"], rebuilds=st["rebuild"], lru=lru)


CELLS = [   # name, c, P, N, R (the box cells: e2e/remote_mtpab.sh)
    ("c1_p8k_n64", 1, 8192, 64, 3),
    ("c1_p8k_n512", 1, 8192, 512, 2),
    ("c16_p2k_n256", 16, 2048, 256, 32),
    ("c32_p8k_n128", 32, 8192, 128, 64),
    ("c1_p32k_n128", 1, 32768, 128, 2),
]
K_SPEC, ALPHA = 3, 3.0


def run_one(p, tg, regime, alpha, k):
    res = {}
    for name, c, P, N, R in CELLS:
        for mtp in ("off", "on"):
            sk = k if mtp == "on" else 0
            for arm in ("vllm", "ours"):     # ours warmed up once per cell (its LRU), as the box warms every cell per mode
                warm = simulate(arm, c, P, N, min(R, 2 * c), sk, alpha, p, tg, regime)["lru"] if arm == "ours" else None
                res[(name, mtp, arm)] = simulate(arm, c, P, N, R, sk, alpha, p, tg, regime, lru=warm)
    return res


def derived(res, name):
    out = {}
    for mtp in ("off", "on"):
        v, o = res[(name, mtp, "vllm")], res[(name, mtp, "ours")]
        out[mtp] = dict(ttft_v=v["ttft_ms"], ttft_o=o["ttft_ms"], ttft_ratio=o["ttft_ms"] / v["ttft_ms"], dttft=v["ttft_ms"] - o["ttft_ms"],
                        tpot_v=v["tpot_ms"], tpot_ratio=o["tpot_ms"] / v["tpot_ms"], e2e_v=v["e2e_ms"], e2e_ratio=o["e2e_ms"] / v["e2e_ms"],
                        share=(v["e2e_ms"] - o["e2e_ms"]) / v["e2e_ms"], thr_ratio=o["tok_s"] / v["tok_s"], rebuilds=o["rebuilds"],
                        mixed=v["mixed_steps"])
    out["x"] = dict(mtp_tpot_speedup=out["off"]["tpot_v"] / out["on"]["tpot_v"], mtp_e2e_saving_ms=out["off"]["e2e_v"] - out["on"]["e2e_v"],
                    mtp_ttft_cost=out["on"]["ttft_v"] / out["off"]["ttft_v"],
                    share_gain=(out["on"]["share"] / out["off"]["share"]) if out["off"]["share"] > 1e-4 else float("nan"),
                    ratio_shift=out["on"]["ttft_ratio"] - out["off"]["ttft_ratio"], dttft_shift=out["on"]["dttft"] - out["off"]["dttft"])
    return out


def draw(rng):
    return {k_: PAR["lo"][k_] + (PAR["hi"][k_] - PAR["lo"][k_]) * rng.random() for k_ in PAR["mid"]}


def quant(xs, q):
    xs = sorted(x for x in xs if math.isfinite(x))
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def mc(tg, regime, alpha, k, n, seed=0):
    import random
    rng = random.Random(seed)
    mid = {name: derived(run_one(PAR["mid"], tg, regime, alpha, k), name) for name, *_ in CELLS}
    draws = []
    for _ in range(n):
        r = run_one(draw(rng), tg, regime, alpha, k)
        draws.append({name: derived(r, name) for name, *_ in CELLS})
    return mid, draws


def iv(draws, name, grp, f, nd=2, scale=1.0):
    xs = [d[name][grp][f] * scale for d in draws]
    return f"{quant(xs, 0.5):.{nd}f} [{quant(xs, 0.1):.{nd}f}, {quant(xs, 0.9):.{nd}f}]"


def table(draws):
    rows = ["| cell | MTP | TTFT vllm ms | TTFT ours ms | **TTFT ours ÷ vllm** | ΔTTFT ms | TPOT vllm ms | TPOT ours ÷ vllm | E2EL vllm ms "
            "| **our saving / E2EL (%)** | tok/s ours ÷ vllm |", "|" + "---|" * 11]
    for name, *_ in CELLS:
        for mtp in ("off", "on"):
            g = lambda f, nd=2, s=1.0: iv(draws, name, mtp, f, nd, s)   # noqa: E731
            rows.append(f"| {name} | {mtp} | {g('ttft_v', 1)} | {g('ttft_o', 1)} | {g('ttft_ratio', 3)} | {g('dttft', 1)} | {g('tpot_v')} "
                        f"| {g('tpot_ratio', 3)} | {g('e2e_v', 0)} | {g('share', 2, 100.0)} | {g('thr_ratio', 3)} |")
    rows += ["", "| cell | MTP TPOT speedup (vllm arm) | MTP saving / request ms (vllm arm) | TTFT MTP on ÷ off (vllm arm) "
             "| TTFT-ratio shift on − off | ΔTTFT shift on − off (ms) | **share on ÷ share off** |", "|---|---|---|---|---|---|---|"]
    for name, *_ in CELLS:
        g = lambda f, nd=2: iv(draws, name, "x", f, nd)   # noqa: E731
        rows.append(f"| {name} | {g('mtp_tpot_speedup')} | {g('mtp_e2e_saving_ms', 0)} | {g('mtp_ttft_cost', 3)} | {g('ratio_shift', 4)} "
                    f"| {g('dttft_shift', 2)} | {g('share_gain')} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--k", type=int, default=K_SPEC)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--targets", default="s16,tp4")
    ap.add_argument("--regimes", default="eager,graph")
    a = ap.parse_args()
    pt, fg = params_total(), fit_gpus()
    out = [f"# mtpab gain model (e2e/mtpab_model.py; k {a.k}, synthetic acceptance length {a.alpha}; median [p10, p90] over {a.draws} "
           "uniform draws of the parameter box)", "", "## model size (published config fields, no weights)", "",
           f"- total {pt['total_b']:.1f} B (+ MTP layer {pt['with_mtp_b']:.1f} B), active / token ≈ {pt['active_b']:.1f} B; experts (FP8 in the "
           f"checkpoint) {pt['experts_fp8_b']:.1f} B, BF16 rest {pt['bf16_rest_b']:.1f} B; per layer: KDA {pt['kda_layer_m']:.0f} M, DSA "
           f"{pt['dsa_layer_m']:.0f} M, MoE {pt['moe_layer_b']:.2f} B",
           f"- weights in the checkpoint format: {fg['weights_total_gb']} GB; per GPU at TP 1 / 2 / 4 / 8: "
           + ", ".join(f"{v['weights_gb']} GB (left at 0.9 util: {v['left_gb']} GB)" for v in fg["per_tp"].values()), "",
           "## parameters (mid; lo / hi = the corners that make our gain small / large)", ""]
    for k_, doc in PAR_DOC.items():
        out.append(f"- `{k_}` = {PAR['mid'][k_]:g} (lo {PAR['lo'][k_]:g}, hi {PAR['hi'][k_]:g}): {doc}")
    js = dict(params_total=pt, fit_gpus=fg, alpha=a.alpha, k=a.k, draws=a.draws, cells=CELLS, par=PAR, targets=TARGETS)
    for tgt in a.targets.split(","):
        for rg in a.regimes.split(","):
            mid, draws = mc(TARGETS[tgt], rg, a.alpha, a.k, a.draws)
            out += ["", f"## {tgt}, prefill {rg}", "", table(draws)]
            js[f"{tgt}|{rg}"] = dict(mid=mid, draws=draws)
    md = "\n".join(out)
    print(md)
    if a.md:
        open(a.md, "w").write(md + "\n")
    if a.json:
        json.dump(js, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
