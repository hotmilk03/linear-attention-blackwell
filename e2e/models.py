"""The KDA models of the end-to-end study: layer structure, gate kind, where their weights are, and the per-call shapes they produce.

Every model here uses the same KDA sublayer (fla's KimiDeltaAttention layout):
  q / k / v = conv4+SiLU(x W_{q,k,v})            H x 128 each
  g_raw     = (x F_a) F_b                        low rank 128 -> H x 128 (gate pre-activation)
  beta      = x W_b                              H logits
  o         = KDA(q, k, v, g_raw, beta; A_log, dt_bias, state)
  y         = (RMSNorm_gated(o, (x G_a) G_b [+ bias])) W_o
Only the names of the tensors in the checkpoints differ (NAMES)."""

MODELS = {
    "kimi48": dict(
        hf="moonshotai/Kimi-Linear-48B-A3B-Instruct", hidden=2304, H=32, gate="softplus",
        layers=27, kda_layers=[1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26],   # 1-based in config
        prefix="model.layers.{i}.self_attn.", names="kimi", out_bias=False, conv_silu=True,
        tp=(1, 2, 4, 8),          # vLLM recipe: TP 4 / 8; a B200 holds the bf16 weights at TP 1 / 2
        note="MoE 256 experts (8 + 1 shared) per layer, 7 MLA layers; 48B total, 3B active"),
    "kimi_k3": dict(
        hf="moonshotai/Kimi-K3 (and K3.1-Pro: same KDA layers)", hidden=7168, H=96, gate="lb",
        layers=93, kda_layers=None, n_kda=69,
        prefix="language_model.model.layers.{i}.self_attn.", names="kimi_fullg", out_bias=False, conv_silu=True,
        tp=(2, 4, 8, 16),         # vLLM profiles TP8 (H12) / TP16 (H6); H 12 / 6 are not multiples of 8 (our kernels pad to 16 / 8)
        note="gate_lower_bound -5 (bounded: our kernels run its exact math); full-rank output gate; 896 experts top-16; 24 MLA layers"),
    "glm53_flash": dict(
        hf="zai-org/GLM-5.3-Flash", hidden=4096, H=64, gate="lb",
        layers=45, kda_layers=None, n_kda=34,
        prefix="model.language_model.layers.{i}.self_attn.", names="kimi", out_bias=False, conv_silu=True,
        tp=(1, 2, 4, 8), note="gate_lower_bound -5; 288 experts top-8; 11 DSA layers"),
    "afm_kda": dict(
        hf="arcee-ai/AFM-4.5B-KDA (local copy)", hidden=2560, H=20, gate="softplus",
        layers=36, kda_layers=list(range(1, 37)),
        prefix="model.layers.{i}.self_attn.", names="fla", out_bias=True, conv_silu=True,
        tp=(1, 2, 4), note="dense, every layer KDA; H 20 is not a multiple of 8 (our kernels pad to 24 / 16 / 8)"),
    "kdasig13": dict(
        hf="openeurollm/kda-sigmoid-1.3B-100B", hidden=2048, H=16, gate="lb",
        layers=24, kda_layers=list(range(1, 25)),
        prefix="model.layers.{i}.attn.", names="fla", out_bias=True, conv_silu=False,
        tp=(1,), note="research model, bounded sigmoid gate (lb -5): the only one whose exact math our kernels run today"),
}

NAMES = {
    "kimi": dict(q="q_proj.weight", k="k_proj.weight", v="v_proj.weight", qc="q_conv1d.weight", kc="k_conv1d.weight",
                 vc="v_conv1d.weight", fa="f_a_proj.weight", fb="f_b_proj.weight", b="b_proj.weight", ga="g_a_proj.weight",
                 gb="g_b_proj.weight", gbb=None, on="o_norm.weight", o="o_proj.weight", A="A_log", dt="dt_bias"),
    "kimi_fullg": dict(q="q_proj.weight", k="k_proj.weight", v="v_proj.weight", qc="q_conv1d.weight", kc="k_conv1d.weight",
                       vc="v_conv1d.weight", fa="f_a_proj.weight", fb="f_b_proj.weight", b="b_proj.weight", ga=None,
                       gb="g_proj.weight", gbb=None, on="o_norm.weight", o="o_proj.weight", A="A_log", dt="dt_bias"),
    "fla": dict(q="q_proj.weight", k="k_proj.weight", v="v_proj.weight", qc="q_conv1d.weight", kc="k_conv1d.weight",
                vc="v_conv1d.weight", fa="f_proj.0.weight", fb="f_proj.1.weight", b="b_proj.weight", ga="g_proj.0.weight",
                gb="g_proj.1.weight", gbb="g_proj.1.bias", on="o_norm.weight", o="o_proj.weight", A="A_log", dt="dt_bias"),
}

K = 1024
# Per-call shapes (the lengths of the sequences packed into one KDA prefill call), from the serving defaults:
#   vLLM chunked prefill: max_num_batched_tokens 8192 (OpenAI server) / 16384 (offline LLM); a long prompt arrives as a series of
#   chunks that carry the state (h0); short prompts are packed together.  Long single calls (32K-128K) happen only with chunking
#   off (benchmarks, offline, training-style prefill).
CALLS = {
    "chunk8k": [8 * K],                                   # one 8K chunk of a long prompt (h0)
    "chunk16k": [16 * K],
    "chunk4k": [4 * K],
    "chunk2k": [2 * K],
    "pack8x1k": [1 * K] * 8,                              # SGLang-bench style: many ~1K prompts in one call
    "mix8k": [3000, 2048, 1200, 900, 600, 300, 100, 44],  # a mixed 8K batch (sums to 8192)
    "pack16x1k": [1 * K] * 16,
    "long32k": [32 * K],
    "long128k": [128 * K],
    # L1 (12-04): unaligned single prompts (a real prompt is rarely a multiple of 64; the routed B = 1 tables cover multiples of 64 only)
    "one2000": [2000],
    "one8100": [8100],
    "one16100": [16100],
}


def heads_per_gpu(model, tp):
    return MODELS[model]["H"] // tp
