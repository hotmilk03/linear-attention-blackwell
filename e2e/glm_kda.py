"""Route GLM-5.3-Flash's KDA prefill (vLLM 0.33.0) through the plugin's ours path (e2e/vllm_kda.py, unchanged).  mtpab, 12-06.

Why a second patch site.  vllm_kda.install() replaces vllm.models.kimi_k3.nvidia.ops.third_party.kda.chunk_kda_with_fused_gate (Kimi-Linear,
Kimi-K3).  GLM-5.3-Flash has its own layer, vllm/models/glm5next/common/kda.py `Glm5NextLinearAttention`:
  - it binds `chunk_kda_with_fused_gate` from vllm.models.glm5next.{nvidia,amd}.ops.third_party.kda at import (:52-61), so the Kimi patch
    never reaches it;
  - for this bounded-gate model (`linear_lower_bound` -5) on SM 9x / 10x / 12x with bf16 and head dim 128 it does not call that Triton op at
    all: `_resolve_kda_prefill_backend` (:137-160) picks FlashKDA, and `_forward` (:702-725) calls the method `self._flashkda_prefill(q, k,
    v, g = raw gate, beta = raw logits, initial_state, cu_seqlens, out, checkpoint, ...)` -> (out, final_state) (:385-451).
  That method's contract is the plugin's: raw gate g with the layer's A_log / dt_bias and lower bound -5 (gate = lb * sigmoid(exp(A_log) *
  (g + dt_bias)), FlashKDA :400-405), raw beta (sigmoid in the kernel), q / k L2-normalised in the kernel, scale D^-1/2, a gathered compact
  fp32 [N, H, D, D] initial state, varlen cu_seqlens, output written into `out` when given (else a buffer the caller copies from).  So the
  class method is patched (instances see it at once) and its arguments are handed to vllm_kda.patched, which runs MODE ('vllm' never gets
  here: the original FlashKDA runs).  Everything after it (the plugin's split of 1-token sequences, the v3 cache with per-layer A / dt
  refresh, the CHECK reference = vLLM's Triton chunk op on the same gate) is vllm_kda's, unchanged.

Not routed (the original FlashKDA runs, counted in STATS):
  - checkpoint is not None: prefix-caching checkpoints (FlashKDAPrefillCheckpointExporter); the ablation runs with prefix caching off;
  - the layer's backend is 'triton' (additional_config kda_prefill_backend): GLM's Triton call passes a pre-sigmoided fp32 beta and
    safe_gate (:726-745), a different contract; not patched.
MODE 'ref' (fla, any GPU) ignores A_log / dt_bias (vllm_kda._ref_call): here the gate is folded first, g' = exp(A_log) (g + dt_bias) with
A = dt = 0, so the reference computes lb * sigmoid(g') = the model's gate (fp32 -> bf16 rounding of g').

Spec decode (MTP).  Draft-verify tokens never reach this method: `_forward` sends them to the Triton `fused_recurrent_kda` with per-position
state indices (:666-690) in both arms; only non-spec tokens of a step with a prefill arrive here (gdn_attn.py reclassifies non-spec 1-token
decodes as prefills when spec decodes exist, :426-430).

  install()   patch Glm5NextLinearAttention._flashkda_prefill (also runs vllm_kda.install(): _ORIG, the split's ops)
  STATS       glm_calls, glm_routed, glm_orig (MODE vllm), glm_ckpt (checkpoint -> original), glm_tokens"""
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import vllm_kda as VK  # noqa: E402

STATS = dict(glm_calls=0, glm_routed=0, glm_orig=0, glm_ckpt=0, glm_tokens=0, glm_seqs_max=0)
_ORIG = [None]


def _fold_gate(g, A_log, dt_bias, H, D):
    """g' = exp(A_log) * (g + dt_bias) in fp32 -> bf16 (MODE 'ref' only: fla's reference takes A = dt = 0)"""
    a = torch.exp(A_log.reshape(H).float()).view(1, 1, H, 1)
    return (a * (g.float().reshape(1, -1, H, D) + dt_bias.reshape(1, 1, H, D).float())).to(torch.bfloat16)


def flashkda_prefill(self, q, k, v, g, beta, initial_state, cu_seqlens, out, checkpoint=None, raw_qkv=None, conv_state=None,
                     recurrent_state=None):
    STATS["glm_calls"] += 1
    if VK.MODE == "vllm":
        STATS["glm_orig"] += 1
        return _ORIG[0](self, q, k, v, g, beta, initial_state, cu_seqlens, out, checkpoint=checkpoint, raw_qkv=raw_qkv,
                        conv_state=conv_state, recurrent_state=recurrent_state)
    if checkpoint is not None:
        STATS["glm_ckpt"] += 1
        return _ORIG[0](self, q, k, v, g, beta, initial_state, cu_seqlens, out, checkpoint=checkpoint, raw_qkv=raw_qkv,
                        conv_state=conv_state, recurrent_state=recurrent_state)
    H, D = q.shape[2], q.shape[3]
    A_log, dt = self.A_log, self.dt_bias
    if VK.MODE == "ref":
        g = _fold_gate(g, A_log, dt, H, D)
        A_log, dt = torch.zeros(H, device=q.device), torch.zeros(H * D, device=q.device)
    STATS["glm_routed"] += 1
    STATS["glm_tokens"] += int(q.shape[1])
    STATS["glm_seqs_max"] = max(STATS["glm_seqs_max"], int(cu_seqlens.numel()) - 1)
    o, fin = VK.patched(q, k, v, g, beta, A_log, dt, initial_state=initial_state, output_final_state=True,
                        lower_bound=float(self.kda_lower_bound), use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens, out=out)
    return o, fin


def install():
    VK.install()
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention as L
    if _ORIG[0] is None:
        _ORIG[0] = L._flashkda_prefill
        L._flashkda_prefill = flashkda_prefill
    return L


def reset():
    VK.reset()
