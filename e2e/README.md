# e2e: the kernel inside real models

Measures what the KDA kernel buys inside the layers of real KDA models, at the shapes their serving stacks produce, against the
kernels those stacks ship. Also a first GDN timing point (Qwen3.5 / 3.6 shapes) before any GDN-specific code exists.

| file | what |
|---|---|
| `models.py` | the KDA models (Kimi-Linear-48B, Kimi-K3 / K3.1-Pro, GLM-5.3-Flash, AFM-4.5B-KDA, KDA-sigmoid-1.3B): dimensions, gate kind, checkpoint names; the per-call shapes (`CALLS`) |
| `ops.py` | one KDA prefill call through any backend on a layer's tensors: `ours` (routed arm), `fla` (`chunk_kda`), `fi:<backend>` (`flashinfer.recurrent_kda`); gate `lb`, `softplus`, or `softplus>lb` |
| `gate_remap.py` | softplus gate → `lb * sigmoid(z)` with z in bf16 (one elementwise pass): runs an unbounded-gate model on a bounded kernel |
| `sublayer.py` | the KDA sublayer (projections, short conv, gates, KDA, gated RMSNorm, o_proj) with heads split as TP splits them; times the layer and the KDA call per backend |
| `gdn_point.py` | GDN shapes (H_qk / H_v, GVA) through our KDA kernel with the gate broadcast over channels vs `flashinfer.chunk_gated_delta_rule` |
| `sweep.py` | the B200 sweeps (`SWEEPS`, chosen by `run_sweep.py --sweep` / `SWEEP=` on the box): which models × TP × calls, which backends |
| `precompile.py` | builds every CuTe kernel the sweep's `ours` cells need (any CUDA GPU, spoofed B200) into `stage/kda_b200_e2e_cache.tgz` |
| `run_sweep.py` | runs the sweep (G0, then the sublayers), one process per (model, TP), per-backend rerun if a process dies |
| `remote_e2e.sh` | the sweep on a rented B200: env, remap self-test, G0, sublayers, summary |
| `summarize.py` | the G0 and sublayer tables of an output dir |

## Gates

Kimi-Linear-48B and AFM-4.5B-KDA use an unbounded gate, `g = -exp(A_log) * softplus(g_raw + dt_bias)`. Our kernel, cuDNN FROST and
FlashInfer's small-batch kernels implement the bounded form `lb * sigmoid(exp(A_log) * (g_raw + dt_bias))`, lb = -5. Kimi-K3 / K3.1-Pro
and GLM-5.3-Flash are bounded at -5 in their configs, so our kernel runs their exact math.

For the unbounded models, `softplus>lb` clamps the gate at -5 and re-expresses it as `lb * sigmoid(z)` (`gate_remap.py`, timed as part
of the call). On Kimi-Linear-48B (4K and 16K documents, exact FP64 recurrence as reference) the clamp moves the KL by less than the
gap between shipped kernels: KL 0.00299 (clamped) and 0.00303 (clamped, bf16 z) against fla's 0.00309. Records carry `gate` and
`gate_exact`.

## Shapes

`ours` needs H to be a multiple of 8 except at routed small-H cells (H 1 / 2 / 4, one sequence). Other H (K3 at TP8 / TP16 = 12 / 6,
AFM 20 / 10) run with zero heads padded to the next multiple of 8; the padded heads' time is part of the number (`padded`). Cells
without a routed arm borrow the nearest one (`ops.resolve_spec`), so `ours` there is an untuned upper bound.

## Running

```bash
# any GPU, no B200: build the sweep's kernels, then a dry run (CuTe kernels are no-ops; numbers meaningless)
CUTE_DSL_ARCH=sm_100a python e2e/precompile.py stage/e2e stage/kda_b200_e2e_cache.tgz
CUTE_DSL_ARCH=sm_100a python e2e/run_sweep.py --dry --rounds 1 --reps 1 --out /tmp/e2e_dry --cache stage/kda_b200_cache.tgz

# B200
python e2e/run_sweep.py --out out/ --cache stage/kda_b200_cache.tgz,stage/kda_b200_e2e_cache.tgz

# FlashInfer contracts that matter (0.7.2.post1, B200):
#   fi:<b>          compact fp32 state + cu_seqlens (int64; int32 makes the packed cute-dsl prefill refuse CUDA graph capture)
#   fi:<b>/pool     the same state as an indexed pool (ssm_state_indices), the vLLM contract
#   fi:<b>/pool16   a bf16 pool: the unbounded softplus gate (lower_bound=None) runs only on bf16-state Cake modules
#   fi:<b>/pool16fx a bf16 pool and no cu_seqlens for one sequence: enables Cake's unbounded affine CP (H <= 16, T >= 8K)
#   <backend>@lb    run a softplus model through the same softplus>lb remap ours uses (e.g. fi:cudnn@lb)
python e2e/summarize.py out/

# one model, real weights
python e2e/sublayer.py --model kimi48 --weights <checkpoint dir> --tp 1,2,4,8 --calls chunk16k,chunk8k,mix8k --backends ours,fla,fi:auto
```

fla is imported from source (`PYTHONPATH=<flash-linear-attention>`); the sublayer modules (ShortConvolution, FusedRMSNormGated) and
`chunk_kda` come from it.

## Timing

Every backend's call is captured in a CUDA graph and replayed back to back. Each round builds, captures, times and discards every
backend in rotated order (capturing all backends first and alternating replays hit illegal memory accesses in an earlier harness,
traced to FlashInfer module-level state). Median of 7 rounds × 10 replays. `share` = KDA op time / (layer time − harness copies).
