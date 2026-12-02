# Notes: what was measured, what is closed, what is open

This file collects the findings behind the shipped kernel, so that nobody repeats a closed line. All numbers come from B200 (sm_100a).
They carry the name of the measurement round that produced them; the same names appear as provenance in `models/`. Ratios are
"arm / reference arm on the same box" (< 1 is faster) unless stated otherwise. "Chunk" means one 32-token chunk of one chain.

## 1. How the kernel spends its time

**Structure.** One chain CTA per head (or per CP piece) runs the serial chunk recurrence, keeping the FP32 state in TMEM. Everything
that does not depend on the state ("prep": gate scan, decay, KKT, the triangular solve, the u / w products) runs on *server* SMs. The
servers write one record per chunk into an L2 ring. Ring warps on the chain CTA ingest it. Short-H shapes split the sequence into
pieces (CP world), or map pieces onto heads (PH world).

**Chain step at the route level** (lz + RA, 1×8K, traced twins tr1 / hy1; legs are H-independent within 2 %):

| part | cycles / chunk |
|---|---:|
| tensor-core legs (MMA1-U exec, MMA4a → FIN) | ≈ 290–300 |
| CUDA-core hand-offs (FP32 → BF16 state image, U2 → R) | ≈ 360–370 |
| MMA issue (single in-order MMA warp) | ≈ 240 |
| waits (FIN → wake) | ≈ 120 |
| traced step | ≈ 1 017–1 029 (untraced ≈ 978) |

- MMA-only dependent latency: RA 623 cyc, k8 851 cyc (raw-PTX microbench hy2).
- Tensor-pipe occupancy: RA 417 cyc.
- The 16-bit A operand of the next MMA cannot be the FP32 accumulator. Every chunk therefore pays an FP32 → BF16 image of the state
  (tcgen05.ld, convert, tcgen05.st, then a fence plus an mbarrier to the MMA warp).
- **Every loop leg is critical** (inj1: spin injection into each leg gives slope ≈ 1 at H16). The halves of the loop are balanced,
  so moving work from one half to the other buys nothing.

**Prep record** (SRQH servers, 1×8K H32, server-alone):

- Cost: ≈ 2.10 µs·SM per record (3 275 cyc / record / SM).
- Content: ≈ 7.2 k warp instructions, ≈ 2.4 k smem wavefronts, ≈ 13.6 k MUFU lane-ops.
- A lone instance closes a record in 8.9 k cyc; five co-running instances take 16.4 k each (×1.85, smem / MIO contention).
- k-curve: C(k) = b + L/k, with b ≈ 1 840 cyc of shared issue / smem work and L/5 ≈ 1 440 cyc of exposed per-record latency at k = 5.

**Ring ingest** (sup1):

- Busy time per record: 3 906 cyc = acquire 116 + issue 554 + land 1 018 + consume 1 595 + rest 607.
- Five ring warps run in parallel, so the ring floor is S = 1.048 × busy / 5 ≈ 819 cyc / chunk.
- Bytes are nearly free: busy = 2 634 cyc fixed + 35.9 cyc / KB (KLN knock-out).

## 2. Ceiling table (`python models/ceiling.py`)

The model: T = I + L × max(zero-gap chain floor, ring floor, server supply), where L is the number of chunks per chain piece.

| level | what is added | traced step | zero-gap chain | ring | 1×8K H16 measured / route | ceiling / route |
|---|---|---:|---:|---:|---:|---:|
| L0s | stock chain, hybrid servers | 1 796 | 1 267 | 808 | 1.589 | 1.245 |
| L0 | k8 chain + WS1 | 1 404 | 977 | 808 | 1.270 | 0.977 |
| L1 | + RA (reassociation) | 1 124 | 792 | 813 | 1.096 | 0.867 |
| L2 | + lz (lazy decay) = **route** | 1 029 | 668 | 819 | 1.000 | 0.890 |
| L4 | + WDS (window DS), proxy | – | 776 | 861 | 0.967 | 0.946 |
| L5 | snapshot-free (R-KLS knock-out) | – | 623 | 819 | 0.907 | 0.887 |
| L8 | MMA-issue bound only | – | 417 | 0 | – | – |

- At the route level, 1×8K H16 non-CP is **ring-ingest bound**, not chain bound. Removing the snapshot entirely (L5) is worth only
  0.907–0.910. That is the floor for any snapshot trick.
- GPU-wide roofline (every unit at peak over 148 SMs): 1×8K H16 L2 ≈ 37 µs (smem-wavefront bound), against ≈ 154 µs measured.
  The gap is the serial chain, not throughput.
- The fixed cost per call is ≈ 20 µs (first-record START ≈ 9–10 µs plus the tail), which is 13 % of 8K H16.

## 3. Closed levers (do not re-open without a new reason)

**Chain step**

| lever | result | round |
|---|---|---|
| TF32 operands (read the FP32 master directly, no snapshot) | tf32 TS MMA ≈ 80–94 cyc / instr → ≈ 2 600 cyc / chunk (2.6× the step). B200 has no BF16-output MMA | hy2 |
| d_v split of the conversions | latency-bound: half-size pass 294 vs 281 cyc, U2→R 114 vs 114 | hy2 |
| snapshot TMEM shape | the route already uses the fastest r8 split; pass time = bytes per SMSP | hy2 |
| second MMA issuer | feasible (idle wg2 warps), ≈ 0: the compute arrive binds | dsw3 |
| epilogue-owned image (EWI) | R-EWI 1.029 | dsw5 |
| WAIT-LAST (hoist control instructions above the FIN wait) | 0.9997 / 1.004 / 0.998. Sample share ≠ exposed time | wl1 |
| balancing conversions across warpgroups of one SMSP group | +4.8 % | – |
| pair (2-SM) MMA | bit-identical latency to 1-SM | – |
| L2 prefetch of the chain's packets | slower everywhere (H16 neutral) | round 6 |
| 2nd fp32 master in TMEM | does not fit (TMEM fully allocated: 512 columns) | dsw5 |

**DS-W (lag-1 decoupled snapshot, the main small-H bet), closed.** Each round in order:

- **DWZ.** The proxy came out at 1.077 / 1.085 / 1.037 (8K H16 / 16K H16 / 8K H32) against a prediction of 0.89 / 0.90 / 0.98. The
  model left out the issue order of the single in-order MMA warp.
- **DWQ.** Moving waits and descriptor prep ahead of the u2 sync took DWZL from 1.032 to 0.999.
- **DS-W ceiling.** With the snapshot perfectly hidden (DWZL-DWQ-KLS), DS-W reaches 0.965 / 0.960. That is 6 points above the route's
  own snapshot-free floor (0.905).
- **Remaining overhead.** The lag-1 schedule itself costs +30 cyc. ncu shows +20.8 scalar-control instructions per chunk in the MMA
  warp's in-order stream, at ≈ 1.4 cyc each. G′R costs a further +16–24 cyc.
- **CTW.** Loop splitting with ×2 unroll is modelled at only 2–2.5 points (bound 0.962), so it stays unbuilt.

**Placement and fusion**

- **DS cost is MMA-warp issue, not bytes** (R52).
  - 4–16 KB of extra hot or cold bytes per chunk: +0 %.
  - Runtime ring descriptors built in the MMA warp: +14 %.
  - Two or more extra bulk copies (loader spill): +6 %.
- **In-SM fusion of prep into the chain CTA loses on B200.** Even kkt on 2 spare warps comes out bit-identical in time or slower.
  The old fused KDA lost because the solve latency sat on the chain path with 2 warps (7 800 vs 3 500 cyc / chunk). The hybrid
  instead pipelines 5 prep instances ahead with ≈ 20 prep warps.
- **Merging passes lost in 5 of 5 tries,** B200 included.

**Prep record** (the target was 2.10 → 1.33 µs·SM; closed for in-place work)

- **Queueing bound.** An exact MVA of the closed server network (`models/mva.py`) with the measured demands gives a best possible
  C(5) = 2 940 cyc. Measured: 3 318. The residual (13 %) is fork-join inside an instance: 4 warps on 4 SMSPs meeting at named
  barriers.
- **What the target needs.** Reaching 1.33 needs k ≥ 14 instances, or a 23–35 % cut in issue plus smem demand.
- **Calibrated removal prices** (cyc / record / SM; injection prices do not transfer to removal):

| op class removed | price |
|---|---|
| ALU | 0.14 |
| SHFL / MUFU | ≈ 0.10 |
| smem wavefront | 0.22–0.27 |
| smem instruction issue | 0.25–0.48 |

- **Built and measured, default-off, not adopted:**
  - RPH: record −1.3 %;
  - DN2, SPN, SPL: ≈ 0 each.
- **Rejected:**
  - DSMEM push;
  - moving the decoration to TMEM (dtm1, premise false: the per-op sums over-count by ×0.57).
- **Run value is small anyway.** Record → 0 gives H32 only 0.90–0.95, because the chain floor is 0.522 µs / chunk against a step of
  0.548–0.557. CP H16 is co-bound (supply 0.611 vs chain 0.597 µs / step).
- **Already shipped:** SRQH servers at H32 (srq1), −2 … −3 % at run level.

**Accuracy forms**

- **RA wins on the hybrid** (R50 / R51): 0.845 at 8K H16, 0.827 at H32.
  - It removes the d_v conversion (98 cyc), MMA3 (93 cyc) and one hand-off.
  - It costs +13–18 % server prep, so it is routed off where servers bind (H ≳ 40).
  - It lost on 9-29 only because the in-SM prep had no free warpgroup.
- **The lz lazy-decay frame** cuts the decay read-modify-write on 4 of 5 chunks: step −8.5 %, as modelled.

## 4. Open candidates (none started)

| id | idea | first step | decision rule |
|---|---|---|---|
| RW | k8's MMA3 folded into the R consumers (W″ = bf16(inv′ᵀKʳ), A″ = G·inv′). The chain loop stays identical to RA. FP64 emulation O 1.06 / S 1.08 × k8. Record −3.5 % vs RA + lz; ring record 35.4 → 27.2 KB, which enables a 6th server instance | build | run H32 0.9907 (modelled), CP 0.993–0.998, H42–44 0.945, B > 1 0.91–0.95 |
| LR-T | u / w on the chain CTA's tensor cores | ≈ $0.35 injection: chain slowdown δ_c | adopt if δ_c(H16) ≤ 1.5 %; close if > 3 % |
| FJ | warp decoupling inside a server instance (fewer named barriers) | $0 model | attacks the 13 % fork-join residual |
| CH-1 | fixed ≈ 20 µs per call | $0 decomposition | affects every shape |
| CH-2 | H16 ring-ingest floor: 2 ring warps / instance (SPL, built, never measured on the route); record-byte cuts | ≈ $0.35 | non-CP H16 ceiling 0.89 |
| CH-3 | CP overheads: correction 10.4 µs fixed + 4.1 TB/s; 3–4 µs per piece | $0 model | why CP N = 2 is 0.80, not 0.5 |
| CH-4 | C = 64 chunks: serial MMA stages per token ×0.695; needs ≤ 72 KB records | $0 model | the only single-chain lever below the MMA floor |
| CH-5 | d_k split across SMs with a per-chunk DSMEM reduction | $0 model | reduction cost unmeasured |
| P41_ port | the CP-H layout onto `persistent` | $0 gate + one rental | retires `persistent_cph` (H4 2K / 4K) |

**Best modelled prep stack:** ≈ 1.43 µs·SM (−22 %). It combines in-place −6 %, LR-T −10 % and K6 −7 % (a 6th server instance,
which needs a stage ≤ 34 KB). It is a 3–4 week build.

## 5. Measurement rules learned the hard way

- **Same box, same process, rotated order.**
  - A fixed order inside a round biased later arms by +10–13 % at 16×4K.
  - Compare only pairs timed in the same rental, and rotate the arm order each round.
- **Graph both sides or neither.** Timing one side with events and the other with a CUDA graph creates ≈ 160 µs differences per call.
  A Python launch path alone floors at ≈ 70 µs per call.
- **Untraced knock-out arms decide; traced twins only explain.**
  - clock64 traces inflate the chain period by ≈ 25 %, and lag-1 bodies amplify 3 stamps ≈ 10×.
  - Use legs from a traced twin only if the twin is within ±2 % of the untraced arm.
- **Ablation marginals are not shares.** Their sum exceeds the total because the run is max(chain, prep).
- **Expensive is not bottleneck.** A unit at 59 % busy can still be off the critical path. Sample share ≠ exposed time.
- **Model before build.** Build a lever only after a model predicts its gain and mechanism. Two DS-W models missed by 5–20 points
  because they left out the in-order MMA-warp issue cost; any reordering model must include it.
- **ncu traps.**
  - The default clock lock (base clock) distorts trade-offs by up to 8×: use `--clock-control none`.
  - The default cache control flushes L2 per kernel and hides ring reuse.
  - "Memory Throughput" appears in two rows (% vs GB/s).
- **Precision gates.**
  - Always name the denominator: FP64 vs the sequential kernel k8, not vs stock. Shipped SOTA are 1.07–1.14 × k8 on O.
  - `max(0.0, nan) == 0.0`: a NaN passes a max-based gate unless it is checked explicitly.
- **B200 power.** Memory-bound runs are power-bound (DRAM at 6.6 TB/s alone draws ≈ 890 W), so the clock moves 1.77–1.83 GHz
  between rounds. Convert cycles to µs with the in-kernel clock of the same run.

## 6. SOTA reference points (B = 1, same box; `sota/`, `bench/sota_run.py`)

- **Best SOTA per routed cell:**
  - FROST (cuDNN, piece-chain CP) for most H ≤ 16 cells;
  - TIRx (split form) at H32;
  - the small-bh kernel with an FP32 state at short T;
  - CAKE's affine CP at H1 long T.
  - `kda_b200/routes.json` holds the arm and time per cell.
- **Raised CP fan-out:** FROST and CAKE were also timed with their CP fan-out raised to 32 (`*_k32`), so that no SOTA is limited by
  its default piece cap.
- **FROST's small-H advantage** is its integer piece chain (context parallelism). Its H16 slowness comes from 2× work, a 1.7× chain
  and ≈ 50 µs of fixed cost.
- **Kimi-weighted speed-up** (X = SOTA time / ours):

| compared against | X |
|---|---:|
| best SOTA | 1.31 |
| FlashInfer CAKE | 2.20 |
| FlashInfer's shipped persistent kernel | 2.56 |

## 7. Precision criterion and its basis

**What is measured** (`tests/reference.py`, `bench/run.py`):
- **Metric.** Relative L2 error per head against an exact FP64 KDA reference. It is taken on the output O (bf16) and on the final
  state S (fp32), as the median and the worst head (`o_med`, `o_max`, `s_med`, `s_max`).
- **Denominator.** The same metric for k8, the sequential persistent kernel (FlashInfer's shipped chain step), on the same inputs.
  Always name the denominator: shipped SOTA are 1.07–1.14 × k8 on O.

**The gate:**
- **O.** The median and the worst head must be ≤ 1.5 × k8. Reject above 2 × k8. There is no length factor.
- **S.** Keep an fp32 master state, with no per-chunk rounding of the master. The final state that is handed to the next prefill
  chunk or to a prefix cache must be ≤ 4 × k8.
- **NaN.** Check finiteness explicitly: `max(0.0, nan) == 0.0`, so a max-based gate passes a NaN.

**Why these numbers.** A model-level study ran KDA-sigmoid-1.3B and CKDA-1.3B at 4K, 16K and 64K, and Kimi-Linear-48B-A3B at 4K and
16K, on PG-19 books.
- **Setup.**
  - The KDA recurrence was replaced by a controlled-error arm, injected as O × m, state-image × m, and master-state carry.
  - The model's KL to an exact fp32 run was compared with a noise floor (the KL between two exact references), paired per book.
- **Findings on O:**
  - The O error sets the quality.
  - The curve does not depend on T: KDA-sig KL / floor is 1.04 / 1.17 / 1.6 / 3.2 / 9 at O = 1 / 2 / 4 / 8 / 16 × (0.88 × k8).
  - At 1.5 × k8 the KL is 1.12–1.13 × floor, about 2e-5 nats per token. |ΔPPL| stays ≤ 0.02 %, top-1 moves less than 0.1 pt, and
    passkey is unchanged.
  - At 2 × k8 the KL is 1.25 × floor. At 4.3 × it is double the floor. From 14 × (the CAKE-CP class) PPL rises +0.15 % and top-1
    drops 1.3 pt.
  - The paired noise band (fla, the kernel the model was trained with) is 1.05–1.06 × floor, and k8 sits at its top. A gate tighter
    than about 1.1 × k8 therefore tests noise, not quality.
- **Kimi-Linear-48B.** Its floor is 10 × larger, because MoE routing flips amplify one ulp. The curve is flatter: O@8 → 1.49, O@16 → 2.26.
- **Findings on S:**
  - State-image / operand rounding with an fp32 master (the k8 pattern) sits on the O curve and does not accumulate.
  - A bf16 master carry is invisible up to 16K but costs 1.38 × floor at 32–64K (KDA-sig), and 1.23 × at 8–16K on CKDA, whose
    signed gates are slow.
  - Hand-off with one hand-off every 2K (31 in 64K) gives KL / floor 0.90 at 4 × k8, 0.98 at 8 ×, and 1.09 at 16 × (KDA-sig, 64K).
  - An older S-median ≤ 1.02 × k8 rule has no model-level basis.

**Where the kernels sit** (O median × k8 → KL / floor, KDA-sig):

| kernel | O median × k8 | KL / floor |
|---|---:|---:|
| ours (RA / RAH, CP-H) | 1.000–1.005 | 1.054–1.055 |
| TIRx | 1.03 | 1.058 |
| FROST | 1.09 | 1.068 |
| inst | 1.11 | 1.07 |
| CAKE CP | ≈ 15 | ≈ 9–12 |

- **Routed arms.** Every routed arm passes; the worst O is ≈ 1.03 × k8.
- **Margin.** About 1.5 × on O and ≥ 3.7 × on S per hand-off. CP at 64K adds ≤ 9 % to O.
