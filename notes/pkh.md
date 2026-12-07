# PKH: packed hybrid (stage 1, persistent_cph WS x-arms)

Knob **P32_ bit 6 (64)** on `persistent_cph` (`PKH32`), arms `route:pkh{32,40,48,56,64}_x5mnq1_w2`, lever `pkh` (value m), router
branch in `batch.py` (off by default: `batch.route(..., pkh=True)`, env `KDA_PKH=1`, or `batch.ALLOW_PKH`).

## What it does
At B·H ≳ 108 mixed-length batches route to k8dhs (no servers: idle SMs < 40). PKH LPT-packs the B·H chains as whole chains onto m
chain CTAs and runs the other 148 − m SMs as prep servers feeding them through the v2 L2 ring.

- Planner: `persistent/hyplan32.py` `build_packed` / `emulate_packed` / `acyclic_packed` (imported lazily by
  `persistent_cph/forward._pkh32_sched`). Server units are cut at piece boundaries; `ssrc[u]` = the unit's first chunk position in
  its consumer CTA's stream; header word `H_PKN + j` (256 + j) = CTA j's total chunks.
- Kernel (all under `const_expr(PKH32 != 0)`): the dumper takes the CTA position from `ssrc`; the fused prep loop caps the WS warm
  window per CTA (q37cap = remaining window, ph0 advances by the full piece); the WS ring loop's record bound comes from `H_PKN`.
- Host: `_hy32_sched` hands P32_-bit-6 launches to `_pkh32_sched` (chains rebuilt from cu, keys carry m, the plan is emulated before
  its first launch, ≤ 2048 chain pieces); a routed PKH launch compiles with has_split off.
- Not supported (asserted / not routed): RAH / RA (persistent; stage 2), DC, SEP, HTR / HYT2 traces, DEDUP / CP-H, groups > 1,
  sequences that are not whole 32-token chunks.

## Kernel-source rules found while building (CuTe-DSL AST preprocessing of `_pkd`)
Two edits made DSLPreprocessor.transform explode (login node: > 80 s and many GB instead of 6 s / 1.6 GB; 5090 node: 249 s and
~45 GB RSS per compile process, OOM kills):
1. a name first bound inside a `const_expr` arm in the fused prep loop body (`for kx in cutlass.range(q30k1 - q30k0)`). Reassigning
   names that already exist (q37cap, ph0, t_tiles) is fine;
2. a long `and` chain (13 terms) in an assert. Use `assert all((a, b, ...))` as the DD41 assert does.
Check a kernel edit with the preprocessing alone before compiling (ksc/plan/mixed/PKH_BUILD_NOTES.md: /tmp/pkhpp/pp.py recipe).

## Checks
- `python tests/test_pkh_plan.py [--quick]`: emulation + deadlock DAG on every planned row × m × mask × D × J0 × ramp, negative controls,
  prototype cross-check.
- `python tests/test_pkh_router.py 43bdf44`: lever off == base on every recorded row (batch.route dicts, arms.route_batch specs);
  lever on: the picks.
- `CUTE_DSL_ARCH=sm_100a python tests/pkh_precompile.py <stage> <out.tgz> round|off|cph [--root TREE] [--shard i/n] [--map m.json]`
  and `python tests/pkh_cubins.py same BASE.tgz NEW.tgz --module persistent_cph` / `sass MAP.json TGZ OUT`.
- B200 round: `tests/pkh_round.py` (one row per process), `tests/pkh_report.py`, rows in `tests/pkh_rows.py`;
  prepared round `results/pkh1/` (outside the repo).

## pkh1 B200 result (12-05)

All gates pass (bitwise vs k8, FP64, graph == eager, 200-call stress, no hang). mix8k:16 (Kimi TP2 shape, h0, padded to 64):
pkh48 93.2 µs vs k8dhs 133.4 µs = 0.698× (predicted 0.671×). mix8k:24 pkh56 0.936× (rule ≤ 0.90 not met → k8dhs kept at H24).
H32 mixed and equal-length 16×1024 rows lose with PKH, as predicted (the router keeps k8dhs there). Details:
`results/pkh1/PREREG_PKH1.md` §8 (research tree).

## pkh2: router refit + round 2 (12-05, prepared, not run)

User decision (12-05): mix8k:24's 0.936× (−6.4 %, bitwise) is worth adopting. This overrides the pkh1 H24 rule (≤ 0.90).

Router (`batch.py`, 4b0dfe1):
- `predict_pkh` gets two physical terms:
  - `PKH_PIECE` 1.6: chunk steps per chain piece on top of the planner's 3 (chain-side piece switch);
  - `PKH_Q` 13.5: soft max of chain vs server step (ring queueing near load 1).
- Fit on the 15 same-harness PKH / one-chain-per-CTA points: meas / pred 0.972 … 1.084 → 0.968 … 1.030 (rms 5.0 → 1.7 %).
- `K8FIT` refit with the pkh1 / axes1 k8dhs medians replacing the 11-22 values of the same shapes (same-harness 0.905 … 1.005 →
  0.919 … 1.023).
- `PKH_MARGIN` 0.10 → 0.04.
- `PKH_DEFAULT_ON` (False; env `KDA_PKH=0` forces off): the shipped default, flipped by the coordinator after pkh2.
- Lever off: identical on every recorded row. Lever on: 338 of 2 522 B > 1 rows flip.
- Fit record: `results/pkh2/gates/refit.txt` (research tree), scripts `ksc/plan/mixed/pkh_work/pkhfit*.py`, `k8fit4.py`, `pkh2_fit.py`.

Round pkh2 (`results/pkh2/PREREG_PKH2.md`): 15 rows (`tests/pkh_rows.py` ROUND2, `--round pkh2`).
- **Replicate:** mix8k:16 / :24 on a second box.
- **Controls:** ctrlB:16, the B = 1 control ctrl1:16.
- **Chunked-prefill coverage:** cp8a / cp8b / cp16 at H24 and bnd7 at H16 are router flips, predicted 0.62–0.70×: one long chunk
  dominates k8dhs, and PKH serves it.
- **Keeps:** skew8 at H16 / H24, mix8k:32, 16x1024:16.
- **Probes:** H16 B ≤ 6, where the route is a WS hybrid and the PKH branch does not apply. The PKH arm is information only.

Tools:
- `tests/pkh_pred.py`: frozen predictions and roles.
- `tests/pkh_plan_rows.py`: planner grid on a round's rows.
- `tests/pkh_report.py`: pkh2 rules — R1 / BOX / FLIP / KEEP / M / PROBE / MODEL, and DEFAULT-ON (propose flipping
  `PKH_DEFAULT_ON`).

$0 gates (5090 job 950243, `results/pkh2/gates/`), all pass:
- planner: 14 336 grid plans plus the 26 launched plans;
- cache: 14 kernels, all byte-identical to kernels pkh1 built (no kernel code changed since 1fe37a4);
- router: lever off identical;
- dry rehearsal of the box script: every kernel a cache hit, 15 / 15 rows rc 0;
- bundle check (`python3 -I`).

Not registered: `rentq_job_pkh2.json` has enabled false and a $1 cap.

## pkh2 (12-05, second box) and default-on

Replicated pkh1 (mix8k:16 0.696, :24 0.939) and confirmed new flips on chunked-prefill mixes (one long chunk + short prompts, 8K and 16K
budgets) at H24: 0.65–0.73 × k8dhs, and on a B 7 H16 boundary row (0.676). The router's keeps (mild skew, H32, equal lengths) were right.
PKH is now on by default for B > 1 rows the router prices as a ≥ 4 % gain; `KDA_PKH=0` turns it off.

## pkh3: PKH in the hybrid domain (12-05, prepared, not run)

PKH so far acts only on k8dhs rows (idle SMs < 40). pkh2's probes showed it also beats WS hybrid picks at H16 (cp8b 0.845 ×, cp16
0.825 × x4mq1_w2; cp8a 0.966 × x5mnq1_w2), because one chain per CTA leaves the hybrid with few servers and idle short-chain SMs.

Router (`batch.py`, dee0016), behind its own switch:
- `PKH_HYB_ON` (**False until round pkh3**), env `KDA_PKH_HYB` (1 on / 0 off), `route(..., pkh_hyb=)`. `KDA_PKH=0` still turns all PKH
  off; `KDA_PKH_HYB=0` gives exactly the pkh2 router.
- With the default knobs, a WS (x5mn / x4m / x3mn / x2m) or RA (rahWTME_ / rah_) pick is priced with the tail rule's own fluid model
  (`hyb_price` = `price(parse(pick), FIT)`), the PKH arms with `predict_pkh`; flip on a predicted gain ≥ `PKH_HYB_MARGIN` (0.04).
- No refit, no new m arms: the pkh2 probes are predicted at 0.973 / 0.846 / 0.825 (measured 0.966 / 0.845 / 0.825); m 8 … 96 adds no
  flip.
- On the 2 522 recorded B > 1 rows: 170 flips (x5mn 25, x4m 73, x3mn 40, x2m 32; RA 0, best 0.972; H8 90, H12 1, H16 52, H32 27).

Round pkh3 (`results/pkh3/PREREG_PKH3.md`, research tree): 15 rows / 55 cells at H8 / H16 / H32. Box controls (ctrlB:16, mix8k:16
pkh48, ctrl1:16), 7 flips (the pkh2 probes cp8b / cp16, x4m / x3mn / x5mn bases at H16, an H8 B 10 row, an H32 B 3 row), 5 keeps (cp8a:16,
two RA picks, two x5mn keeps). RA arms are not bitwise k8 by design: `pkh_round` records their bitwise check as information and the FP64
gate decides. Rule ADOPT-HYB proposes `PKH_HYB_ON = True` when G is clean with no wrong flip / keep and no missing row.

$0 gates (5090 jobs 950448 / 950473, login planner; `results/pkh3/gates/`), all pass:
- planner: 15 360 grid plans + the 26 launched plans, negative control, 70 prototype-identical;
- cache: 55 cells, 16 kernels; 13 byte-identical to pkh1 / pkh2 kernels; every non-PKH kernel (the 3 new ones included: RA w2 H16,
  RA w3 H8, x3mnq1_w2 H32) byte-identical to the base tree 43bdf44's build; no new PKH kernel;
- router: lever off / `KDA_PKH_HYB=0` / `KDA_PKH=0` identities as above;
- dry rehearsal of the box script at the final tools: every kernel a cache hit, 15 / 15 rows rc 0, every arm routed as intended;
- bundle check (`python3 -I`).

Not registered: `rentq_job_pkh3.json` has enabled false and a $1 cap (box about 7 min, deadline 8 min, about $0.6–0.7).

## pkh3 (12-05): PKH also in the hybrid domain, default-on

B > 1 rows that route to WS hybrids (x5mn / x4m / x3mn / x2m) now also price the PKH arms and flip on a ≥ 4 % predicted gain
(`PKH_HYB_ON`, env `KDA_PKH_HYB=0` turns only this extension off). Measured on a B200 (pkh3b): 7 flips at H8 / H16 / H32 run
0.76–0.92 × the hybrid route, bitwise equal to k8; the 5 rows the router keeps (incl. RA picks) were right to keep.

## U2a (12-05): PKH in the persistent generator

PKH (P32_ bit 6, stage 1: the WS / k8 x-arm hybrid) now also lives in `kda_b200/persistent` (on the U4 templates `gen/kernel.tmpl` /
`gen/prep_copy.tmpl`; `persistent/forward.py` `_pkh32_sched`). Twins `route:pkh<m>_x5mnq1_w2@persistent` sit next to the cph arms; the
router still returns the cph arms until U3 switches modules.

$0 gates (5090; `results/u2a/`): knob off, every routed / ladder / lk8 / axes / gdn kernel byte-identical to the 918c947 build; the
persistent PKH kernels byte-identical to the cph PKH kernels at H 8 / 16 / 24 / 32; `tests/pkh_twins.py` 185 / 185 (round rows x m)
identical plans, workspace words and kernel-argument metadata. Same cubin + same inputs and plan → the twins' outputs are bitwise the cph
arms' (bitwise k8, measured in pkh1 / pkh2), with no B200 run.
