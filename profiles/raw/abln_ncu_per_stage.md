# ABLN: ncu per ablation stage (Verda B200 spot, 11-22) — re-parsed

Regenerate: `python3 (research file) --ncu-dir (research file) --ncu-only` (reportabl's ncu path was rewritten 11-22).
This replaces the table in `abln_report.log`, which is wrong on three counts:
- **Rows were assigned by count.** The torch.profiler map recorded 0 kernels for the first arm of every group (CUPTI warm-up), so every later
  row shifted by one arm.
- **Units were wrong.** ncu already reports duration in µs and the SM clock in GHz; the old parser rescaled them as ns and Hz.
- **The issue column was the wrong metric.** It took `smsp__issue_active.max.pct_of_peak_sustained_active`, which is relative to each SMSP's
  ACTIVE cycles and maxed over kernels, so it could exceed 100 %.

**How rows are assigned now.** Kernels are matched to arms by NAME in launch order. The arm order comes from the `NCU RUN OK <arm>` lines of
`abln_ncu_<g>.log`. Each arm's profiled call is:
- [ring-reset Fill kernel]
- the main kernel: the persistent `_pkd`, or TIRx front + chain
- [`cp_compose2` + `cp_correct3*`]

The map files are only a cross-check. They match the name assignment wherever they recorded kernels; the first arm of each group recorded 0
(noted under each table). Fill kernels (2.6–3.6 µs ring reset) are listed but excluded from "call µs".

**Column definitions**

| column | definition |
|---|---|
| main µs | `gpu__time_duration.sum` of the main kernel; TIRx: front + chain (ncu serialises them; on the GPU they overlap) |
| call µs | main + CP compose / correct |
| SM GHz | `sm__cycles_elapsed.avg.per_second` |
| TC busy chain-SM % | `sm__pipe_tc_cycles_active.max / sm__cycles_active.max` (the busiest SM is a chain SM; servers use the tensor pipe little; D33N) |
| TC busy GPU % | `sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_elapsed` |
| max-SMSP issue % | `smsp__inst_executed.max / sm__cycles_elapsed.max` (busiest scheduler, per elapsed cycle) |
| smem wf / req | shared wavefronts / shared SASS instructions; stores include STSM; "n/m" if under 1e4 instructions |
| stalls | `smsp__average_warps_issue_stalled_{long_scoreboard,barrier}_per_issue_active` |
| L2 hit | `lts__t_sector_hit_rate.pct` |

Δ values in parentheses are vs the previous stage of the same sub-ladder: % for time / instructions / conflicts, absolute points otherwise.
Clock and cache control were none, and each value is one profiled call, so it is descriptive. Timing verdicts come from the abl round.


### tune32 (row 1x8192:32; profiled order ['stk', 'k5g', 'k5g_dsb', 'k6', 'k8', 's5m_w3', 'g5m_w3', 'd5m_w3', 'e5m_w3', 'x5mn_w3', 'x5rnq1_w3'])
| stage | arm | main µs | call µs | SM GHz | TC busy chain-SM % | TC busy GPU % | warp instr (M) | max-SMSP issue % | smem ld bank confl. (M) | smem ld wf / req | smem st wf / req | stall long_sb | stall barrier | L2 hit % | other kernels (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fused stock (= inst) | stk | 399.7 | 399.7 | 1.833 | 28.1 | 5.9 | 57.8 | 65.6 | 2.70 | 2.33 | 2.45 | 3.76 | 2.40 | 3.0 |  |
| + k5g (GPERM / PROBE / ROT / RESTC / BREG) | k5g | 370.0 (-7%) | 370.0 (-7%) | 1.831 | 30.7 (+2.6) | 6.5 (+0.5) | 58.2 (+1%) | 68.1 (+2.5) | 1.48 (-45%) | 2.10 (-0.2) | 2.50 (+0.1) | 3.62 (-0.1) | 1.81 (-0.6) | 3.1 (+0.1) |  |
| + diet SA / BF / DK | k5g_dsb | 366.0 (-1%) | 366.0 (-1%) | 1.828 | 31.4 (+0.7) | 6.6 (+0.1) | 56.1 (-4%) | 66.6 (-1.5) | 1.61 (+9%) | 2.13 | 2.51 | 3.75 (+0.1) | 1.87 (+0.1) | 3.2 |  |
| + A2 / C2 / A1 | k6 | 342.0 (-7%) | 342.0 (-7%) | 1.822 | 38.6 (+7.2) | 8.1 (+1.5) | 50.3 (-10%) | 65.3 (-1.4) | 1.50 (-7%) | 2.48 (+0.4) | 2.55 | 3.01 (-0.7) | 1.94 (+0.1) | 3.1 |  |
| + waits + GPF = k8 | k8 | 340.2 (-1%) | 340.2 (-1%) | 1.823 | 36.5 (-2.1) | 7.7 (-0.4) | 50.7 (+1%) | 65.3 (+0.1) | 1.64 (+9%) | 2.52 | 2.55 | 2.65 (-0.4) | 1.96 | 20.5 (+17.4) |  |
| hybrid f = 1, stock | s5m_w3 | 256.4 | 256.4 | 1.806 | 31.0 | 9.2 | 66.6 | 39.9 | 2.57 | 2.31 | 2.53 | 12.88 | 11.09 | 47.3 | void at::vecto 2.6 |
| + k5g | g5m_w3 | 256.4 (+0%) | 256.4 (+0%) | 1.798 | 30.8 (-0.2) | 9.3 | 67.3 (+1%) | 38.9 (-0.9) | 1.30 (-50%) | 2.05 (-0.3) | 2.56 | 12.97 (+0.1) | 10.69 (-0.4) | 47.3 | void at::vecto 2.8 |
| + SA / BF (k5g_sb) | d5m_w3 | 256.4 (-0%) | 256.4 (-0%) | 1.793 | 30.9 (+0.1) | 9.3 | 66.2 (-2%) | 39.0 (+0.1) | 1.36 (+5%) | 2.07 | 2.56 | 13.12 (+0.1) | 10.83 (+0.1) | 47.3 | void at::vecto 2.6 |
| + DK + A2 / C2 / A1 (k6) | e5m_w3 | 237.5 (-7%) | 237.5 (-7%) | 1.796 | 41.5 (+10.6) | 11.5 (+2.2) | 59.0 (-11%) | 32.0 (-7.0) | 1.07 (-21%) | 2.35 (+0.3) | 2.60 | 13.50 (+0.4) | 11.19 (+0.4) | 47.3 | void at::vecto 2.6 |
| + waits (k8, GPF off at r5) | x5mn_w3 | 211.9 (-11%) | 211.9 (-11%) | 1.782 | 42.2 (+0.7) | 12.2 (+0.6) | 58.7 (-1%) | 35.5 (+3.4) | 0.97 (-10%) | 2.31 | 2.60 | 11.56 (-1.9) | 9.99 (-1.2) | 47.6 (+0.2) | void at::vecto 3.6 |
| + MR + WS1 | x5rnq1_w3 | 206.6 (-2%) | 206.6 (-2%) | 1.780 | 43.4 (+1.3) | 12.5 (+0.3) | 59.3 (+1%) | 38.1 (+2.7) | 1.09 (+12%) | 2.35 | 2.62 | 11.10 (-0.5) | 9.55 (-0.4) | 47.1 (-0.5) | void at::vecto 2.6 |
- note: stk: map recorded 0 kernels (profiler warm-up); assigned 1 by name

### f96 (row 1x8192:96; profiled order ['k8', 's5m_w2', 's2m_w2', 'x2m_w2', 'x2mq1_w2'])
| stage | arm | main µs | call µs | SM GHz | TC busy chain-SM % | TC busy GPU % | warp instr (M) | max-SMSP issue % | smem ld bank confl. (M) | smem ld wf / req | smem st wf / req | stall long_sb | stall barrier | L2 hit % | other kernels (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| k8 fused (f = 0) | k8 | 360.3 | 360.3 | 1.735 | 36.2 | 22.9 | 152.1 | 64.5 | 4.97 | 2.53 | 2.55 | 2.63 | 2.00 | 20.2 |  |
| stock hybrid f = 1 | s5m_w2 | 675.6 (+88%) | 675.6 (+88%) | 1.817 | 11.6 (-24.6) | 10.4 (-12.4) | 196.3 (+29%) | 56.9 (-7.6) | 8.08 (+63%) | 2.33 (-0.2) | 2.45 (-0.1) | 8.62 (+6.0) | 13.62 (+11.6) | 44.9 (+24.7) | void at::vecto 2.6 |
| stock hybrid f = 0.4 | s2m_w2 | 356.9 (-47%) | 356.9 (-47%) | 1.730 | 29.1 (+17.5) | 21.0 (+10.6) | 186.2 (-5%) | 58.5 (+1.6) | 7.56 (-6%) | 2.30 | 2.46 | 4.92 (-3.7) | 4.82 (-8.8) | 30.6 (-14.2) | void at::vecto 2.9 |
| + tuning (k8 base) | x2m_w2 | 310.9 (-13%) | 310.9 (-13%) | 1.716 | 37.1 (+8.0) | 26.6 (+5.5) | 165.6 (-11%) | 55.2 (-3.3) | 3.83 (-49%) | 2.41 (+0.1) | 2.65 (+0.2) | 4.20 (-0.7) | 4.38 (-0.4) | 37.2 (+6.6) | void at::vecto 2.7 |
| + WS1 = adopted | x2mq1_w2 | 306.2 (-2%) | 306.2 (-2%) | 1.716 | 37.5 (+0.4) | 26.9 (+0.3) | 166.7 (+1%) | 57.2 (+1.9) | 3.89 (+2%) | 2.41 | 2.65 | 3.86 (-0.3) | 4.24 (-0.1) | 37.0 (-0.2) | void at::vecto 2.6 |
- note: k8: map recorded 0 kernels (profiler warm-up); assigned 1 by name

### ra32 (row 1x8192:32; profiled order ['rah_x5rnq1_w3', 'rp5n_ra', 'rp5n'])
| stage | arm | main µs | call µs | SM GHz | TC busy chain-SM % | TC busy GPU % | warp instr (M) | max-SMSP issue % | smem ld bank confl. (M) | smem ld wf / req | smem st wf / req | stall long_sb | stall barrier | L2 hit % | other kernels (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| k8 chain alone (REPLAY) | rp5n | 193.0 | 193.0 | 1.823 | 45.2 | 9.5 | 14.2 | 36.6 | 0.00 | 2.00 | 5.70 | 6.83 | 13.49 | 1.3 |  |
| RA chain alone (REPLAY on u, w) | rp5n_ra | 163.4 (-15%) | 163.4 (-15%) | 1.804 | 49.0 (+3.8) | 10.3 (+0.8) | 13.2 (-7%) | 40.5 (+3.9) | 0.14 | 2.13 (+0.1) | 5.43 (-0.3) | 5.72 (-1.1) | 12.13 (-1.4) | 1.3 |  |
| RA hybrid (adopted 1x8K H32) | rah_x5rnq1_w3 | 186.4 | 186.4 | 1.765 | 44.4 | 13.0 | 63.9 | 40.5 | 1.44 | 3.43 | 2.93 | 7.59 | 7.99 | 51.6 | void at::vecto 2.8 |
- note: rah_x5rnq1_w3: map recorded 0 kernels (profiler warm-up); assigned 2 by name

### cp8 (row 1x8192:8; profiled order ['x4mq1_w2', 'cph_x4mq1_w2@4', 'v1anf_x4mq1_w2@4'])
| stage | arm | main µs | call µs | SM GHz | TC busy chain-SM % | TC busy GPU % | warp instr (M) | max-SMSP issue % | smem ld bank confl. (M) | smem ld wf / req | smem st wf / req | stall long_sb | stall barrier | L2 hit % | other kernels (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| hybrid, no CP | x4mq1_w2 | 216.0 | 216.0 | 1.853 | 43.5 | 2.9 | 16.9 | 47.6 | 0.31 | 2.39 | 2.57 | 26.01 | 53.31 | 54.0 | void at::vecto 2.9 |
| CP-H v0 @4 | cph_x4mq1_w2@4 | 71.6 (-67%) | 103.0 (-52%) | 1.734 | 36.3 (-7.2) | 16.3 (+13.4) | 25.8 (+52%) | 42.2 (-5.4) | 0.53 (+72%) | 2.39 | 2.57 | 5.60 (-20.4) | 7.15 (-46.2) | 48.1 (-5.9) | void at::vecto 2.6, cp_compose2 9.6, cp_correct3f 21.8 |
| CP-H v1anf @4 (adopted) | v1anf_x4mq1_w2@4 | 71.5 (-0%) | 100.5 (-2%) | 1.739 | 35.7 (-0.6) | 16.1 (-0.2) | 25.8 (+0%) | 41.8 (-0.4) | 0.53 (-0%) | 2.39 | 2.61 | 5.50 (-0.1) | 7.23 (+0.1) | 57.8 (+9.7) | void at::vecto 2.9, cp_compose2 9.2, cp_correct3h 19.9 |
- note: x4mq1_w2: map recorded 0 kernels (profiler warm-up); assigned 2 by name

### tirx32 (row 1x8192:32; profiled order ['tirx1'])
| stage | arm | main µs | call µs | SM GHz | TC busy chain-SM % | TC busy GPU % | warp instr (M) | max-SMSP issue % | smem ld bank confl. (M) | smem ld wf / req | smem st wf / req | stall long_sb | stall barrier | L2 hit % | other kernels (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TIRx (front + chain) | tirx1 | 346.0 | 346.0 | 1.813 | 32.8 | 7.0 | 17.0 | 34.4 | 0.23 | 2.18 | 3.90 | 6.45 | 7.94 | 50.5 | kda_front_kernel 101.1, kda_chain_kernel 245.0; void at::vecto 2.7 |
- note: tirx1: map recorded 0 kernels (profiler warm-up); assigned 3 by name

metrics ncu refused (all groups): ctc__rx_bytes_data_user.sum, ctc__rx_bytes_data_user.sum.pct_of_peak_sustained_elapsed, ctc__rx_bytes_data_user.sum.per_second, ctc__tx_bytes_data_user.sum, ctc__tx_bytes_data_user.sum.pct_of_peak_sustained_elapsed, ctc__tx_bytes_data_user.sum.per_second


## What each step removed (ncu deltas; 1×8K H32 unless noted)

**k5g (GPERM / PROBE / ROT / RESTC / BREG)**
- It removes shared-memory bank conflicts. smem-load conflicts fall −45 % fused (2.70 → 1.48 M) and −50 % in the hybrid (2.57 → 1.30 M).
  Load wavefronts per request fall 2.33 → 2.10 and 2.31 → 2.05.
- Fused, that is −7 % time.
- In the r5 hybrid the time does not move: s5m, g5m and d5m are all 256.4 µs. The prep runs on the servers off the critical path, so prep-side
  savings cannot show until the chain gets faster.

**diet (SA / BF / DK fused; SA / BF in the hybrid)**
- Warp instructions fall −4 % fused (58.2 → 56.1 M) and −2 % in the hybrid.
- Max-SMSP issue falls −1.5 points fused; time is −1 % fused and 0 % in the hybrid.
- It is an instruction diet on prep code, so it pays only where prep shares the SM with the chain (fused).

**k6 (A2 / C2 / A1, + DK in the hybrid)**
- This step moves dv work onto the tensor pipe.
  - TC busy chain-SM rises +7.2 points fused (31.4 → 38.6 %) and +10.6 points in the hybrid (30.9 → 41.5 %).
  - Warp instructions fall −10 % / −11 %, and the hybrid's max-SMSP issue falls 39.0 → 32.0 %.
- Time is −7 % in both regimes, so this is the largest chain step.
- Long-scoreboard stalls fall 3.75 → 3.01 fused, where the A1 identity removes the dv load leg.

**waits + GPF (k8)**
- Fused, GPF's prefetch shows directly: L2 hit rises 3.1 → 20.5 % (g / q prefetched into L2) and long-scoreboard stalls fall 3.01 → 2.65.
  At H32 fused the time gain is only −0.5 %; C_RESULT had GPF's share larger at H96.
- In the r5 hybrid (waits only, GPF off) it is −11 %, the second-largest hybrid step. Long_sb falls 13.5 → 11.6 and barrier 11.2 → 10.0:
  the re-placed chain waits shorten the critical path once the chain is the bottleneck.

**MR + WS1**
- −2.5 % (211.9 → 206.6 µs), with small stall drops (long_sb −0.5, barrier −0.4).
- TC chain-SM is +1.3 points, consistent with a start-up / hand-off gain rather than per-chunk work.

**f (1×8K H96, `f96`)**
- f = 1 at H96 is server-bound. s5m_w2 takes 675.6 µs against fused k8's 360.3, with TC busy chain-SM at 11.6 % and barrier stalls at 13.6:
  the 96 chains wait on 52 servers. Instructions are +29 % (stock prep plus the cross-base record split on the servers).
- Moving to f = 0.4 gives −47 % (356.9 µs ≈ fused k8). Barrier stalls fall to 4.8 and TC busy chain-SM rises to 29 %.
- Tuning at f = 0.4 (x2m_w2) gives −13 %: instructions −11 %, bank conflicts −49 %, TC busy chain-SM +8 points.
- WS1 adds −1.5 %.

**RA (`ra32` + tune32's x5rnq1_w3, same box)**
- Chain alone, RA (REPLAY rp5n → rp5n_ra) is −15 %: chain instructions −7 % (14.2 → 13.2 M), TC busy chain-SM +3.8 points
  (45.2 → 49.0 %), max-SMSP issue +3.9 points, long_sb −1.1, barrier −1.4.
  RA removes the dv conversion leg and MMA3 from the chain, so its tensor pipe is busier.
- In the hybrid (x5rnq1_w3 → rah_x5rnq1_w3) it is −9.8 % (206.6 → 186.4 µs).
  - Kernel-wide instructions rise +8 % (59.3 → 63.9 M), because the servers now also make u and w.
  - Chain TC busy is ≈ flat (43.4 → 44.4 %).
  - The chain-alone figures show where the gain comes from: fewer chain instructions, not more server throughput.
- The hybrid clock is the lowest of the group (1.765 GHz vs 1.80–1.82 for REPLAY).

**CP-H (1×8K H8, `cp8`)**
- Pass A falls 216.0 → 71.6 µs (−67 %); the call is 103.0 µs with compose 9.6 + correction 21.8.
  - Pieces turn one waiting chain per head into 7 head blocks per head: GPU-wide TC busy rises 2.9 → 16.3 %, long_sb 26.0 → 5.6 and barrier
    53.3 → 7.2.
  - Instructions are +52 %: the N − 1 transfer chains and the 2× prep.
- v1anf vs v0 is the same pass A. The fp16 correction (cp_correct3h 19.9 vs cp_correct3f 21.8, −9 %) gives call −2.4 %.

**TIRx (`tirx32`, reference)**
- Front 101.1 µs and chain 245.0 µs; ncu serialises them, while on the GPU the two streams overlap.
- TIRx's chain alone (245 µs) against our chain alone (rp5n 193.0 µs, rp5n_ra 163.4 µs):
  - TC busy chain-SM 32.8 % vs 45–49 %;
  - chain instructions 17.0 M vs 14.2 / 13.2 M;
  - max-SMSP issue 34 % vs 37–41 %.
- This agrees with F43: our lead over TIRx is the chain implementation.

**Refused metrics.** Only the six `ctc__{rx,tx}_bytes_data_user*` (chip-to-chip) metrics were refused, on every group, and none of them is
used. Every requested metric, incl. smem bank conflicts / wavefronts and the sass shared-instruction counts, is present.
