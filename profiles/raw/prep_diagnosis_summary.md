# Prep (server) record cost — diagnosis 11-30 … 12-01 and implementation hand-off

Goal (user): prep record cost 2.10 → ~1.33 µs·SM (−40 % at the start; now measured base ≈ 1.83 µs·SM = 3 286 cyc/rec/SM on the
SRQH program at 1×8K H32 server-alone). Prep binds in CP (cp2SJ at H16) and H32; H16 non-CP prep is back-pressured (no gain there).

## Rounds
| round | cost | finding |
|---|---:|---|
| srt1 (trace) | $0.5 | record span: work 0.65, named barrier 0.20, TMA 0.07, free(P−5) 0.05; old "78 % non-compute" = next bottleneck (ring), not in-record waiting |
| srt1n (ncu) | $0.51 | units not congested on average (issue 44 %, L1 58 %, throttle 5 %); stalls short_sb 0.20 / wait 0.20 / long_sb 0.25 |
| dsm1 ($0 model) | 0 | DSMEM server→chain push NO-GO (clusters cost servers, DSMEM BW < L2 path) |
| srq1 | $0.6 | **SRQH servers adopted at H32 (routes_1128.json 2K/8K/16K/32K)**: 0.975 / 0.9705 / 0.995 / 0.978; H16 unchanged (1.016) |
| ilp1 ($0 model) | 0 | in-phase ILP used up; model under-estimated co-run contention (×1.51 vs ×1.85) |
| gat1/b/c | $1.18 | k-instance knob (pk106): lone instance 8.9 k cyc vs 16.4 k with 5 → co-run inflation ×1.8–2.0; one-buffer RFREE gate ≈ 0 (reading B′) |
| itf1 | $0.96 | inflation is intra-SM at H32 (server cap / lz-skip ≈ 1.0); CP / full runs 1/3–1/2 respond to fewer servers; growth = compute-phase MIO/issue/MUFU contention (~2/3) + dumper gates (~1/5) |
| prc1 | $0.19 | price per added op at k=5 (τ cyc): STS.128 20.7, LDS.128 16–18, LDSM 13.1, dep-LDS 12, barrier 10.5, MUFU 3.7–5.2, SHFL 2.3–3.8, FFMA 1.2–1.9, dumper 0.38/cyc |
| prc2 | $0.35 | TMEM ops 0.13–0.14× smem per byte at k=5 (LDTM ×1.4 co-run), HMMA cheap (C 0.71); tcgen05 Qa round trip HUNG at k=5 (unpriced); Qb 188 τ (full row) |

## Diagnosis
Prep time = co-run contention among 5 instances × 4 warps on the smem / MIO path (smem ops cost ×4 under co-run). Server SMs have 352
free TMEM columns (Gram windows use 256–415). Levers, NET from measured prices (C0 3 286; additive upper bound):
1. decoration staging in TMEM instead of smem — **−5.3 %** (GO; only lane-quarter-local round trips)
2. u/w on tcgen05 (TMEM operands/results) — ≈ −3.5…−4 % (Qa round trip unpriced: the injection hung at k=5)
3. decoration MUFU halved (shared exp2 for q, k) — −3.2 %
4. decoration l2-norm SHFL removed — −3.1 %
5. loop-top scalar ALU halved — −2.5 %; 6. dumper service −1 k cyc — −2.5 %; 7. scan MUFU halved — −2.1 %; 8. Gram image via TMEM ≤ −1.6 %
Sum ≈ −23 % → ≈ 1.41 µs·SM; 1.33 needs ~4 more points (u/w → record STSM / record bytes).

