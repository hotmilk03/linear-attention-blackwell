# STR1: structural options for the prep (server) record cost on B200 (12-01; $0, nothing built or rented)

Script: `(research file)` → `(research file)`, `str1_model.json` (`--selftest` passes). The CP rows reuse
`(research file)` (the ilp1 `cp_run` path, including the router's re-pick of N and M).

**Base.** C0 = 3 275 cyc per record per SM. That is 1×8K H32 SA SRQH, k = 5 instances × 4 warps, 1.83 µs·SM.
**Target.** 2 389 cyc = 1.33 µs·SM (−27 %).
**Inputs.**
- Census: CEN1 §2.
- Removal prices: lv2 (ALU 0.14) and smr1 (smem 0.143–0.31 C/wf, smem-instruction issue 0.25–0.48).
- Chain constants: hy2 ub (N32 17.25 cyc/instr, N128 63.9, SS 40) and ceil1 / tr1 legs.
- k-curve: gat1c.

## 0. Answer

| option | mechanism | record Δ (band) | run Δ, central [band]: H32 2K / 8K / 16K / 32K | CP H16 8K / 16K | build | main risks | verdict |
|---|---|---|---|---|---|---|---|
| **O1 LR-T**: u/w → the chain CTA's tcgen05 | Servers make k8 + lz records (LK8 form: kd′ = F·kd; no v, no u, no u/w GEMM). The chain forms Wᵀ = kd′ᵀTβᵀ and Uᵀ = vᵀTβᵀ (M128 N32 K32: 4 UTCHMMA, 69 TC cyc). A 2nd issuer issues them after FIN(t), in the ≥ 372-cycle TC gap. The idle chain prep warps convert (LDTM 16x256b → F2FP → STSM.trans, ≈ 200 warp-instr and 128 wf per chunk). The loader TMAs v (the k8 path). | **−10 %** [−5, −13] | 0.980 / 0.987 / 0.988 / 0.990; geomean 0.986 [8K: 0.969 … 1.016] | 1.002 / 0.998 (≈ 0 or a loss) | 6–9 d | Chain-step inflation δ_c is unmeasured. Break-even at 8K H32 is δ_c 3.3 % (central record cut). LK8 asserts SRG = 0 and P40_ = 0, so it must be ported to the SRQH copy with the RA chain. TMEM 448–511 must be free on the chain CTA. A new VFULL protocol is needed. | **NO-GO for a build round now. GO for the δ_c probe uwc1 (§5).** If built, it is an H32-only router knob (plus the RA-off band H36–40 and B > 1, §3.4). |
| O1′ LR-H: same record, chain u/w on HMMA | The existing in-SM RAH u/w block (128 HMMA, 48 LDSM, 32 STSM per chunk) runs on the idle chain prep warps. It can be bitwise equal to the route (same K = 32 sum order). | −10 % [−5, −13] | 0.991 / 1.005 / 1.008 / 1.010; geomean 1.004 | 1.017 / 1.014 | 4–6 d | It adds +708 issue and +352 wf per chunk on the chain SM. mma.sync may share the tensor datapath with the chain's tcgen05 (unknown). δ_c +4 % [+2, +8]. | NO-GO unless uwc1 measures δ_c ≤ 2 % |
| O1b **UIN**: u folded into MMA1-U | The route's two VI2 identity MMAs (A = u_img, B = −2⁵⁸·I16) become A = v (V slot, the loader's TMA), B = Tβ (bf16, N32). The server keeps w and drops the u GEMM, the v TMA and the u dump. u is accumulated in fp32, not rounded to bf16. | −4 % [−2, −6.5] | 0.990 / 0.991 / 0.992 / 0.992; geomean 0.991 | 0.999 / 0.994 | 4–6 d | Tβ (2 KB) needs a record slot, because LZD's R_D overwrites inv′ today. The identity's static B becomes a per-stage B descriptor on the MMA warp (the DS lesson: +14 %). Not bitwise (FP64 gate instead). | KEEP-class (central 0.991 misses ADOPT ≤ 0.990). Not alone; ride with K6 or LR. |
| **O2 K6**: a 6th server instance | One more record in flight per SM. Today it uses WG0's 4 idle warps, barrier 15, Gram TMEM window 416–447 and a ×6/5 mbarrier map. Per the k-curve, C(k) = b + L/k. | −7.3 % [−5.5, −9.6] | 0.980 / 0.982 / 0.982 / 0.983; geomean 0.982 | 0.995 / 0.990 | 10–15 d, after LR | **smem: 6 × 40 KB = 240 KB > 232.4 KB.** It needs a ≤ 34 KB server stage, i.e. HALF on SRQH plus no v/u in the stage (LR). Registers: the dumper must drop 80 → 56 (peak unmeasured) or prep 72 → 68 (decoration peak 65). | NO-GO now (smem-blocked). Reopen after LR, with a $0 HALF census and the dumper's `-lrm` peak. |
| O1 + O2: LR-T + K6 | both | **−17 %** [−10, −21] | 0.966 / 0.977 / 0.979 / 0.982; geomean 0.976 [8K: 0.958 … 1.008] | 0.999 / 0.994 | 16–24 d | all of the above | best modelled structural stack; staged build only |
| O3a two-phase servers (scan + decoration SMs vs solve + restore + u/w SMs, different k) | Specialise phases per SM | ≥ 0 | – | – | – | The peak-live stage (raw q/k/g + gcs = 40 KB) belongs to phase A, so phase A gets no more instances. It adds an L2 round trip of ≈ 24–32 KB per record plus another ring protocol. Phase mixing is what lets 5 instances share MUFU / HMMA / LSU (itf1). The converse already failed 5 / 5 (merging passes) and dsm1 priced the inter-SM path. | NO-GO |
| O3b record bytes stored by the producing warps (STG) instead of the dumper's bulk reads | Skip the smem re-read | +2…+4 % (loses) | – | – | – | 35 KB = 280 STG.128 per record at ≥ 0.25–0.48 C per issued LSU instruction is +70…+134 C. The smem copies stay, because qd / kd are Gram SS operands. The dumper's in-order release is the ring-slot guard. | NO-GO |
| O3c scan → chain CTA | – | – | – | – | – | The decoration needs gcs on the server. The gcs TMEM route is illegal (lane quarters, dtm1 / dsp26). | NO-GO |
| O3d 2-deep instances (2 records per instance) | – | ≈ 0 | – | – | – | gat1c: G1 = 0.3–0.9 %, so a lone instance gains nothing from a 2nd record in flight. It needs 10 stages (smem ✗). ilp1: ILP depth ≈ 0. | NO-GO (closed) |
| O3e fewer instances with more registers | – | +13…+39 % | – | – | – | CEN1 / ilp1 / gat1 | NO (closed) |
| O3f x-lite (q/k norms over the scan) | a latency (L) lever | 0…−3 % (ilp1 B; A +1 %) | ≤ −0.6 % | ≈ 0 | 2–3 d | +128 wf, +8 regs | below the bar; ride only |
| ref: in-place stack (CEN1 LOOPTOP / SPIN / RPH …) | – | −4…−8 % (measured so far: RPH −1.3, DN2 0, SPB ≈ 0) | geomean 0.985 | 0.996 / 0.991 | – | – | – |
| ref: the target itself (−27 %) | – | −27 % | 0.940 / 0.956 / 0.957 / 0.961 | 0.987 / 0.979 | – | – | – |

**Verdict on 1.33 µs·SM.**
- It is **not reachable on this architecture split.**
- The modelled best is in-place −6 % + LR −10 % + K6 −7 % ≈ **2 570 cyc ≈ 1.43 µs·SM (−22 %)**, a 3–4-week staged build.
- 1.33 appears only if every optimistic corner coincides (2 370 cyc), or at k = 7. k = 7 is infeasible: registers 7 × 72 + 80 > 512, and smem.
- The k-curve explains why (§1):
  - C = b + L/k, with b ≈ 1 840 cyc of shared per-record work and L ≈ 7.2 k cyc of exposed latency per record.
  - 2 389 cyc needs L/k ≤ 550. That means k ≥ 13 at today's b, or b −15 % and L −35 % at k = 6.
  - That is far beyond any priced lever.

**And it would not pay much.** At run level even the full target is worth only **−4…−6 % at H32 and −1…−2 % at CP**.
- The chain floor (the chain-bound slope 0.5218 µs/chunk) sits just under today's SRQH H32 step (0.548–0.557).
- CP cp2SJ is co-bound (supply 0.611 vs chain 0.597 µs/step).
- Chain floors with record cost → 0: H32 2K / 8K / 16K / 32K = 0.903 / 0.945 / 0.948 / 0.953.
- Prep gains get bigger only once the chain gets faster (DS-class) or the router can buy more CP pieces. The router's re-pick to N3 M80 appears in the model only at record ≤ 0.6×.

## 1. The k-curve, corrected for stage ownership (option 2's basis)

gat1's GATK knob gives instance i the stages {s : s mod k = i}. That is 3/2 at k = 2, 2/2/1 at k = 3 and 2/1/1/1 at k = 4. The busiest instance sets the window, and the others block on the stage / ring order. So the measured C(k) at k = 2–4 is **not** C at k balanced instances. CEN1 §5's "τ grows only 9 % from k = 3 to 5, so the record is latency-bound per instance" read the k = 3 point uncorrected.

Corrected points: k_eff = 5 / n_max and τ_rec = 5·C / n_max. A linear fit τ = L + b·k_eff:

| row (gat1c) | L (exposed latency) | b (per co-running instance) | rms | C(6)/C(5) lin / quad / smem-floor | C(7)/C(5) |
|---|---:|---:|---:|---|---|
| SA SRQH 8K H32 | 7 282 | 1 862 | 1.7 % | 0.927 / 0.904 / 0.945 | 0.875 / 0.827 / 0.910 |
| full SRQH 8K H32 | 6 826 | 2 255 | 1.1 % | 0.937 / 0.945 / 0.947 | 0.892 / 0.908 / 0.911 |
| SA cp2SJ 8K H16 | 6 591 | 2 175 | 2.1 % | 0.937 / 0.953 / 0.949 | 0.892 / 0.926 / 0.914 |

- τ grows linearly with the number of co-running instances, and each added instance adds ≈ the record's issue work.
  - b ≈ 1.86 k cyc vs a work-issue floor of 1.82 k / 2.12 k with spin.
  - So C(k) = b + L/k: at k = 5, 1 840 (shared work) + 1 440 (exposed latency / 5).
- More records in flight and less exposed latency are worth the same thing. A 1 k-cycle cut of L at k = 5 is −6 %.
- k = 6 band: −5.5 / −7.3 / −9.6 %. Quadratic and smooth-max to the 85 % smem floor (2 660) are the ends.
- At k = 6, C ≈ 3 040 uses the smem port ≈ 74 % and issue ≈ 70 %, still under the floors. k = 7 begins to queue.

## 2. Option 2 (K6) resource ledger: server CTA, pk111 kernel.py

| resource | today | needed for 6 | status |
|---|---|---|---|
| warps | 32 / 32. WG0 (compute) deallocs to 24 after its empty role (SRG). WG2 sits at 24. Neither carries server work [verify WG2]. | WG0's 4 warps become instance 5 | OK |
| registers (setmaxnreg sum over 8 WGs) | 24 + 80 + 24 + 5 × 72 = 488 / 512 | 24 + 56 + 6 × 72 = 512 (dumper 80 → 56), or 24 + 80 + 6 × 68 | OPEN: the dumper peak is unmeasured; 68 leaves 3 over the decoration peak (65) |
| named barriers | 7 + inst (7–11), 14 SRG one-shot, 15 d34 GS (off on 5-instance routes), 1–6 chain roles | one instance barrier | OK |
| mbarriers | blocks of 5 ids per stage resource | ×6/5 re-index (dsp4 R6 PkdStorage4 precedent, < 1 KB, arena offset unchanged) | OK (code bit-rotted) |
| TMEM | Gram windows 5 × 32 at 256–415; ≈ 352 columns idle on servers | window at 416–447 | OK |
| **smem** | 231.9 / 232.4 KB. Arena 5 × 40 960 = 200 KB. s_out 16 KB (servers: lz X table 5 KB + stamps at 7 680). Side arrays (gt5 / rf5 / bt5 / br5 / btb5 / i16 / cvb) ≈ 9.6 KB. mbar 1 KB. | 6 × 40 KB = 240 KB, which is over the cap with nothing else allocated | **BLOCKED** |

**Why a stage is 40 KB (kernel.py 1579–1590).**

| bytes | content |
|---|---|
| 0–8 K | qd |
| 8–16 K | kd (w under RAH) |
| 16–24 K | ft |
| 24–32 K | GCS: the gcs scratch, then the Gram image, F_q at +4 096, inv′ / R_D at +6 144 |
| 32–40 K | V slot |

- The route runs P4_ = 0, so HALF is off. The fp32 gcs scratch (32 rows, 16 KB) then spans GCS + V before TAB.
- After TAB, the V slot holds v(ci) and then u (RAH).
- The k8 stage before RAH was 32 KB: dsp7 I6 fitted 6 stages at 233 112 B naive (664 B over), fixed by moving rf into the stage.

**A ≤ 34 KB server stage needs both of these:**
1. HALF on the SRQH server copy (the dsp4 path: gcs scratch of 16 rows = 8 KB). Its cost on SRQH is unmeasured.
2. No v / u in the server stage (LR).

With both, 6 × 34 816 = 208 896 B fits in the arena (204 800) plus the s_out head (8 192), once lz X moves to the s_out tail. That leaves 4 KB of slack. The 6th stage's side arrays (≈ 1.8 KB) go into the stage slack plus the s_out tail. Only the server copy and the server dumper see the new stride (both are server-only code), so the chain roles are untouched.

UIN instead of LR does not fit. It still needs Tβ (2 KB) next to R_D, which gives a 36 KB stage: 6 × 36 KB + lz X + side arrays is ≈ 5 KB over the server's 221 KB (arena + s_out).

## 3. Option 1 (u/w → the chain CTA): bytes, chain-side TC, where it binds

### 3.1 Bytes

| | today (RAH + LZD) | LR | UIN |
|---|---|---|---|
| server HBM reads | q, k, g, β, **v 8 KB** | −8 KB (no v) | −8 KB |
| server stage | 40 KB (v / u in the V slot after TAB) | V slot free after TAB (34 KB with HALF) | V slot free after TAB, + Tβ 2 KB |
| L2 ring per record | record + U ring 8 KB | −8 KB u, +4 KB (LK8 has no DR / LZD) → **−4 KB** | −8 KB u, +2 KB Tβ → **−6 KB** |
| chain HBM reads | u from L2 (U ring) | v 8 KB via the loader TMA (k8 path) | v 8 KB via the loader TMA |
| DRAM total | – | unchanged | unchanged |
| chain ring busy (35.9 cyc/KB, sup1) | – | −144 cyc/record (ring floor 819 → 790 / chunk; only H16 non-CP cares) | −215 |

### 3.2 Chain-side work per 32-token chunk

| form | tensor pipe | CUDA-core / smem on the chain SM | where | adopted δ_c (lo / central / hi) |
|---|---|---|---|---|
| LR-T transposed (M = 128 d, N = 32 t, K = 32 j; W and U: 4 UTCHMMA) | 4 × 17.25 = **69 cyc** | LDTM 32 KB (16x256b, fragment layout) → F2FP → STSM.trans into the kd′ / V slots: ≈ 200 warp-instr, 128 wf | 2nd issuer (an idle wg2 warp / prep lane) after FIN(t); TMEM 448–511; the chain's idle prep warps convert (their warp ids cover all 4 lane quarters) | +0.5 / **+1.5** / +3.5 % |
| LR straight (M64 padded, N128) | 4 × 63.9 = 256 cyc | rows land in lanes 0–31 only, so one warp converts | – | rejected |
| LR-H (existing HMMA u/w block on the chain prep warps) | 128 HMMA (mma.sync: possibly shares the tensor datapath) | 708 warp-instr, 352 wf | 48-reg chain prep copy (u/w peak 38) | +2 / **+4** / +8 % |
| UIN | identity pair N16 → (v, Tβ) pair N32: +≈ 16 cyc, pre-hand-off | 0 | MMA warp (VI2 site) | 0 / **+0.3** / +0.9 % (R-NID: the identity pair is worth 0.25–0.9 % of the H16 route) |

- Supply-bound rows: the u/w latency after landing (≈ 0.3–0.5 µs) only shifts the pipeline once. Only contention costs per chunk.
- **H16 / CP (chain or co-bound): any δ_c loses 1:1.**
  - At H16 non-CP every leg has slope ≈ 1 (inj1) and the servers idle.
  - CP is co-bound: LR-T at CP 8K is 1.002 central.
  - So LR is an **H32-only router knob, off at H16 and at CP.**
- Break-even δ_c at 8K H32 is 1.9 / 3.3 / 3.9 % for record cuts of −5 / −10 / −13 %.

### 3.3 Run model

H32, per T: T = I + L·smax_p(σ·(1 + x), c·(1 + δ)).
- T today = sc1 route × srq1 paired ratio.
- I = 18.7 µs.
- c = 0.5218 µs/chunk.
- (σ, p) are anchored two ways:
  - **A**: lv2's measured run sensitivity, 0.2 per 1 % record.
  - **B**: server-alone 0.953 × SRQH 0.916, which gives srq1's ≈ 0.35.
- The table's central value is the mean of A and B. The band takes the extremes over both models and the δ / x corners.

CP uses h16_price with r_cp / r_route ÷ (1 + x), T16 × (1 + δ), and the router's option list.

### 3.4 Where LR's run value really lives

LR gives RA's shorter chain at k8 + lz record cost. ralz1 §3's crude route model (pre-SRQH constants; its error exceeds small margins):

| H | 24–32 | 36 | 40 | ≥ 44 |
|---|---|---|---|---|
| LR vs today's best | ≥ 1.005 (hard max: chain-bound) | **0.90–0.93** | **0.94** | 1.00 (servers bind either way) |

- So LR's best run-level cells are the RA-off crossover band (H ≈ 36–42) and B > 1 batches with 36–48 chains (bnd1 B > 1 rows flagged RA-ON-CANDIDATE).
- These are not Kimi's B = 1 shapes (H32 / H16 / H8 / H4).
- This is the switchable-knob argument (memory lb-levers-must-be-switchable) for building LR once δ_c is known, not a reason to build it now.

## 4. Reachability ledger (record cost, cycles at 1.79 GHz)

| stack | cyc | µs·SM | Δ |
|---|---:|---:|---:|
| today (SRQH SA) | 3 275 | 1.83 | – |
| in-place stack (CEN1 levers, realistic −6 %) | 3 078 | 1.72 | −6 % |
| + UIN | 2 955 | 1.65 | −10 % |
| + LR (instead of UIN) | 2 771 | 1.55 | −15 % |
| + LR + K6 (needs HALF + dumper 56 regs) | 2 568 | **1.43** | −22 % |
| + LR + K7 (infeasible) | 2 423 | 1.35 | −26 % |
| all optimistic corners (−8 % × −13 % × k6 quad) | 2 370 | 1.32 | −28 % |

Floors at today's op counts are issue 2 119 and smem 2 260 wf-eq (100 %). With LR they drop to issue 1 942 and smem 1 780, so the floors stop binding. The exposed latency L then becomes the wall.

## 5. Recommended next step

No record-cost build clears the run-level bar today. LR-T's central H32 geomean is 0.986, which passes ADOPT ≤ 0.990 only if δ_c ≤ ~1.5 %. UIN at 0.991 and K6 (blocked) do not.

The one step worth money is a **chain-side δ_c probe, round uwc1**, because LR is the largest record lever and K6 depends on it.

- **Fork:** pk112 = pk111 plus timing-only injection on the chain CTA of today's routes, results discarded. Two arms:
  - **(a) LR-T work:** 4 UTCHMMA (Wᵀ, Uᵀ from the landed record's kd / u slots and inv′ as stand-in operands) issued by an idle wg2 warp after FIN(t), commit and wait, then LDTM / F2FP / STSM.trans into a scratch smem region (the s_out tail or the dead V copy), on the chain's idle prep instance.
  - **(b) LR-H work:** the in-SM u/w HMMA block run per ring chunk on the idle chain prep warps.
- **Rows:**
  - 1×8K H16 non-CP: chain-bound, so it gives δ_c directly.
  - 1×8K / 16K H32: the run-level answer.
  - 8K CP: the knob-off check.
  - Plus an A/A.
- **Cost:** ≈ $0.35 Verda spot, 1–2 d to build with the usual G0 / chain-identity / spill gates.
- **Decision:**
  - δ_c(H16) ≤ 1.5 % for (a) → build LR-T as an H32 + RA-band knob (6–9 d).
  - (b) ≤ 2 % → LR-H instead (cheaper, can be bitwise).
  - Both above 3 % → close option 1; the prep target is then capped near −10 % (in-place + UIN).
- **$0 riders on the same build:**
  - the dumper's `-lrm` register peak (K6 needs ≤ 56);
  - HALF on the SRQH server copy (census + ilp1 sim);
  - the chain-CTA TMEM free map (448–511).

**If the user's aim is run time rather than the record cost itself,** the frank recommendation is to put the next rounds on the chain side. H32's chain floor allows only 4–6 %, and CP is co-bound. Prep levers re-gain value once the chain is faster.

## 6. Grep of the record (ideas already closed or priced)
- Merging passes always loses (5 / 5, incl. B200 p7). Splitting phases is O3a, closed by its mechanism.
- dsm1: DSMEM push NO-GO.
- ilp1:
  - 6th instance "infeasible" (registers, warps and barriers are in fact solvable; smem is the real block, §2);
  - scan-as-MMA / server-side u/w tcgen05 ≈ 0;
  - x-lite 0…−3 %;
  - 4 instances +13…+27 %.
- prc2: server tcgen05 round trip hung at k = 5.
- dtm1: decoration TMEM NO-GO; gcs TMEM illegal.
- lv2 / smr1: SHFL / MUFU removal ≈ 0; smem removal 0.22–0.27 C/wf; SPIN ≈ 0.
- RA history:
  - in-SM RA lost 15–38 % on 9-29 because there was no free warpgroup (reassociation-loses-on-b200);
  - the hybrid reversed it (ra-wins-on-hybrid-chain), so the chain CTA's idle prep warps are the "free warpgroup" LR needs;
  - ralz1: k8 : k8 + lz : RA : RA + lz = 1.00 : 1.12 : 1.15 : 1.29.
- dsp7 I6 / dsp4 R6: 6-instance / 6-stage chain-CTA code exists (pre-RAH, 32 KB stages).
- RW (fold Tβ into W·A, chain-step-levers 11-29): still unpriced. UIN is a priced special case on the u side.
