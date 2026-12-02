# CEN1: audit and re-census of the prep (server) record on the real SRQH server copy (12-01; $0, nothing built, nothing rented)

Scripts and outputs: `(research file)`
- `cen1_census.py` → `census/cen1_census.{json,txt}`
- `cen1_compact.py` → `census/cen1_compact.md`
- `cen1_levers.py` → `census/cen1_levers.{json,txt}`
- `inj_loc.py` → `census/inj_loc.json`
- helpers `blocks.py` / `lines.py` → `census/blocks_*.txt`

**Region rule.** The SRQH server copy is the code from `USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x48` to the next USETMAXREG. On SA-GK5-SRQH
that is SASS lines 1971–4425, 2 454 instructions. The kernel tail is the chain-CTA prep copy at 48 registers.

## 1. Audit: which rounds looked at the wrong copy

| round | what located the code | affected? | what still stands |
|---|---|---|---|
| srt1 trace (pk105) | SRT stamps in the first fused loop of all 3 copies (source level) | **No.** The H32 rows ran the then-live route `lzf5dx` (copy 1, 48 regs, no SRG). cp2SJ / row (d) ran copy 2. | Record-span shares (work 0.65 / barrier 0.20 / TMA 0.07), SAK, dumper legs: all stand. For today's SRQH H32 base the H32 shares are indicative only (other program). |
| srt1n ncu (`srt1_ncu.py`) | USETMAXREG role (0x30 / 0x48); record loop = the executed back edge with the largest body holding ≥ 8 UTCHMMA; executed counts per line | **No** (execution-weighted). H32 page = role 0x30 = copy 1. cp2SJ page = 0x48, but the pk104 compile (restore rounds 43 instr vs 33 today). | Unit utilisation, stall mix, cp2SJ phases. "u/w is the largest smem phase" was copy 1. On SRQH the decoration is larger (457 vs 352 wf / record). |
| ilp1 | the srt1n pages; registers from `nvdisasm -lrm` aligned to the page by address | **No.** Its "SRQH" is the pk104 cp2SJ compile. | All conclusions: in-phase ILP spent, x-lite, 6 instances infeasible, 4 instances +13…+27 %. |
| gat1 (pk106) | timing only (GAT stamps). The GATK loop is generated inside copy 2. | **No** | The k-curve C(k). |
| itf1 (pk107) | ncu k1 / k5 of SA-GK5-SRQH through `srt1_ncu`: role 0x48, loop rel 142–2214 (the outer GATK loop) | **No.** Two caveats: (1) per-record values were divided by 8 192, not the 8 032 served records, so they are 2 % low; (2) the out-of-line retry stubs are left out of `inst_per_record`. | The inflation split and the k1 → k5 stall growth. **Its k5 export is the base for this census** (opcode-identical to pk110 off, see G0). |
| prc1 / prc2 (pk108 / pk109) | `inj_loc.py`: an opcode diff of every SA injection build against its base | **No.** Every payload (L D S H X F C M B; Q T R Y P) sits inside the server copy's record loop: site d at rel ≈ 1081 (before the s19 BAR), site s at ≈ 800–817 (before s12), site u at ≈ 2220–2242. Side effect: every PRC build also re-schedules the restore region (+60…+146 lines in the server copy; V4 presence ≈ 1.02). Prices are slopes in the runtime n, so they stay valid. | **The prices stand as injection prices.** lv2 showed they do not transfer to removal for SHFL / MUFU. ALU removal ≈ 0.6 × the issue price. smem removal is untested. |
| prc1 lever inventory | the ilp1 'cp' page (0x48, pk104) | Right copy, older compile; counts match today ±2 %. | **Superseded.** Lever premises (dtm1 / lv2) and pricing (injection) fail. The loop-top pool is 694 there vs 1 137 on SA-GK5 (GATK adds the outer loop). |
| dtm1 | `allins[-n72:]` = the kernel tail = the chain-CTA prep copy | **Yes.** Its "≈ 814 warp-instr of re-derived addresses" belongs to that 48-reg copy (real RPH pool ≈ 325 SA / 400 route). Also wrong: "addresses recomputed every round" (ptxas hoists them in the real copy). | **The TMEM NO-GO stands.** It rests on dataflow and source, and the decoration op counts are equal in both copies (64 LDS.128, 48 STS.128, 128 SHFL, 292 MUFU here). |
| lv2 v1 → v2 | v1 tail (wrong); v2 = after TRY_ALLOC 0x48 | v1 yes, superseded by v2 | v2 predictions and the measured result (RPH −1.3 % hit, DN2 ≈ 0, KEEP) |
| HANDOFF_PREP_1201 lever list | prc1 levers + prc2 TMEM levers | right copy; wrong premises / prices | lever 1 false (dtm1); 3 false (lv2); 4 ≈ 0 measured; 5 under-counted (see §3); 7 ≈ 0 (MUFU removal); 2 / 8 unverified smem; "Σ ≈ −23 %" is now ≈ −7 % (ALU + spin) + RPH, smem part unknown |

## 2. Corrected census

**Basis.** Measured per-line "Instructions Executed" from `(research file)` (SA-GK5-SRQH, 1×8K H32, k = 5).

**G0.** The export's SASS is opcode-identical, line by line, to the pk110 bits-off build over the whole kernel (7 336 / 7 336). Per lv2's
G0 chain, pk110 off = pk109 = pk108 = pk107.

**Records.** Served records = (inner record-loop head executions) / 4 = **8 032**. Retry stubs are attributed to their try-wait.

**SA-GK5-cp2SJ.** No ncu of this build exists. Its server copy is opcode-identical except 24 loop-top lines. Its census is the SRQH weights
carried through the alignment (cp:xfer). Cross-check against srt1n's measured cp page (pk104, non-GATK):
- **heavy ops identical** (every smem width, SHFL, MUFU, FP32, cvt / unpack, HMMA, tcgen05, BAR within 1 %);
- the ALU-class part differs: pk104's non-GATK loop top has **−460 uniform ops**, fewer spins (mbarrier 203 vs 494, branch 326 vs 512)
  and 14 spills (pk104 copy 2);
- total 7 494 vs 8 492;
- CP-specific multiplicities: outer loop 6.02 vs 5.02 executions / record, lz spin 17.5 vs 32.7.

Warp-instructions per served record (4 warps summed), SA-GK5-SRQH:

| phase | total | smem (LDS 16/32/64/128; STS 16/32/128; LDSM/STSM) | SHFL | MUFU | FP32 | bf16 cvt + unpack | int ALU | uniform + LDC | branch + NOP | BAR | mbar | HMMA / tc05 | smem wf | stall share |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| loop top / set-up | 1 157 | – | 0 | 4 | 12 | 0 | 169 | 885 | 50 | 0 | 0 | 0 | 0 | 0.134 |
| TMA issue | 117 | – | 0 | 0 | 0 | 0 | 12 | 73 | 15 | 0 | 4 | 0 | 0 | 0.025 |
| ring wait (RFREE / SFREE + stubs) | 758 | – | 0 | 0 | 0 | 0 | 188 | 28 | 192 | 0 | 350 | 0 | 0 | 0.095 |
| TMA wait (+ stubs) | 140 | – | 0 | 0 | 0 | 0 | 35 | 0 | 41 | 0 | 64 | 0 | 0 | 0.084 |
| scan (+ beta) | 1 084 | LDS.16 129; STS.32 145 | 0 | 133 | 295 | 130 | 174 | 57 | 12 | 8 | 0 | 0 | 283 | 0.090 |
| lz exchange | 292 | LDS.32 44 (33 = flag poll) | 0 | 0 | 7 | 0 | 81 | 71 | 89 | 0 | 0 | 0 | 52 | 0.037 |
| decoration | 1 976 | LDS 4 / 64 (.128); STS 8 / 48 (.128) | 128 | 292 | 688 | 448 | 252 | 20 | 12 | 12 | 0 | 0 | 457 | 0.180 |
| Gram (issue + image) | 433 | LDS 4, STS 4, STSM 8 | 0 | 4 | 60 | 32 | 228 | 55 | 19 | 4 | 0 | 8 UTCHMMA + 1 LDTM | 44 | 0.032 |
| Gram wait (+ stubs) | 151 | – | 0 | 0 | 0 | 0 | 37 | 0 | 41 | 0 | 72 | 0 | 0 | 0.015 |
| solve + combine + A1 scale | 425 | LDS 31 / 6 / 8; STS 6 / 9 | 21 | 0 | 54 | 69 | 150 | 30 | 17 | 16 | 0 | 8 HMMA | 93 | 0.075 |
| restore / post | 1 126 | LDS.128 46; STS.128 29.5 | 0 | 0 | 128 | 319 | 408 | 107 | 88 | 0 | 0 | 0 | 332 | 0.125 |
| u/w | 708 | LDS.64 16; LDSM 48; STSM 32 | 0 | 0 | 128 | 128 | 176 | 36 | 4 | 12 | 0 | 128 HMMA | 352 | 0.079 |
| dumper hand-off (TAB / VFULL / QK + DR relayout) | 62 | LDS.128 4; STS.128 4 | 0 | 0 | 0 | 0 | 32 | 0 | 7 | 12 | 3 | 0 | 48 | 0.018 |
| pro / epilogue | 48 | – | | | | | 6 | 34 | 5 | | | | 0 | 0.012 |
| **total** | **8 477** | LDS 160 / 58 / 16 / 122; STS 1 / 163 / 90; LDSM 48; STSM 40 | **149** | **433** | **1 372** | **1 126** | **1 948** | **1 395** | **592** | **64** | **494** | 136 + 9 + 4 | **1 660** | 1.000 |

The full class split (EX2 / RCP / RSQ / TANH, FP32x2, LDG / STG / TMA / stamps, spills) is in `census/cen1_compact.md` and
`cen1_census.txt`. There are no spills in the record loop (0.3 / record, outside it). LDG / STG = 40; TMA = 9 UTMALDG.

**Loop trips per record** (per warp unless stated):

| loop | trips | note |
|---|---|---|
| GATK outer loop | 1.255 | 17.4 per GATK unit |
| inner record loop | 1 | |
| lz flag spin (rel 755–758) | 8.2 at k5 / 0 at k1 | |
| lz accumulate (766–775) | 2.5 per entry | 0.75 entries |
| decoration loop (SVQ ×2 body) | 2 | = 4 trips |
| post pass (1649–1674) | 6 per entry | f_r = 0.75 → 4.5 per restore warp |
| restore rounds | 6 | 5 on 3 warps + 1 guarded on 1 warp |
| try-wait retries per record | RFREE 165 (k1: 0), GRAW 25.7 (2.8), GRAM 34 (7.7), SFREE 6 | |

**Spin.** Spin issue at k = 5 is ≈ 1 180 warp-instr / record (14 %): ring 758, TMA 140, Gram 151, lz poll 131. At k = 1 it is ≈ 200.
Work issue is ≈ 7 300.

**Program caveat.** C0 = 3 286 and this census are on the **SA-GK5 stamp program**. The production route SRQH copy is a different schedule
(2 294 instr, alignment ratio 0.66; heavy ops identical by lv2's gates). Its loop top is smaller: outer top 108 vs 143 lines, record top to
the RFREE wait 31 vs 112. So ≈ 350–460 of SA-GK5's 1 157 loop-top instr per record (the pk104 non-GATK page has 460 fewer uniform ops) are GATK / stamp harness
that production does not run.

## 3. Rebuilt lever list (calibrated removal prices)

**Prices** (C = cyc / rec / SM per warp-instr removed, 8K H32 SA):

| class | removal price | source |
|---|---|---|
| ALU issue | **0.14** [0.10, 0.24] | lv2 RPH: −43.7 C for −324.5 ALU ⇒ 0.135–0.150 = 0.6 × the injected FFMA price |
| SHFL / MUFU | **0.10** [0, 0.16] | lv2 DN2: (2.6 + 48 × 0.14) / 96. This is an issue slot, not prc1's 0.48–1.0 |
| spin issue | 0.10 [0, 0.14] | |
| LDS / STS / LDSM / STSM | **unverified** | low = issue only (0.14); high = 0.6 × injection (LDS.128 1.93, STS.128 2.45, LDSM 1.54, narrow ops 0.48 / wf) |

**Run-level sensitivity:** H32 0.20 (lv2); CP 0.30 [0.10, 0.50] (lv2 prior).

| rank | lever | mechanism | record % H32 (band) | run % H32 | record % CP | run % CP |
|---|---|---|---:|---:|---:|---:|
| 1 | LOOPTOP | per-unit plan words / position divisions / stage selects carried in uniform registers; skip non-owned outer trips; 50 % of a 1 137 pool | **−2.4** (−1.7…−4.2); production route ≈ −1.5 (pool ≈ 750) | −0.48 | −1.8 | −0.55 |
| 2 | SPIN | try-wait with a suspend-time hint / nanosleep back-off; back-off on the lz flag poll; 75 % of the k5 − k1 spin (976) | **−2.2** (0…−3.1) | −0.45 | −1.7 | −0.50 |
| 3 | RPH (built, bit 151) | restore / post address hoist | **measured −1.3** | −0.3 (measured −0.5 with DN2) | **measured +1.0** | +0.2…+0.8 |
| 4 | RESTORE-MAP | 4-warp decoration-matched map on top of RPH (50 % of the residual 278) | −0.6 (−0.4…−1.0) | −0.12 | −0.4 | −0.13 |
| 5 | DECO-ADDR | decoration swizzle addresses hoisted across trips (40 % of 280) | −0.5 (−0.3…−0.8) | −0.10 | −0.35 | −0.11 |
| 6 | SCAN-ALU | 40 % of 239 | −0.4 (−0.3…−0.7) | −0.08 | −0.3 | −0.09 |
| 7 | GRAM-ALU | 30 % of 301 | −0.4 (−0.3…−0.7) | −0.08 | −0.3 | −0.09 |
| – | DN2 (built, bit 152) | | measured ≈ 0 | 0 | ≈ 0 | 0 |
| – | RCP-NEWTON / any MUFU cut | | **+0.7** (loses: the added FFMAs cost more than the MUFU frees) | | | |
| smem | UW-TMEM | u/w operands via tcgen05 (−96 smem warp-instr, +1 round trip ≈ 38 C) | **+0.7 (low) / −4.0 (high)** | +0.15 / −0.79 | +0.8 / −2.5 | +0.2 / −0.7 |
| smem | SCAN-VEC | raw g read row-wise (LDS.128) + cross-lane scan | −0.4 / −1.5 | −0.08 / −0.30 | −0.3 / −0.9 | |
| smem | RESTORE-TMEM | dtm1 option A | +0.7 / −0.8 | | +0.7 / −0.2 | |

**Totals.**
- **Unbuilt ALU + spin stack (additive): −6.5 % central** (−10.5 % at the full issue price). With RPH: ≈ −7.8 % record → **≈ −1.6 % run at
  H32**. CP: −4.9 % record, ≈ −1.5 % run.
- No ALU lever reaches lv2's −1 % bar except LOOPTOP and SPIN. Only those two are worth a PREREG.

**smem-removal calibration probe** (proposed round **smr1**, fork pk111 = pk110 + 4 compile-time group bits + a runtime fraction word,
like HY_PRC 25).

*Mechanism.*
- Each LDS / STS / LDSM / STSM of one group is emitted as predicated inline PTX (`@p ld.shared.v4`, `@p st.shared.v4`, `@p ldmatrix`,
  `@p stmatrix`).
- p = ((record index & 3) ≥ j), with j ∈ {0, 1, 2, 4} as a runtime word, so one kernel per group serves the whole ladder.
- A predicated-off instruction **still issues but makes no LSU / MIO transaction**. The slope over j therefore prices the smem part of
  removal alone, with issue held fixed. The full removal price = slope + 0.14.
- A compile-time DEL arm (ops deleted, consumers fed a constant) checks the split: DEL − PRED should be ≈ 0.14 per op.
- Timing-only: stale registers. SA arms are not gated on bitwise (prc1 / itf1 lesson). Flag / ring words (lz poll, mbarriers) are excluded.
  The groups have no data-dependent branches.

*Groups.*

| group | ops removed per record |
|---|---|
| UW | LDSM 48 + STSM 32 + LDS.64 16 |
| RESTORE | LDS.128 46 + STS.128 29.5 |
| SCAN | LDS.16 129 + STS.32 145 |
| DECO | LDS.128 64 + STS.128 48 |

*Gates ($0).*
- Server-copy heavy-op multiset equal to pk110 (predicate operands only, ≤ 4 extra uniform ops).
- Chain roles identical, no new spill.
- An A/A arm at j = 0.

*Predictions to separate.* Full-removal arms, H-INJ (removal = 0.6 × injection) vs H-ISSUE (smem costs only its issue slot):

| group | H-INJ | H-ISSUE (PRED arm) |
|---|---:|---:|
| UW | −5.1 % | 0 ± 0.3 % |
| RESTORE | −4.9 % | 0 ± 0.3 % |
| SCAN | −4.0 % | 0 ± 0.3 % |
| DECO | −7.3 % | 0 ± 0.3 % |

*Measurement and cost.* SA stamp τ at 8K H32 SRQH and cp2SJ, 16 interleaved rounds × 2 calls (lv2 protocol). One Verda spot rental
≈ 4 min ≈ $0.35.

**This probe decides whether any smem lever (and the target) is live.**

## 4. Reachability verdict

**The target.** At this base's clock (3 286 cyc = 1.83 µs·SM), 1.33 µs·SM = **2 389 cyc (−27 %)**. The quoted 2 100 cyc (−36 %) equals
1.17 µs·SM (it is the 2.10 → 1.33 ratio applied to cycles). Both are judged here.

**Floors**, with today's op counts:

| floor | value |
|---|---|
| issue | 8 477 / 4 = 2 119 cyc (work only 1 824). Today 64 % of peak issue. |
| smem port | 1 660 LSU wf (measured) + ≈ 600 TMA / dumper wf-eq = 2 260 → **2 260 cyc at 1 wf/cyc, 2 660 at 85 %**. Today 69 %. |

- 2 389 needs the smem port at 95 % *and* issue at 89 % at once.
- 2 100 is below the 100 % smem floor.

**Instruction cuts cannot reach it.**
- Every ALU-class instruction in the server copy (3 935 incl. spin) removed at the calibrated 0.14 gives −16.8 %. At the full issue price
  it gives −28.7 %. That is an impossible 100 % removal.
- Realistic ALU / spin levers + RPH ≈ **−8 %** (≈ 3 020 cyc ≈ 1.68 µs·SM).
- SHFL / MUFU cuts are worth ≈ 0.
- Only smem wavefront cuts can bend the floor. They are unverified for removal (§3 probe). Even at the high price, the realistic smem levers
  add ≈ −5…−10 %, and the floor then still needs the port at ≥ 90 %.

**Structural options** (mechanism → rough bound on record cost):

1. **Fewer smem wavefronts per record**, so the floor moves:
   - u/w and Gram image TMEM-resident (tcgen05 TS);
   - record bytes written to global by the producing warps instead of the dumper's smem re-read (≈ 300 wf-eq);
   - restore re-reads from TMEM.

   Bound: −15…−25 % wf-eq ⇒ floor 1 700–1 900 cyc. **This is necessary for −27 %, and only pays if smr1 shows smem removal is priced.**
2. **More records in flight per SM** (a 6th instance or 2-deep instances), funded by smem freed in (1).
   - The k-curve says per-instance τ grows only 9 % from k = 3 to 5 (16.0 k → 17.5 k), so the record is latency-bound per instance.
   - Each added instance ≈ −10…−13 % until the issue / smem floors bind (at ≈ 2 400–2 650 cyc).
   - ilp1: infeasible today (smem 231.9 / 232.4 KB, 16 barriers, 488 / 512 regs).
3. **Fewer instances with more registers: NO.**
   - C(3) / C(5) = 1.39 (gat1c / itf1), because τ barely drops with k.
   - ilp1: the SSA / ILP ceiling on SRQH is 0, so extra registers buy no τ.
4. **Work split: u/w (RAH) to the chain CTA's tcgen05** (the chain's own MMA, smem operands already there).
   - Removes 708 warp-instr + 352 wf from the server record (−8 % issue, −16 % wf-eq) ⇒ ≈ −8…−12 % record at H32.
   - Lengthens the chain step: loses at H16 / CP where the chain binds (inj1 / bnd1). An H32-only router knob.
5. **tcgen05 inside the server** (scan-as-MMA, u/w TS):
   - ilp1: scan-as-MMA 0, u/w on tcgen05 0 or worse;
   - prc2: Qa round trip hung at k = 5;
   - calibrated prices: ≈ 0 unless smem removal is priced.

**Verdict.**
- **Not reachable by instruction cuts in the server program** (ceiling ≈ −8 %, ≈ 1.68 µs·SM).
- −27 % needs (1) + (2) together, both gated on smr1.
- −36 % (2 100 cyc) needs the smem traffic itself cut ≥ 21 % at 85 % port utilisation, plus issue ≤ 7 140 / record. Only (1) + (2) + (4)
  together bound that low.
