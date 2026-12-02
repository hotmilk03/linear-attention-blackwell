# Profiles: what was measured inside the kernels, and how

These are summaries of the profiling rounds behind `NOTES.md`, taken on B200s between 11-20 and 12-01. All are text: the raw
`.ncu-rep` files and traces are not shipped, because they are large and their source pages embed build paths.
- **Arm names** are research-era names. `lzf5dx_rahWTME_x5rnq1_w4` is the frame the H16 route uses today; `k8` is the sequential
  reference kernel.
- **"(research file)"** marks where a path to a file that is not in this repo was removed.

## Files

| file | what it measured | headline |
|---|---|---|
| `chain_legs_tr1.csv` · `raw/tr1_chain_legs.md` | in-kernel clock trace of one chain step at 1×8K H32, one row per lever as it was added | period 1 796 → 1 029 cyc per chunk (995 → 583 ns) from the stock hybrid to the route frame; each row is bitwise equal to its untraced twin |
| `raw/hy1_h16_decomposition.txt` · `raw/hy1_summary.json` | where the H16 hybrid loses time against a chain-only replay | replay / route 0.92; the untraced gap of 7.5 ns per chunk = clock 9.3 + supply 0 + legs 2.0 + residual −3.8 |
| `raw/hy2_tcgen05_microbench.txt` · `raw/hy2_summary.json` | prep alone vs. prep co-running with the chain; tcgen05 microbenchmarks (part B) | chunk-0 prep 11 301 cyc alone vs. 17 275 co-run (×0.65); a cooperative-prep model gains ≤ 0.85 % → not built |
| `raw/abl_ablation_ladder.txt` | the ablation ladder: each lever added in turn, timed on one box, with FP64 errors and SM clock | 7 rows (H 4–96); per step Δ time, Δ cycles, Δ clock |
| `raw/abln_ncu_per_stage.md` | ncu of every ablation stage: TC busy, issue %, smem wavefronts per request, stalls, L2 hit | column definitions at the top of the file |
| `raw/cen1_prep_census.md` | static SASS census of the prep (server) program, by phase and op class | instruction cuts alone cap at about −8 %; −27 % needs smem wavefront cuts as well |
| `raw/str1_prep_structure.md` | model of prep structure options (instances per SM, tiling) | best ≈ 1.43 µs·SM per record; little value on the run, because the chain sets the floor |
| `raw/smr1_smem_removal_price.md` | price of removing smem traffic from the prep | 0.22–0.27 cyc per wavefront (partial) |
| `raw/gat1_prep_gate.md` | lone vs. five co-run prep instances; one-buffer RFREE gate | co-run inflation ×1.8–2.0; the gate is worth ≈ 0 |
| `raw/prb1_cp_back_end.txt` | CP back end at H8 4K / 8K: fixed cost, waits, M sweep | fixed cost 11.7 µs (8K) / 6.2 µs (4K) is the largest lever |
| `raw/prep_diagnosis_summary.md` | all prep rounds 11-30 … 12-01 in one table, and the lever list with net prices | levers sum to about −23 % record cost |
| `prep_op_prices_prc1.csv` | price of one added op in the prep at 5 co-run instances (τ cycles) | STS.128 20.7, LDS.128 16–18, LDSM 13.1, barrier 10.5, MUFU 3.7–5.2, SHFL 2.3–3.8, FFMA 1.2–1.9 |

## How to re-measure

**ncu.** This needs a box that exposes the counters: Verda did, vast refused them. `tools/ncu.py` does all of the below (see the
main README, "Profiling"); by hand, profile one call per process:

```
ncu --profile-from-start off --clock-control none --cache-control none \
    --section SpeedOfLight --section WarpStateStats --section SchedulerStats \
    --section InstructionStats --section MemoryWorkloadAnalysis_Tables \
    --nvtx -f -o out/<arm> python your_script.py        # wrap the one call in cudaProfilerStart / Stop
ncu -i out/<arm>.ncu-rep --page raw --csv --print-nvtx-rename kernel > raw.csv
python tools/ncu.py parse raw.csv                    # per-arm metric table
```

- **`--clock-control none`** is required. The default locks the base clock, which distorts trade-offs between units by up to 8×.
- **`--cache-control none`** keeps L2 reuse between kernels. The default flushes the cache before every kernel.
- **Memory throughput.** ncu prints two "Memory Throughput" rows, one in % and one in GB/s. Read the GB/s row.
- **TIRx** runs as two kernels that overlap on the GPU. ncu serialises them, so add their times only as an upper bound.

**In-kernel clock trace.** `tools/ktrace.py` builds an arm's traced twin, runs it, checks it bitwise and writes the leg tables
(main README, "Profiling"). Underneath, the persistent kernel has a trace build:
- **Turn it on:** `kda_b200.persistent.forward.KNOBS["trace"] = 1`. It is a separate compiled variant: it JIT-compiles on first use unless it was precompiled.
- **Run it eagerly once.** Do this before any CUDA-graph capture: the graph run reuses the buffer that the eager run filled.
- **Read it** from `TRACE["buf"]`, with the plan in `TRACE["meta"]`. Stamps are `clock64` per CTA at fixed points of the chain step.
- **Watch the stamp after a barrier.** A stamp right after a `bar.sync` reads the time before the barrier released.
- **Parser:** `tools/trace_parse.py`; `tests/test_profiling.py` regenerates `chain_legs_tr1.csv` and the abln tables from the raw
  stamps / CSVs in `tests/ref/profiling/`.
- **Bitwise:** every traced row above was checked bitwise equal to its untraced twin; check the same before trusting a new trace.
