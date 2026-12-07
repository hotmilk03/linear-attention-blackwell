# kda-b200: KDA chunked prefill on B200

Kimi Delta Attention (KDA) prefill for NVIDIA B200 (sm_100a). A persistent CuTe-DSL kernel runs the serial chunk chain on a few SMs and
moves state-independent work ("prep") to server SMs through an L2 record ring. Context-parallel worlds split short-H calls into pieces.
A per-shape router picks the arm.

This is research code, not a product: every lever of the generator is still a knob, so the repo is also the place to keep
experimenting. `tests/` and `bench/` pin the current behaviour, so a change can be checked against the routed results.

## Result (B = 1, one sequence per call, B200)

ratio = ours / best SOTA on the same box; lower is better. Findings behind the design (closed levers, ceilings): `NOTES.md`. All 39 routed cells are below 1 (0.48–0.88). 27 are direct same-box
measurements; 12 are estimates composed from paired runs (`estimate` in `routes.json`).

| H | T | arm (world) | ratio | best SOTA |
|---|---|---|---|---|
| 32 | 2K–32K | route (servers + chains) | 0.61–0.74 | TIRx |
| 16 | 4K–128K | cp N=2 | 0.64–0.75 | FROST / small-bh fp32 |
| 16 | 2K | route | 0.80 | small-bh fp32 |
| 8 | 2K–128K | cp N=3–4 (sf) | 0.70–0.88 | FROST |
| 4 | 8K–128K | ph (pieces as heads) | 0.62–0.87 | FROST |
| 4 | 2K–4K | cph (CP-H) | 0.61–0.71 | FROST / small-bh |
| 2, 1 | 2K–128K | ph | 0.48–0.78 | FROST / CAKE CP / small-bh |

**Every shape: `RESULTS.md`.** It has, per shape, ours, the best SOTA, the speed-up and every SOTA arm's time, in two parts:
- B = 1, H 1–32 (current arms; reproducible here);
- H 48–96, batches of sequences, h0 variants (old arms; they run in the package and match the old code in the dry-mode gate, but the times were not re-measured).

**Speed-up vs the best SOTA**

| part | best SOTA | FlashInfer default | inst |
|---|---:|---:|---:|
| 1 | 1.14–2.10× | 1.6–7.4× | 1.9–6.9× |
| 2 | 41 wins, 3 ties, 1 loss, 6 SOTA-only rows (H4 batches) | – | – |

**inst** (FlashInfer's shipped persistent kernel) is never the best SOTA in part 1. In part 2 it is the best on 17 of 51 rows: H ≥ 64
batches, H96 at 32K, and B > 1 batches with h0 = 0.

Per-cell values are in `kda_b200/routes.json`. Precision: FP64 gate vs the sequential reference kernel k8, O ≤ 1.5×, S ≤ 4×; every
routed arm passes (O worst ≈ 1.03× k8). The metric, the thresholds and the model-level study behind them are in `NOTES.md` §7.

## Use

```python
import kda_b200
# q, k, v, g: [1, T, H, 128] bf16; beta: [1, T, H] bf16 logits; A_log: [H] fp32; dt_bias: [H*128] fp32
# initial_state: [1, H, 128, 128] fp32 ('vk' layout) or None
o, final_state = kda_b200.kda_prefill(q, k, v, g, beta, A_log, dt_bias, initial_state)

c = kda_b200.make_call(q, k, v, g, beta, A_log, dt_bias, initial_state)    # owns its buffers; CUDA-graph capturable
c(); c.out, c.st
kda_b200.make_call(..., spec="sf:4:on:p3x")                                # any arm of arms.json on any shape it supports
from kda_b200 import arms
kda_b200.make_call(..., spec=arms.with_levers("route:x5rnq1_w3", ra=True))  # an arm with named levers switched (levers.json)

# B sequences packed along T: cu_seqlens = the B lengths (or a tensor of the B + 1 offsets); initial_state [B, H, 128, 128] or None
o, final_state = kda_b200.kda_prefill(q, k, v, g, beta, A_log, dt_bias, initial_state, cu_seqlens=[4096, 2048, 1024, 512, 512])
o, final_state = kda_b200.kda_prefill(q, k, v, g, beta, A_log, dt_bias, None, cu_seqlens=lens, h0=False)   # no initial state
```

Routing, when `spec=` is not given (three routers: the **old table** `routes_old.json`, the **table** `routes.json`, the **batch
router** `batch.py`):
- a row of the old table `routes_old.json`: the 45 measured rows of part 2 (B > 1 batches with h0 random / zero / mixed / absent, H 4–96; B = 1 at
  H 48–96 or with h0 absent);
- else, if any sequence length is not a multiple of 64: `k8bet` (H divisible by 8; nothing of ours runs such calls at H 1–4). The other
  arms of ours need whole 64-token chunks; k8bet is the arm measured on the unaligned rows (8 × 1000). Shapes outside the
  precompiled tables compile on first use;
- else B = 1: the table, the (H, T) cells of `routes.json`;
- else B > 1: the batch router `batch.route(lens, H, h0)`. `tests/test_batch.py` checks it decision by decision against the old router.

For other shapes pass `spec=`.

## Environment

- B200 (sm_100a). The raw-CUDA back ends also ship sm_120a cubins, so dry runs work on an RTX 5090.
- Python 3.11 and torch 2.9.1+cu128.
- Pinned packages:
  - flashinfer-python 0.7.2.post1
  - nvidia-cutlass-dsl 4.8.1 (cu13 libs)
  - apache-tvm-ffi 0.1.15.post1
- `jit.cache_install` refuses a precompiled cache built with other versions.

The first compile of a kernel takes minutes. Precompile on any GPU node with a spoofed B200 and install the tarball on the box:

```bash
CUTE_DSL_ARCH=sm_100a python tools/precompile.py /tmp/stage kda_b200_cache.tgz      # any CUDA GPU
python bench/run.py --cache kda_b200_cache.tgz --out run.jsonl                       # on the B200: time + FP64 precision per cell
```

## Folders

| folder | role | files |
|---|---|---|
| `kda_b200/` | the package: the public API, the six call paths ("worlds"), the arm / route / lever tables | `api.py` (`kda_prefill`, `make_call`); `route.py` (route: one persistent launch through `flashinfer.recurrent_kda` with the forward module swapped; pad: H padded to a multiple of 8); `cp.py` (CP: N pieces of one sequence, `fwd_cp` + back end); `ph.py` (PH: pieces as heads for H ≤ 4); `cph.py` (CP-H v1: HF layout + tensor-core compose / correct; cph0 = CP-H v0: the folded layout of 2N − 1 head blocks + compose + folded correction); `corr.py` (the r5a / cp2 back ends via ctypes); `arms.py` + `arms.json` (every routed arm and every ablation-ladder arm: world, full knob dict, hybrid settings; `with_levers`); `levers.json` (the named levers of the ablation ladders as knob-bit / field edits); `routes.json` ((H, T) → arm, with the scoreboard ratio); `routes_old.json` ((lens, H, h0) → arm, part 2); `batch.py` (the batch router for B > 1); `jit.py` (CuTe-DSL build hook run / precompile / check, B200 spoof, precompiled-cache pack / install); `_drv.py` (CUDA driver, arch, cubin dir) |
| `kda_b200/persistent/` | the persistent kernel generator: every routed arm (part 1 and part 2) runs on it | `gen/` (`kernel.tmpl` + `prep_copy.tmpl` + `emit.py`: kernel.py is generated from them); `kernel.py` (CuTe DSL kernel; the knob bits are documented where they are read); `forward.py` (host side: knobs, plans, hybrid servers / record ring, `fwd` / `fwd_cp`; its header lists which change added which knob bit); `hyplan.py`, `hyplan32.py`, `s4plan.py` (schedule planners) |
| `kda_b200/persistent_cph/` | **the old generator line, frozen** (never routed, loaded lazily): the CP-H worlds (P41_), the `<key>@cph` comparison aliases and the CP-H steps of the ablation ladders (see below) | `forward.py`, `kernel.py` (not generated), planners |
| `kda_b200/csrc/` | raw-CUDA kernels of the CP / PH / CP-H paths | `r5a_corr.cu` (N-piece compose + correct, fused2 / fused3), `cp2_corr.cu` (N = 2 correction), `ph_prep.cu` / `ph_prep_u.cu` (PH input gather, equal / unequal pieces), `cp_kernels2.cu` + `cp21_new.cu` (CP-H compose / correct); `cp_kernels38.cu` (`cp_kernels2.cu` + `cp_correct3f`, the folded correction of CP-H v0) |
| `kda_b200/cubin/` | prebuilt cubins of `csrc/` for sm_100a (B200) and sm_120a (RTX 5090 dry runs) | 16 `.cubin`; `tools/build_cubins.py --check` rebuilds them to identical SASS (the two ablation-only `cp38_*` were built with CUDA 12.8: set `CP_NVCC_12_8` to reproduce them to the same SASS; CUDA 13 differs only in integer / control instructions) |
| `bench/` | the B200 scoreboard runner, the ablation ladders and their inputs | `run.py` (time with a CUDA graph, FP64 precision, output digest; `prec_match` vs the reference); `ablation.py` (the ablation ladders: every step timed in the same rotated rounds, FP64 precision vs k8, SM clock, Δ prev / Δ base / × SOTA table); `ladders.json` (the rows and their steps, each step's levers); `ablation_reference.json` (the old measured numbers of every step, with their source rounds); `inputs.py` (seeded inputs); `data/kimi48_gate_L5_L17.npz` (Kimi-Linear-48B layer-5 gate parameters); `reference_prec.json` (FP64 o_max / s_max of each routed cell); `sota_run.py` (the SOTA side: times, precision, same-box ratio); `sota_reference.json` (every SOTA arm's scoreboard time per cell); `scoreboard_old.json` (part 2 of RESULTS.md) |
| `tests/` | FP64 reference and the $0 regression checks (no B200 needed) | `reference.py` (exact FP64 KDA, precision metric); `launchlog.py` (logs every fwd call, CuTe kernel call and driver launch); `launches.py` (runs the package in dry mode on the cells of a reference log); `compare.py` (`launches`: the same launch sequence; `cubins`: byte-identical CuTe cubins); `ref/` (reference launch logs for the five cell groups, cubin sha256 per kernel, router decisions); `test_batch.py` (the B > 1 router vs its reference decisions); `test_levers.py` (every single-lever ladder step rebuilt with `with_levers` equals its arm) |
| `tools/` | build, profiling and rental helpers | `ktrace.py` / `trace_parse.py` (in-kernel trace twins → chain-leg tables), `ncu.py` / `ncu_parse.py` (one profiled call per arm → metric table); `precompile.py` (compile every routed CuTe kernel, or with `--cells=abl` every ladder arm, on any GPU with a spoofed B200, pack a cache tarball); `build_cubins.py` (rebuild `kda_b200/cubin` from `csrc`); `elfx.py` (extract cubins from a compiled object); `remote_b200.sh` (the end-to-end run on a rented B200); `result_tables.py` (writes RESULTS.md); `rent/` (rental queue for Verda / vast B200 boxes with your own credentials and config; see `tools/rent/README.md`) |
| `models/` | $0 cost models of the kernel (no GPU; numbers measured on B200 are constants with their source round) | `ceiling.py` (offloading-aware ceiling table: chain / ring / server-supply floors per level and shape); `prep_structure.py` (prep record cost: issue / smem ledger, k-curve, structural options) + `mva.py` (exact MVA of the closed server network); `h16_price.py` (CP H16 pricing on the refit model; `data/` holds the fitted parameters and bootstrap sets); `server_supply/srvsim.py` (dataflow model of server supply on the kernel's own plan code) + `fit*.py` / `sens*.py` (its calibrations). Outputs go to `models/out/`. |
| `sota/` | the SOTA kernels of the scoreboard, called through FlashInfer on the same inputs and state contract | `__init__.py` (arms `frost`, `frost_k32`, `cake_cp`, `cake_cp_k32`, `smallbh_fp32`, `tirx`, `inst`, `auto`; `candidates(T, H)` = the per-cell comparison set); `install_tirx.sh` (adds apache-tvm + tirx-kernels and a prebuilt sm_100a JIT cache); `vendor/` (the tirx-kernels wheel and cache, see its README) |
| `licenses/` | upstream licenses | FlashInfer (Apache-2.0), kda-for-kda (MIT), tirx-kernels (Apache-2.0 AND BSD-3-Clause AND MIT, with NOTICE) |
| `RESULTS.md` | every shape's result and every SOTA arm's time (generated by `tools/result_tables.py`) | part 1: B = 1, H ≤ 32 (current arms); part 2: H 48–96, B > 1, h0 variants (old arms) |
| `NOTES.md` | what was measured, what is closed, what is open | ceiling table, closed levers with numbers, open candidates, measurement rules |
| `profiles/` | profiling summaries behind NOTES.md (chain-leg traces, ablation ladder, ncu per stage, prep census and op prices) and how to re-measure | text and CSV only; no raw `.ncu-rep` |

## The old CP-H generator (`persistent_cph`): frozen

`persistent_cph` is an older version of the generator, from before the RA / lz / server-ring changes in `persistent`, plus the CP-H
layout knob word P41_ (CPMAP-SF / CPMAP-HF, O16, DEDUP = bit 3: the CP-H worlds' load-balancing levers). Since 12-06 it is **frozen and
never routed**:
- No routed cell, router return or default path uses it (`tests/test_router_arms.py` section 3). The two H4 cells it used to win
  (2K / 4K) run PH + the cpx correction on `persistent` (0.971 / 0.937 x the CP-H route on the same B200 box, bitwise, FP64 identical);
  routes.json keeps the old arm as `spec_cph`.
- It is loaded lazily: only a cph / cph0 world arm or a `<key>@cph` alias imports it (`jit.generator`; `tests/test_no_cph_import.py`).
  The `<key>@cph` aliases keep the old entries of the 35 arms that moved to `persistent` (same cubins: `tests/xmod.py`), for comparison.
- It stays because P41_ exists only here (every load-balancing lever stays a switchable knob). Retiring it to `old/` waits for a P41_
  port into `persistent` (U2b-A). No new levers go here.

## Knobs: trying another design point

An arm is a world plus a knob dict. To try a new point, copy an entry in `arms.json`, edit `knobs`, and call
`make_call(..., spec=<new key>)`. The knob words p2…p43 are the kernel's compile-time constants P2_…P43_. Their bits are documented
where they are read in `persistent/kernel.py` and `persistent/forward.py`; the header of `forward.py` says which change added which
bit. Examples of knobs:

| knob | effect |
|---|---|
| P40_ bit 31 | RAH: the RA chain step |
| P42_ bit 73 | CPD: dedup |
| P42_ bit 75 | CPN: N pieces |
| P42_ bit 77 | PHU: unequal PH pieces |
| P43_ | PH pieces per head |

An unknown knob value compiles a new kernel. The default for every knob is off.

## Ablation ladders and levers

`bench/ladders.json` holds eight ladders: the seven rows of the old ablation ladder (1x8192 at H 32 / 16 / 8 / 96, 1x32768 at
H 8 / 4 / 96), each extended to today's routed arm, plus the chain-legs ladder at 1x8192:32 on the current generator. A step names its
arm, the levers it changes against the previous step (or `vs`), and whether that is exactly one lever. Steps that change several levers
at once are marked as jumps and their levers are listed (for example the move from the CP-H arms on `persistent_cph` to today's sf / ph
arms on `persistent`).

| row | baseline → routed | steps | single-lever |
|---|---|---:|---:|
| 1x8192:32 | `s5m_w3` → `SRQH_lzf5dx_rahWTME_x5rnq1_w4` | 11 | 8 of 10 |
| 1x8192:16 | `stk` → `cp:cp2SJ_…_w4` (CP N 2) | 12 | 8 of 11 |
| 1x8192:8 | `stk` → `sf:4:onF:p3x` (via CP-H v0, v1a, v1anf, v1d) | 13 | 9 of 12 |
| 1x8192:96 | `s5m_w2` → `x2mq1_w2` | 7 | 5 of 6 |
| 1x32768:8 | `stk` → `sf:4:on:base` | 8 | 5 of 7 |
| 1x32768:4 | `pad:x4mq1_w2` → `ph:6u:1:4:1:il` | 6 | 1 of 5 |
| 1x32768:96 | `stk` → `x2mq1_w2` | 7 | 5 of 6 |
| 1x8192:32 chain legs | `s5m_w3` → `lzf5dx_rahWTME_x5rnq1_w4` | 6 | 1 of 5 |

`kda_b200/levers.json` names the levers as edits of an arm:

| lever | edit |
|---|---|
| `f` | hybrid fraction r / 5 (p31 = 1 \| (2^r − 1) << 2, p32 = 15; r 0 = fused) |
| `k5g`, `sa_bf`, `dk_c2a1`, `waits`, `gpf` | the chain-tuning steps stock → k5g → k5g_sb → k6 → k8 (p2 / p3, p21, p21 + p23, p25 bits) |
| `mr`, `ws1` | merged record fence (p33 bit 1), warm start J0 = 1 (p37 bits 0–1) |
| `ra` | RA: the servers make u and w (p40 bits 11 + 31 on `persistent`, 11 + 12 on `persistent_cph`) |
| `wtm_e`, `lz`, `srqh` | start-up stagger + early VFULL wait with ramp 3 (p37), the lz frame (p42 bits 27, 28, 39, 42), the server register / unroll set (p42 bits 57, 59, 60) |
| `slots` | W, record ring slots |
| `dedup` | one record feeds a piece's main and transfer chains (CP-H: p41 bit 3 on `persistent_cph`; CP: p42 bit 73) |
| `cf`, `frame_off`, `fstep`, `N` | fields of the CP-H / sf / PH worlds: fused compose, lz frame off on the pieces, TF32 compose, pieces |
| `cp`, `cph`, `pad`, `ph` | world changes (not levers of one arm: the ladder step names the arm of that world) |

`arms.with_levers(spec, **{lever: value})` returns a new arm dict (arms.json is not touched; the hybrid workspace key gets the lever
suffix) that `make_call(..., spec=...)` runs. xb (p33 bit 0, the record split a hybrid needs without C2 + A1) follows `f` and
`dk_c2a1`. `tests/test_levers.py` rebuilds every single-lever step from its previous step and checks it equals the step's arm.

On the B200:

```bash
python bench/ablation.py --cache kda_b200_cache.tgz,kda_b200_abl_cache.tgz --out abl.jsonl          # all rows
python bench/ablation.py --rows 1x8192:8 --cache ...                                                   # one row
python bench/ablation.py --sota-only --sota-arm tirx --out sota_abl.jsonl                               # tirx rows: in the TIRx env
python bench/ablation.py --sota-only --k32 --rows 1x32768:8,1x32768:4 --out sota_k32.jsonl             # the *_k32 SOTA rows
python bench/ablation.py --cache ... --sota sota_abl.jsonl sota_k32.jsonl --out abl.jsonl              # x SOTA from those files
```

`tools/remote_b200.sh` runs the ladders as phase L when `ABL=1` (default off; `ABL_ROWS=` limits the rows), with
`stage/kda_b200_abl_cache.tgz` installed next to the shipped cache.

Per row, the denominator (k8; on H4 the padded `x4mq1_w2`), every step and ctrl (a second instance of the baseline arm) are built in
ladder order on the same seeded inputs and captured as CUDA graphs. In round i of 15 the arm order is rotated by i, and each arm runs
20 back-to-back replays between two events; the time is the per-call median over rounds, the SM clock the median NVML reading after each
block. The table gives µs, the old µs from `bench/ablation_reference.json`, Δ prev, Δ base, × SOTA, O med / O max / S med / S max
divided by the denominator's (FP64 reference), and GHz. The frost / cake / inst SOTA arms run in the same rounds; tirx and the *_k32
arms come from `--sota` files. The old numbers mix rounds on the extension steps; each one names its source round.

## Profiling

**In-kernel trace** (`tools/ktrace.py`). Builds an arm's measurement twin (the same knobs plus the trace bits), runs it next to the
untraced arm, checks the two bitwise, and turns the clock64 stamps into a chain-leg table (one step: snapshot, -> MMA1-U, MMA1-U,
U2->R, -> MMA4a, MMA4a, wait; classes cuda / tc / issue / wait) and a per-CTA start / exit table. Cycles become ns with the
same launch's in-kernel clock.
```
python tools/ktrace.py --ladder "1x8192:32 chain legs" --cache stage/kda_b200_cache.tgz --time --prec --out-dir tr/
python tools/ktrace.py --arms route:x5mn_w3,route:lzf5dx_rahWTME_x5rnq1_w4+lz=0 --shape 1x8192:32 --out-dir tr/
python tools/ktrace.py --parse "tr/*.npz"                          # tables again from the npz, no GPU
```
- Twin families: RA hybrids on `persistent` get the per-chunk chain stamps + per-CTA start / exit log (+ ring log up to 64 chains);
  every other arm gets the trace build. RA hybrids on `persistent_cph` cannot be traced (use `route:rah_x5rnq1_w3@persistent`).
- The kernel decides what composes: `CUTE_DSL_ARCH=sm_100a python tools/ktrace.py --precompile stage/tr --all` compiles every twin on
  any GPU and packs `kda_b200_trace_cache.tgz`. 49 of 61 arms build at their table shape; the H96 8K hybrids (and three others) exceed
  the trace buffer there: pass a shorter `--shape`. Legs come from the first 16K tokens (RA hybrids) / 12K tokens (others) of each chain.
- Outputs: `chain_legs.csv` / `.md` (columns of `profiles/chain_legs_tr1.csv`), `legs_<arm>.csv`, `ctas_<arm>.csv`, `<arm>.npz`, `trace.jsonl`.
- Trust a trace only if `twin bitwise` is True.

**ncu** (`tools/ncu.py`). Each arm is built and warmed outside the profiled window; one call per arm is profiled inside an NVTX
range, so rows are assigned to arms by range.
```
python tools/ncu.py --arms route:x5mn_w3,route:x5rnq1_w3 --shape 1x8192:32 --out-dir nc/ --base route:x5mn_w3 profile
python tools/ncu.py parse nc/ncu.raw.csv --log nc/ncu.log --base route:x5mn_w3      # no GPU
python tools/ncu.py --arms route:x5mn_w3,route:x5rnq1_w3 --map map.json count       # kernels per call, no ncu
```
- Clock and cache control are off (the defaults lock the base clock and flush L2). Needs a box that exposes the counters.
- Table: main kernel µs, call µs, SM GHz, TC busy (chain SM / GPU), warp instructions, max-SMSP issue, smem bank conflicts and
  wavefronts per request, stalls, L2 hit; deltas vs the base arm.
- On a rented B200: `TRACE=1` / `NCU=1` in `tools/remote_b200.sh` (`TRACE_ARMS` / `NCU_ARMS`, default the chain-legs ladder).
- Neither tool has run on a B200 yet: the parsers are checked against the tr1 / abln raw outputs, the run paths only in 5090 dry mode.

## Checks

**Free, on an RTX 5090 node.** Dry mode spoofs a B200: the CuTe kernels become no-ops, and the raw-CUDA back ends really run.

```bash
export CUTE_DSL_ARCH=sm_100a
for g in sf ph cph old abl; do                          # sf = route + cp + sf cells (19), ph (18), cph (2), old = part 2 rows (45), abl = ladder cells (78)
  python tests/launches.py tests/ref/launches_$g.json.gz /tmp/l_$g.json
  python tests/compare.py launches tests/ref/launches_$g.json.gz /tmp/l_$g.json
done
python tools/precompile.py /tmp/stage /tmp/kda_b200_cache.tgz && python tests/compare.py cubins /tmp/kda_b200_cache.tgz
python tests/compare.py cubins /tmp/kda_b200_cache.tgz tests/ref/cubins_old.json
python tools/precompile.py /tmp/stage_abl /tmp/kda_b200_abl_cache.tgz --cells=abl     # every ladder arm, its own tarball
python tests/compare.py cubins /tmp/kda_b200_abl_cache.tgz tests/ref/cubins_abl.json
python bench/ablation.py --dry --rounds 2 --reps 2                                      # the ablation flow (numbers meaningless)
python tests/test_levers.py                             # single-lever ladder steps == their arms (no GPU)
python tests/test_profiling.py                          # trace / ncu parsers vs the tr1 / abln raw outputs (no GPU)
python tools/build_cubins.py --check                    # same SASS; the 2 cp38 cubins: same SASS only with CP_NVCC_12_8=<CUDA 12.8 nvcc>,
                                                        # else 'integer/control-only SASS difference' (same MMA / memory / conversion counts)
python tests/test_batch.py                              # the B > 1 router, decision by decision (no GPU)
python tests/test_router_arms.py                        # every routed name is an arms.json key; none on persistent_cph (no GPU)
python tests/test_u4_template.py                        # persistent/kernel.py == gen/emit.py output (no GPU)
python tests/test_portability.py                        # the Contributing rules' cheap checks (no GPU, < 1 s)
python tests/test_no_cph_import.py                      # the default paths never import persistent_cph (routed / plugin parts: CUDA)
CUTE_DSL_ARCH=sm_100a python tests/unaligned.py       # lengths not a multiple of 64 -> k8bet, built + launched at H 8-96 (dry mode)
```

- `launches` compares, per cell and per call:
  - every fwd / fwd_cp call: knobs, hybrid settings, argument shapes / strides / dtypes / integer contents;
  - every CuTe kernel call;
  - every driver launch: kernel, grid, block, shared memory.
- `cubins` compares the embedded sm_100a cubin of every routed kernel with `tests/ref/cubins.json`.
- A change that should not alter behaviour must pass all three. A deliberate change regenerates the references.

**On a B200.** Run `bench/run.py`, or `tools/remote_b200.sh` on a rented box.
- SOTA side, last run (12-02): 39/39 cells timed; 36 match routes.json sota_us within 0.973–1.028 (median 1.002).
  - The exception is the three CAKE CP cells (H1 64K, H2 64K, H1 128K). There CAKE built from source on the box was 7–11 % faster than the
    scoreboard's prebuilt CAKE modules, so their same-box ratio is 0.51 / 0.70 / 0.66 instead of 0.48 / 0.64 / 0.59.
  - Same-box ratios on every other cell are within ±0.04 of routes.json.
- SOTA side: `bench/sota_run.py` times each cell's best SOTA (or `--arms all`), `--k32` the raised-fan-out arms; `--ratio run.jsonl sota.jsonl ...` prints the same-box ratio table. `remote_b200.sh` runs both (TIRx installed from `sota/vendor`).
- Every cell gets a time, FP64 precision, and `prec_match`: o_max / s_max equal `bench/reference_prec.json` to 1e-9.
- Last run (12-02):
  - 39/39 prec_match, 0 compile misses;
  - output digests stable over 300 graph replays;
  - time 0.98–1.05 of `routes.json` (ratio × SOTA µs), median 1.00.

## Contributing: the portability rules

One generator, one knob bit per lever, knob off = identical SASS. These rules come from merging two generator lines into one
(ksc/plan/unify/UNIFY_PLAN.md, U0-U5); `tests/test_portability.py` checks the cheap parts.

**One generator.** `kda_b200/persistent` is the only place for new levers. `persistent/kernel.py` is generated: edit
`persistent/gen/kernel.tmpl` (the kernel outside the prep loop) or `persistent/gen/prep_copy.tmpl` (ONE body of the prep loop, emitted
three times: SRG 0, SRG 1 server CTA, SRG 1 chain CTA), then `python kda_b200/persistent/gen/emit.py`. Per-copy differences are `#@if
<param>` blocks on the emit parameters (`gen/emit.py` COPIES), never a hand edit of one copy. `python kda_b200/persistent/gen/emit.py
--where <kernel.py line>` maps a kernel.py line back to its template line. `tests/test_u4_template.py` fails if kernel.py is not the
emitted text. `persistent_cph` is frozen (section above); a copy of prep code anywhere else under `kda_b200/` fails
`tests/test_portability.py`.

**A lever is one knob bit.** Reserve it first: append a line to `ksc/plan/KNOB_RESERVATIONS.md` (shared plan dir) under
`flock ksc/plan/.knob.lock -c '...'`, never rewriting another session's line. Decode it once in the template (`P<n>_` word, with an
`assert` on the legal mask), host side in `persistent/forward.py` (the KNOBS word; its header lists which change added which bit).
Default off. Edit shared template sites (a helper in kernel.tmpl, one site in prep_copy.tmpl), not each copy.

**Knob off => SASS identical for every routed arm.** Before committing a template / forward.py change, on an RTX 5090 with a spoofed
B200 (`CUTE_DSL_ARCH=sm_100a`; compile only, no B200):
- build the base and the new tree: `tools/precompile.py <stage> <out.tgz> --cells=all` (routes + routes_old), `--cells=abl`
  (bench/ladders.json), `--cells=abl --ladders=bench/lk8.json` / `bench/axes.json`, and `e2e/gdn_precompile.py <stage> <out.tgz>
  --backends ours,ours:sg,ours:sgs,ours:ko,ours:koL`;
- compare kernel by kernel: embedded sm_100a cubins byte-identical (sha256) and normalised SASS identical, same build lines (the gate
  compare scripts live in the shared results dir: results/u4/gates/gate_cmp.py, results/int/tools/gate_cmp_int.py);
  `tests/compare.py cubins <all.tgz>` against `tests/ref/cubins.json` (and `_old` / `_abl`); `tools/sass_gate.py` for per-kernel SASS,
  spills and lever pairs;
- launch logs: `tests/launches.py` + `tests/compare.py launches` for the five groups (Checks above);
- `tests/xmod.py build / cmp / pp`: the `@cph` aliases vs their `persistent` arms (cubins, launch logs) and the DSL preprocess time.
A deliberate change regenerates the references in its own commit, naming the cells.

**Every lever ships** a host / planner test (`tests/test_<lever>.py` or a section of an existing one), an arms.json entry, a levers.json
entry (bits per generator, or a value / field lever) and a ladder or bench row step that toggles it, so `bench/ablation.py` can switch
it; `tests/test_levers.py` rebuilds every single-lever ladder step, `tests/test_portability.py` checks that every lever names real knob
words and is toggled by some row.

**CuTe-DSL hygiene.** No new names bound inside `cutlass.const_expr` branches of the hot loops (reuse names: the preprocessor otherwise
blows up to tens of GB and minutes); long boolean asserts as `assert all((...))`; check the DSL preprocess time before a full compile:
`python tests/xmod.py pp 6.0` (about 3-5 s today, budget 6 s).

**Routing changes** live in `kda_b200/batch.py` / `routes.json` / `routes_old.json` / `arms.json`, in their own small commits that cite
the evidence (results/<round>/). A default goes on only where a B200 box measured it; scope it with an explicit switch (e.g.
`batch.PKH_RA_H = (8, 16, 24)` with env `KDA_PKH_RA_H` / `KDA_PKH_RA`), and keep the reference checks of older routers running with the
switch off (`KDA_PKH=0`, `KDA_PKH_RA=0`): `tests/test_batch.py`, `tests/test_pkh_router.py`, `tests/test_router_arms.py`.

**Cache keys.** `jit.source_shas` and the JIT key files are each generator's `forward.py` + `kernel.py`: editing either invalidates every
precompiled box tarball (`jit.cache_install` refuses it: "sources differ") and every compiled kernel. Batch such edits; host files
(`cph.py`, `corr.py`, `ph*.py`, `route.py`, `cp.py`, `api.py`, `arms.json`, ...) are not cache keys.

**Box rules.** Before any rental: the box script's dry rehearsal on the 5090 with the exact cache (`*_MODE=dry` / `DRY=1`: 0 compile
misses, no hang), the bundle check (results/pkh4/gates/bundle_check.py style: every bundle path exists, the cache's manifest sources equal
the bundled tree's), a written PREREG with predictions and a cost cap (one box < $1 unless the user says otherwise).

## Licenses

The persistent kernel is adapted from the KDA team's kda-for-kda release (MIT, `licenses/LICENSE.kda-for-kda.txt`), as shipped
in FlashInfer 0.7.2.post1 (Apache-2.0, `licenses/LICENSE`).

`sota/vendor/` redistributes the tirx-kernels wheel unmodified (`licenses/LICENSE.tirx-kernels.txt`, `licenses/NOTICE.tirx-kernels.txt`;
the third-party license texts it bundles are inside the wheel). The other SOTA kernels are not copied: they are called from the
pinned FlashInfer and cuDNN frontend packages.
