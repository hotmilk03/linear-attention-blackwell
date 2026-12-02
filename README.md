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
| `kda_b200/` | the package: the public API, the four call paths ("worlds"), the arm / route tables | `api.py` (`kda_prefill`, `make_call`); `route.py` (one persistent launch through `flashinfer.recurrent_kda` with the forward module swapped); `cp.py` (CP: N pieces of one sequence, `fwd_cp` + back end); `ph.py` (PH: pieces as heads for H ≤ 4); `cph.py` (CP-H: HF layout + tensor-core compose / correct); `corr.py` (the r5a / cp2 back ends via ctypes); `arms.py` + `arms.json` (every routed arm: world, full knob dict, hybrid settings); `routes.json` ((H, T) → arm, with the scoreboard ratio); `routes_old.json` ((lens, H, h0) → arm, part 2); `batch.py` (the batch router for B > 1); `jit.py` (CuTe-DSL build hook run / precompile / check, B200 spoof, precompiled-cache pack / install); `_drv.py` (CUDA driver, arch, cubin dir) |
| `kda_b200/persistent/` | the persistent kernel generator, used by every part-1 arm except the two CP-H cells, and by the part-2 RA arms | `kernel.py` (CuTe DSL kernel; the knob bits are documented where they are read); `forward.py` (host side: knobs, plans, hybrid servers / record ring, `fwd` / `fwd_cp`; its header lists which change added which knob bit); `hyplan.py`, `hyplan32.py`, `s4plan.py` (schedule planners) |
| `kda_b200/persistent_cph/` | **the old generator line**: the CP-H arms and the part-2 k8-family arms (see below) | same files as `persistent/` |
| `kda_b200/csrc/` | raw-CUDA kernels of the CP / PH / CP-H paths | `r5a_corr.cu` (N-piece compose + correct, fused2 / fused3), `cp2_corr.cu` (N = 2 correction), `ph_prep.cu` / `ph_prep_u.cu` (PH input gather, equal / unequal pieces), `cp_kernels2.cu` + `cp21_new.cu` (CP-H compose / correct) |
| `kda_b200/cubin/` | prebuilt cubins of `csrc/` for sm_100a (B200) and sm_120a (RTX 5090 dry runs) | 14 `.cubin`; `tools/build_cubins.py --check` rebuilds them to identical SASS |
| `bench/` | the B200 scoreboard runner and its inputs | `run.py` (time with a CUDA graph, FP64 precision, output digest; `prec_match` vs the reference); `inputs.py` (seeded inputs); `data/kimi48_gate_L5_L17.npz` (Kimi-Linear-48B layer-5 gate parameters); `reference_prec.json` (FP64 o_max / s_max of each routed cell); `sota_run.py` (the SOTA side: times, precision, same-box ratio); `sota_reference.json` (every SOTA arm's scoreboard time per cell); `scoreboard_old.json` (part 2 of RESULTS.md) |
| `tests/` | FP64 reference and the $0 regression checks (no B200 needed) | `reference.py` (exact FP64 KDA, precision metric); `launchlog.py` (logs every fwd call, CuTe kernel call and driver launch); `launches.py` (runs the package in dry mode on the cells of a reference log); `compare.py` (`launches`: the same launch sequence; `cubins`: byte-identical CuTe cubins); `ref/` (reference launch logs for the four cell groups, cubin sha256 per kernel, router decisions); `test_batch.py` (the B > 1 router vs its reference decisions) |
| `tools/` | build and rental helpers | `precompile.py` (compile every routed CuTe kernel on any GPU with a spoofed B200, pack a cache tarball); `build_cubins.py` (rebuild `kda_b200/cubin` from `csrc`); `elfx.py` (extract cubins from a compiled object); `remote_b200.sh` (the end-to-end run on a rented B200); `result_tables.py` (writes RESULTS.md); `rent/` (rental queue for Verda / vast B200 boxes with your own credentials and config; see `tools/rent/README.md`) |
| `models/` | $0 cost models of the kernel (no GPU; numbers measured on B200 are constants with their source round) | `ceiling.py` (offloading-aware ceiling table: chain / ring / server-supply floors per level and shape); `prep_structure.py` (prep record cost: issue / smem ledger, k-curve, structural options) + `mva.py` (exact MVA of the closed server network); `h16_price.py` (CP H16 pricing on the refit model; `data/` holds the fitted parameters and bootstrap sets); `server_supply/srvsim.py` (dataflow model of server supply on the kernel's own plan code) + `fit*.py` / `sens*.py` (its calibrations). Outputs go to `models/out/`. |
| `sota/` | the SOTA kernels of the scoreboard, called through FlashInfer on the same inputs and state contract | `__init__.py` (arms `frost`, `frost_k32`, `cake_cp`, `cake_cp_k32`, `smallbh_fp32`, `tirx`, `inst`, `auto`; `candidates(T, H)` = the per-cell comparison set); `install_tirx.sh` (adds apache-tvm + tirx-kernels and a prebuilt sm_100a JIT cache); `vendor/` (the tirx-kernels wheel and cache, see its README) |
| `licenses/` | upstream licenses | FlashInfer (Apache-2.0), kda-for-kda (MIT), tirx-kernels (Apache-2.0 AND BSD-3-Clause AND MIT, with NOTICE) |
| `RESULTS.md` | every shape's result and every SOTA arm's time (generated by `tools/result_tables.py`) | part 1: B = 1, H ≤ 32 (current arms); part 2: H 48–96, B > 1, h0 variants (old arms) |
| `NOTES.md` | what was measured, what is closed, what is open | ceiling table, closed levers with numbers, open candidates, measurement rules |
| `profiles/` | profiling summaries behind NOTES.md (chain-leg traces, ablation ladder, ncu per stage, prep census and op prices) and how to re-measure | text and CSV only; no raw `.ncu-rep` |

## The old CP-H generator (`persistent_cph`)

`persistent_cph` is an older version of the generator, from before the RA / lz / server-ring changes in `persistent`, plus the CP-H
layout knob P41_. Its routed arms run the k8 chain step. At P41_ = 0 it is also the generator of the part-2 rows' k8-family arms
(k8, k8bet, k8dhs and the WS hybrids `x?…q1_w?`, `x4m_w?`: `"module": "persistent_cph"` in `arms.json`); the part-2 RA arms
(`rahWTME_*`) run on `persistent`. Its CP-H arm is faster on two part-1 cells:

| cell | CP-H (`persistent_cph`) | best arm on `persistent` (ph) | gain |
|---|---|---|---|
| H4, T 2048 | 41.1 µs | 43.2 µs | −4.9 % |
| H4, T 4096 | 51.4 µs | 53.4 µs | −3.8 % |

The numbers come from the scoreboard, measured on the same box. Everywhere else, including H4 ≥ 8K and H1 / H2 at 2K–4K, the ph / cp / route
arms on `persistent` are the routed ones. Porting P41_ (the CP-H layout) onto `persistent` would retire this directory.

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

## Checks

**Free, on an RTX 5090 node.** Dry mode spoofs a B200: the CuTe kernels become no-ops, and the raw-CUDA back ends really run.

```bash
export CUTE_DSL_ARCH=sm_100a
for g in sf ph cph old; do                              # sf = route + cp + sf cells (19), ph (18), cph (2), old = part 2 rows (45)
  python tests/launches.py tests/ref/launches_$g.json.gz /tmp/l_$g.json
  python tests/compare.py launches tests/ref/launches_$g.json.gz /tmp/l_$g.json
done
python tools/precompile.py /tmp/stage /tmp/kda_b200_cache.tgz && python tests/compare.py cubins /tmp/kda_b200_cache.tgz
python tests/compare.py cubins /tmp/kda_b200_cache.tgz tests/ref/cubins_old.json
python tools/build_cubins.py --check
python tests/test_batch.py                              # the B > 1 router, decision by decision (no GPU)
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

## Licenses

The persistent kernel is adapted from the KDA team's kda-for-kda release (MIT, `licenses/LICENSE.kda-for-kda.txt`), as shipped
in FlashInfer 0.7.2.post1 (Apache-2.0, `licenses/LICENSE`).

`sota/vendor/` redistributes the tirx-kernels wheel unmodified (`licenses/LICENSE.tirx-kernels.txt`, `licenses/NOTICE.tirx-kernels.txt`;
the third-party license texts it bundles are inside the wheel). The other SOTA kernels are not copied: they are called from the
pinned FlashInfer and cuDNN frontend packages.
