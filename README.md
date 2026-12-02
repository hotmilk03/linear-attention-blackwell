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

### Per shape: speed-up

"ours µs" = ratio × SOTA µs. Speed-up = SOTA time / ours. Over the 39 cells, the speed-up vs the best SOTA is 1.14–2.10×; vs FlashInfer default it is 1.6–7.4×,
and vs inst 1.9–6.9×.
- **Best SOTA:** the fastest of the SOTA arms measured on the same box.
- **FlashInfer default:** `backend="auto"`.
- **inst:** FlashInfer's shipped persistent kernel (`cute-dsl-persistent`).
- `*` marks cells whose ours time is an estimate composed from paired runs.

| H | T | arm (world) | ours µs | best SOTA | SOTA µs | ours / SOTA | speed-up vs best SOTA | vs FlashInfer default | vs inst |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| 32 | 2K | route * | 57.7 | tirx | 77.9 | 0.740 | **1.35×** | 1.78× | 1.88× |
| 32 | 4K | route | 92.1 | tirx | 134.5 | 0.685 | **1.46×** | 1.94× | 2.22× |
| 32 | 8K | route * | 161.2 | tirx | 252.5 | 0.638 | **1.57×** | 2.09× | 2.44× |
| 32 | 16K | route * | 301.5 | tirx | 487.0 | 0.619 | **1.61×** | 2.16× | 2.56× |
| 32 | 32K | route * | 579.9 | tirx | 953.7 | 0.608 | **1.64×** | 2.21× | 2.63× |
| 16 | 2K | route | 53.2 | smallbh_fp32 | 66.1 | 0.804 | **1.24×** | 1.62× | 2.02× |
| 16 | 4K | cp | 80.0 | smallbh_fp32 | 123.1 | 0.650 | **1.54×** | 2.01× | 2.52× |
| 16 | 8K | cp | 123.3 | frost | 192.0 | 0.642 | **1.56×** | 2.41× | 3.18× |
| 16 | 16K | cp | 213.2 | frost | 307.2 | 0.694 | **1.44×** | 2.69× | 3.61× |
| 16 | 32K | cp | 392.0 | frost | 537.1 | 0.730 | **1.37×** | 2.86× | 3.88× |
| 16 | 64K | cp | 739.7 | frost | 998.1 | 0.741 | **1.35×** | 3.01× | 4.09× |
| 16 | 128K | cp | 1443.3 | frost | 1917.7 | 0.753 | **1.33×** | 3.08× | 4.19× |
| 8 | 2K | cp (sf) * | 47.0 | smallbh_fp32 | 59.6 | 0.788 | **1.27×** | 1.71× | 2.27× |
| 8 | 4K | cp (sf) * | 61.5 | frost | 88.2 | 0.697 | **1.44×** | 2.34× | 3.27× |
| 8 | 8K | cp (sf) * | 90.0 | frost | 123.1 | 0.731 | **1.37×** | 3.07× | 4.31× |
| 8 | 16K | cp (sf) | 145.0 | frost | 190.8 | 0.760 | **1.32×** | 3.65× | 5.29× |
| 8 | 32K | cp (sf) | 250.6 | frost_k32 | 311.7 | 0.804 | **1.24×** | 4.15× | 6.07× |
| 8 | 64K | cp (sf) | 462.3 | frost_k32 | 542.9 | 0.852 | **1.17×** | 4.46× | 6.55× |
| 8 | 128K | cp (sf) | 881.6 | frost_k32 | 1004.0 | 0.878 | **1.14×** | 4.65× | 6.85× |
| 4 | 2K | cph | 41.1 | smallbh_fp32 | 57.7 | 0.712 | **1.41×** | 1.90× | – |
| 4 | 4K | cph | 51.4 | frost | 84.4 | 0.609 | **1.64×** | 2.71× | – |
| 4 | 8K | ph | 69.8 | frost_k32 | 112.0 | 0.623 | **1.60×** | 3.73× | – |
| 4 | 16K | ph * | 111.0 | frost_k32 | 146.5 | 0.758 | **1.32×** | 4.60× | – |
| 4 | 32K | ph | 166.7 | frost_k32 | 215.6 | 0.773 | **1.29×** | 5.97× | – |
| 4 | 64K | ph * | 288.6 | frost_k32 | 345.8 | 0.835 | **1.20×** | 6.84× | – |
| 4 | 128K | ph * | 527.5 | frost_k32 | 603.7 | 0.874 | **1.14×** | 7.44× | – |
| 2 | 2K | ph | 44.7 | smallbh_fp32 | 57.5 | 0.777 | **1.29×** | – | – |
| 2 | 4K | ph | 53.6 | frost | 84.1 | 0.637 | **1.57×** | – | – |
| 2 | 8K | ph | 67.8 | frost_k32 | 108.8 | 0.624 | **1.60×** | – | – |
| 2 | 16K | ph | 86.3 | frost_k32 | 139.9 | 0.617 | **1.62×** | – | – |
| 2 | 32K | ph | 129.3 | frost_k32 | 207.0 | 0.625 | **1.60×** | – | – |
| 2 | 64K | ph * | 215.7 | cake_cp | 335.8 | 0.642 | **1.56×** | – | – |
| 1 | 2K | ph | 43.3 | smallbh_fp32 | 57.5 | 0.754 | **1.33×** | – | – |
| 1 | 4K | ph | 53.4 | frost | 84.0 | 0.636 | **1.57×** | – | – |
| 1 | 8K | ph | 65.7 | frost_k32 | 108.7 | 0.605 | **1.65×** | – | – |
| 1 | 16K | ph * | 94.0 | frost_k32 | 139.5 | 0.673 | **1.48×** | – | – |
| 1 | 32K | ph | 102.9 | frost_k32 | 203.0 | 0.507 | **1.97×** | – | – |
| 1 | 64K | ph | 152.8 | cake_cp | 321.5 | 0.475 | **2.10×** | – | – |
| 1 | 128K | ph | 254.6 | cake_cp | 434.2 | 0.586 | **1.71×** | – | – |

### Per shape: every SOTA arm (µs; bold = best)

Every arm of a cell was timed in the same rental, as were ours and the best SOTA. `–` = not timed on that cell.
- **inst and FlashInfer default** are never the best SOTA on these B = 1, H ≤ 32 cells. inst *is* the best SOTA on batches of
  sequences and at H ≥ 64: see `RESULTS_WIDE.md` (H 48–96, B > 1, h0 variants; 11-22 scoreboard, earlier arm generation). On the 19 cells where inst was timed (H a multiple of 8), it is 1.4–6.0×
  slower than the best SOTA. FlashInfer default was timed on 26 cells and is 1.3–6.5× slower.
- **The scoreboard timed inst only for H a multiple of 8,** and FlashInfer default only for H ≥ 4.
- **The best SOTA** is FROST (with or without the raised CP fan-out, k32) on most cells, TIRx at H32, the small-bh kernel with an FP32
  state at 2K–4K, and CAKE CP at H1 / H2 64K–128K.
- **Reproduce** with `python bench/sota_run.py --arms all` on a B200. Times: `bench/sota_reference.json`. Tables: `python tools/result_tables.py`.

| H | T | frost | frost_k32 | cake_cp | cake_cp_k32 | smallbh_fp32 | tirx | inst | auto |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2K | 120.9 | – | – | – | 78.0 | **77.9** | 108.5 | 102.4 |
| 32 | 4K | 188.5 | – | – | – | 139.5 | **134.5** | 204.7 | 178.4 |
| 32 | 8K | 318.2 | – | – | – | 267.1 | **252.5** | 393.7 | 336.3 |
| 32 | 16K | 575.2 | – | – | – | – | **487.0** | 771.4 | 651.5 |
| 32 | 32K | 1092.6 | – | 1429.8 | – | 1041.6 | **953.7** | 1527.0 | 1283.4 |
| 16 | 2K | 98.6 | – | – | – | **66.1** | 73.9 | 107.3 | 86.2 |
| 16 | 4K | 131.3 | – | – | – | **123.1** | – | 201.3 | 160.9 |
| 16 | 8K | **192.0** | – | – | – | 230.7 | – | 392.7 | 297.1 |
| 16 | 16K | **307.2** | – | – | – | – | – | 769.4 | 572.4 |
| 16 | 32K | **537.1** | 537.5 | 730.7 | 1023.8 | – | – | 1522.1 | 1121.4 |
| 16 | 64K | **998.1** | 998.2 | 1365.7 | 1730.2 | – | – | 3029.0 | 2229.2 |
| 16 | 128K | **1917.7** | 1918.7 | 2634.5 | 3144.7 | – | – | 6042.2 | 4439.1 |
| 8 | 2K | 71.9 | 71.9 | 99.5 | 99.6 | **59.6** | 71.5 | 106.6 | 80.3 |
| 8 | 4K | **88.2** | 104.3 | 178.4 | 178.2 | 111.4 | – | 201.0 | 143.6 |
| 8 | 8K | **123.1** | 135.8 | 232.8 | 254.9 | 212.2 | – | 387.9 | 276.7 |
| 8 | 16K | **190.8** | 196.4 | 268.0 | 346.1 | – | – | 767.9 | 529.7 |
| 8 | 32K | 320.9 | **311.7** | 419.2 | 525.1 | – | – | 1521.2 | 1039.5 |
| 8 | 64K | 578.6 | **542.9** | 738.6 | 881.4 | – | – | 3027.2 | 2060.7 |
| 8 | 128K | 1096.4 | **1004.0** | 1376.8 | 1590.4 | – | – | 6042.9 | 4100.2 |
| 4 | 2K | 69.7 | 88.3 | 103.3 | 103.9 | **57.7** | – | – | 78.1 |
| 4 | 4K | **84.4** | 96.3 | 184.6 | 184.9 | 106.8 | – | – | 139.4 |
| 4 | 8K | 116.9 | **112.0** | 224.1 | 145.6 | 203.6 | – | – | 260.3 |
| 4 | 16K | 181.7 | **146.5** | 247.8 | 195.4 | – | – | – | 510.3 |
| 4 | 32K | 316.3 | **215.6** | 286.2 | 285.3 | – | – | – | 995.8 |
| 4 | 64K | 574.7 | **345.8** | 434.7 | 464.2 | – | – | – | 1973.1 |
| 4 | 128K | 1090.6 | **603.7** | 743.8 | 820.0 | – | – | – | 3926.2 |
| 2 | 2K | 69.4 | 85.3 | 104.2 | 103.4 | **57.5** | – | – | – |
| 2 | 4K | **84.1** | 93.1 | 184.3 | 184.0 | 104.6 | – | – | – |
| 2 | 8K | 115.9 | **108.8** | 220.7 | 135.2 | 199.8 | – | – | – |
| 2 | 16K | 178.4 | **139.9** | 237.6 | 178.3 | – | – | – | – |
| 2 | 32K | 305.3 | **207.0** | 272.4 | 272.6 | – | – | – | – |
| 2 | 64K | 574.6 | 342.4 | **335.8** | 442.3 | – | – | – | – |
| 1 | 2K | 67.8 | 84.2 | 102.6 | 102.2 | **57.5** | – | – | – |
| 1 | 4K | **84.0** | 92.3 | 183.1 | 184.1 | 102.8 | – | – | – |
| 1 | 8K | 114.9 | **108.7** | 219.3 | 133.3 | 195.1 | – | – | – |
| 1 | 16K | 177.7 | **139.5** | 232.7 | 174.2 | – | – | – | – |
| 1 | 32K | 302.9 | **203.0** | 260.1 | 261.9 | – | – | – | – |
| 1 | 64K | 561.0 | 330.4 | **321.5** | 431.4 | – | – | – | – |
| 1 | 128K | 1080.7 | 594.2 | **434.2** | 764.2 | – | – | – | – |

Per-cell values are in `kda_b200/routes.json`. Precision: FP64 gate vs the sequential reference kernel k8, O ≤ 1.5×, S ≤ 4×; every
routed arm passes (O worst ≈ 1.03× k8).

## Use

```python
import kda_b200
# q, k, v, g: [1, T, H, 128] bf16; beta: [1, T, H] bf16 logits; A_log: [H] fp32; dt_bias: [H*128] fp32
# initial_state: [1, H, 128, 128] fp32 ('vk' layout) or None
o, final_state = kda_b200.kda_prefill(q, k, v, g, beta, A_log, dt_bias, initial_state)

c = kda_b200.make_call(q, k, v, g, beta, A_log, dt_bias, initial_state)    # owns its buffers; CUDA-graph capturable
c(); c.out, c.st
kda_b200.make_call(..., spec="sf:4:on:p3x")                                # any arm of arms.json on any shape it supports
```

Only (H, T) cells in `routes.json` have a routed arm. For other shapes pass `spec=`.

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
| `kda_b200/` | the package: the public API, the four call paths ("worlds"), the arm / route tables | `api.py` (`kda_prefill`, `make_call`); `route.py` (one persistent launch through `flashinfer.recurrent_kda` with the forward module swapped); `cp.py` (CP: N pieces of one sequence, `fwd_cp` + back end); `ph.py` (PH: pieces as heads for H ≤ 4); `cph.py` (CP-H: HF layout + tensor-core compose / correct); `corr.py` (the r5a / cp2 back ends via ctypes); `arms.py` + `arms.json` (every routed arm: world, full knob dict, hybrid settings); `routes.json` ((H, T) → arm, with the scoreboard ratio); `jit.py` (CuTe-DSL build hook run / precompile / check, B200 spoof, precompiled-cache pack / install); `_drv.py` (CUDA driver, arch, cubin dir) |
| `kda_b200/persistent/` | the persistent kernel generator, used by every arm except the two CP-H cells | `kernel.py` (CuTe DSL kernel; the knob bits are documented where they are read); `forward.py` (host side: knobs, plans, hybrid servers / record ring, `fwd` / `fwd_cp`; its header lists which change added which knob bit); `hyplan.py`, `hyplan32.py`, `s4plan.py` (schedule planners) |
| `kda_b200/persistent_cph/` | **the old generator line**, kept only for the CP-H arm (see below) | same files as `persistent/` |
| `kda_b200/csrc/` | raw-CUDA kernels of the CP / PH / CP-H paths | `r5a_corr.cu` (N-piece compose + correct, fused2 / fused3), `cp2_corr.cu` (N = 2 correction), `ph_prep.cu` / `ph_prep_u.cu` (PH input gather, equal / unequal pieces), `cp_kernels2.cu` + `cp21_new.cu` (CP-H compose / correct) |
| `kda_b200/cubin/` | prebuilt cubins of `csrc/` for sm_100a (B200) and sm_120a (RTX 5090 dry runs) | 14 `.cubin`; `tools/build_cubins.py --check` rebuilds them to identical SASS |
| `bench/` | the B200 scoreboard runner and its inputs | `run.py` (time with a CUDA graph, FP64 precision, output digest; `prec_match` vs the reference); `inputs.py` (seeded inputs); `data/kimi48_gate_L5_L17.npz` (Kimi-Linear-48B layer-5 gate parameters); `reference_prec.json` (FP64 o_max / s_max of each routed cell); `sota_run.py` (the SOTA side: times, precision, same-box ratio); `sota_reference.json` (every SOTA arm's scoreboard time per cell) |
| `tests/` | FP64 reference and the $0 regression checks (no B200 needed) | `reference.py` (exact FP64 KDA, precision metric); `launchlog.py` (logs every fwd call, CuTe kernel call and driver launch); `launches.py` (runs the package in dry mode on the cells of a reference log); `compare.py` (`launches`: the same launch sequence; `cubins`: byte-identical CuTe cubins); `ref/` (reference launch logs for the three cell groups, cubin sha256 per kernel) |
| `tools/` | build and rental helpers | `precompile.py` (compile every routed CuTe kernel on any GPU with a spoofed B200, pack a cache tarball); `build_cubins.py` (rebuild `kda_b200/cubin` from `csrc`); `elfx.py` (extract cubins from a compiled object); `remote_b200.sh` (the end-to-end run on a rented B200); `result_tables.py` (the per-shape tables of this README) |
| `models/` | $0 cost models of the kernel (no GPU; numbers measured on B200 are constants with their source round) | `ceiling.py` (offloading-aware ceiling table: chain / ring / server-supply floors per level and shape); `prep_structure.py` (prep record cost: issue / smem ledger, k-curve, structural options) + `mva.py` (exact MVA of the closed server network); `h16_price.py` (CP H16 pricing on the refit model; `data/` holds the fitted parameters and bootstrap sets); `server_supply/srvsim.py` (dataflow model of server supply on the kernel's own plan code) + `fit*.py` / `sens*.py` (its calibrations). Outputs go to `models/out/`. |
| `sota/` | the SOTA kernels of the scoreboard, called through FlashInfer on the same inputs and state contract | `__init__.py` (arms `frost`, `frost_k32`, `cake_cp`, `cake_cp_k32`, `smallbh_fp32`, `tirx`, `inst`, `auto`; `candidates(T, H)` = the per-cell comparison set); `install_tirx.sh` (adds apache-tvm + tirx-kernels and a prebuilt sm_100a JIT cache); `vendor/` (the tirx-kernels wheel and cache, see its README) |
| `licenses/` | upstream licenses | FlashInfer (Apache-2.0), kda-for-kda (MIT), tirx-kernels (Apache-2.0 AND BSD-3-Clause AND MIT, with NOTICE) |
| `RESULTS_WIDE.md` | the wider-shape scoreboard (H 48–96, B > 1 batches, h0 variants) | measured 11-22 with the earlier arm generation; not reproducible from `arms.json` yet |
| `NOTES.md` | what was measured, what is closed, what is open | ceiling table, closed levers with numbers, open candidates, measurement rules |

## The old CP-H generator (`persistent_cph`)

`persistent_cph` is an older version of the generator, from before the RA / lz / server-ring changes in `persistent`, plus the CP-H
layout knob P41_. Its routed arms run the k8 chain step. It is kept only because its CP-H arm is faster on two cells:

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
for g in sf ph cph; do                                   # sf = route + cp + sf cells (19), ph (18), cph (2)
  python tests/launches.py tests/ref/launches_$g.json.gz /tmp/l_$g.json
  python tests/compare.py launches tests/ref/launches_$g.json.gz /tmp/l_$g.json
done
python tools/precompile.py /tmp/stage /tmp/kda_b200_cache.tgz && python tests/compare.py cubins /tmp/kda_b200_cache.tgz
python tools/build_cubins.py --check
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
