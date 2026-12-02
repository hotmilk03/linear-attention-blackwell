# Wider shapes: H 48–96, batches of sequences, h0 variants (11-22 scoreboard, earlier arm generation)

This table holds the rest of the scoreboard of 11-22 (80 rows):
- H up to 96;
- B > 1 batches: equal lengths or varlen, packed with `cu_seqlens`;
- calls with h0 = 0, with mixed h0, and without h0.

The B = 1, H ≤ 32 rows of that scoreboard are left out: README.md has their 12-02 re-measurement with the current arms.

**Read this before using the numbers**
- **Arm generation.** "ours" here is the routed arm of the 11-22 router: the k8 / k8dhs persistent chain kernels and the hybrid
  x{N}… arms of that time. Those arms are **not in `kda_b200/arms.json`**, and the package API takes one sequence (B = 1).
  Reproducing these rows means porting those arms and the B > 1 route rule onto `persistent/` first; they are not re-measured
  since 11-22.
- **Measurement.** Each row's ours and best SOTA were measured on the same box (b2b graph-timed median). Different rows can come
  from different boxes.
- **Verdict.** ≤ −5 % is a win, ≥ +5 % a loss, otherwise a tie.
- **SOTA only.** H4 batches had no arm of ours, so the router falls back to the best SOTA.
- **SOTA names.**
  - tirx (split) / tirx (fused): the two TIRx variants (B = 1 split, B > 1 fused).
  - inst: FlashInfer's shipped persistent kernel (`cute-dsl-persistent`).

**Summary.**
- 40 wins, 3 ties, 1 loss: 12K+2K+1K+1K at H8 with mixed h0, against FROST.
- 6 SOTA-only rows (H4 batches).
- **inst is the best SOTA on 17 of these rows:** every H ≥ 64 batch, the long-T H96 cell (1×32K), and most B > 1 batches at H8–H32
  with h0 = 0. It is never the best at B = 1, H ≤ 32 (README.md).

| shape (sequences × tokens) | H | h0 | ours µs | best SOTA | SOTA µs | ours / SOTA | verdict |
|---|---:|---|---:|---|---:|---:|---|
| 1×8K | 96 | h0 random | 372.68 | tirx (fused) | 432.94 | 0.861 | win |
| 1×16K | 96 | h0 random | 735.49 | tirx (fused) | 905.22 | 0.812 | win |
| 1×32K | 96 | h0 random | 1481.52 | inst | 2059.21 | 0.719 | win |
| 1×8K | 72 | h0 random | 326.91 | tirx (split) | 409.7 | 0.798 | win |
| 1×4K | 64 | h0 random | 144.44 | tirx (split) | 166.09 | 0.870 | win |
| 1×8K | 64 | h0 random | 286.08 | tirx (split) | 330.855 | 0.865 | win |
| 1×16K | 64 | h0 random | 578.2 | tirx (split) | 670.0 | 0.863 | win |
| 1×8K | 48 | h0 random | 234.19 | tirx (split) | 307.0 | 0.763 | win |
| 1×2K | 32 | no h0 | 57.55 | tirx (split) | 75.88 | 0.758 | win |
| 1×8K | 32 | no h0 | 193.2 | tirx (split) | 265.91 | 0.727 | win |
| 1×4K | 16 | no h0 | 98.075 | smallbh_fp32 | 120.605 | 0.813 | win |
| 1×32K | 16 | no h0 | 569.4 | frost | 655.61 | 0.869 | win |
| 1×8K | 8 | no h0 | 100.41 | frost | 123.55 | 0.813 | win |
| 2×4K | 96 | h0 random | 314.68 | inst | 363.68 | 0.865 | win |
| 8×1K | 96 | h0 random | 321.9 | inst | 389.78 | 0.826 | win |
| 16×512 | 96 | h0 random | 348.21 | inst | 415.64 | 0.838 | win |
| 4K+2K+1K+512+512 | 96 | h0 random | 334.9 | inst | 381.18 | 0.879 | win |
| 4×2K | 64 | h0 random | 218.42 | inst | 249.24 | 0.876 | win |
| 2×8K | 64 | h0 random | 447.8 | inst | 534.99 | 0.837 | win |
| 8×1000 | 32 | h0 = 0 | 126.47 | inst | 129.48 | 0.977 | tie |
| 2×4K | 32 | h0 random | 149.86 | smallbh_fp32 | 198.04 | 0.757 | win |
| 8×1K | 32 | h0 random | 112.69 | inst | 128.97 | 0.874 | win |
| 6K+1K+1K | 32 | h0 mixed | 221.03 | inst | 315.44 | 0.701 | win |
| 2×8K | 32 | h0 random | 294.81 | smallbh_fp32 | 401.92 | 0.734 | win |
| 16×1K | 32 | h0 = 0 | 217.29 | inst | 267.37 | 0.813 | win |
| 8K+4K+2K+1K+512+512 | 32 | h0 = 0 | 419.33 | inst | 491.62 | 0.853 | win |
| 2×4K | 16 | h0 random | 103.63 | smallbh_fp32 | 138.395 | 0.749 | win |
| 4×2K | 16 | h0 random | 76.19 | smallbh_fp32 | 94.77 | 0.804 | win |
| 1K+3K+4K | 16 | h0 random | 113.61 | smallbh_fp32 | 142.59 | 0.797 | win |
| 6K+1K+1K | 16 | h0 mixed | 159.18 | smallbh_fp32 | 187.95 | 0.847 | win |
| 2×4K | 16 | no h0 | 103.37 | smallbh_fp32 | 138.75 | 0.745 | win |
| 4×2K | 16 | no h0 | 76.39 | smallbh_fp32 | 96.0 | 0.796 | win |
| 8×1K | 16 | h0 = 0 | 56.83 | inst | 68.3 | 0.832 | win |
| 4K+2K+1K+512+512 | 16 | h0 = 0 | 141.06 | inst | 206.34 | 0.684 | win |
| 4224+4928+1344+5888 | 16 | h0 random | 193.89 | smallbh_fp32 | 243.76 | 0.795 | win |
| 12K+2K+1K+1K | 16 | h0 mixed | 360.13 | smallbh_fp32 | 412.16 | 0.874 | win |
| 16×1K | 16 | h0 = 0 | 116.17 | inst | 135.63 | 0.857 | win |
| 8K+4K+2K+1K+512+512 | 16 | h0 = 0 | 318.55 | inst | 436.33 | 0.730 | win |
| 8×1000 | 8 | h0 = 0 | 56.52 | smallbh_fp32 | 54.38 | 1.039 | tie |
| 8×1K | 8 | h0 random | 47.11 | smallbh_fp32 | 53.56 | 0.880 | win |
| 6K+1K+1K | 8 | h0 mixed | 137.42 | frost | 135.94 | 1.011 | tie |
| 4K+2K+1K+512+512 | 8 | h0 = 0 | 108.7 | smallbh_fp32 | 125.49 | 0.866 | win |
| 12K+2K+1K+1K | 8 | h0 mixed | 262.86 | frost | 202.34 | 1.299 | loss |
| 16×1K | 8 | h0 = 0 | 55.6 | inst | 67.58 | 0.823 | win |
| 8K+4K+2K+1K+512+512 | 8 | h0 = 0 | 204.39 | frost | 228.04 | 0.896 | win |
| 6K+1K+1K | 4 | h0 mixed | – | frost | 138.19 | – | SOTA only |
| 8×1K | 4 | h0 = 0 | – | smallbh_fp32 | 42.8 | – | SOTA only |
| 4K+2K+1K+512+512 | 4 | h0 = 0 | – | frost | 111.26 | – | SOTA only |
| 12K+2K+1K+1K | 4 | h0 mixed | – | frost | 160.26 | – | SOTA only |
| 16×1K | 4 | h0 = 0 | – | smallbh_fp32 | 53.97 | – | SOTA only |
| 8K+4K+2K+1K+512+512 | 4 | h0 = 0 | – | frost | 142.69 | – | SOTA only |
