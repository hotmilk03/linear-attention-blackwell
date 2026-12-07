// cp2x_corr.cu -- the full cp2x back end of the N = 2 SF CP world (cp2SJ arms; ksc/plan/e2e/CORR_KERNEL.md section 6): ONE launch that
// replaces cp2_correct (csrc/cp2_corr.cu: the piece-1 rows + the X_end compose slabs).  Built on cpx_corr.cu's helpers: tools/build_cubins.py
// concatenates cpx_corr.cu + this file with -DCPX_NO_KERNELS (cpx_corr.cu's own kernels are left out of this cubin).
//   rows    cpx's TMA pipeline (warp 8 = producer: A = Phi and C = o(0) as 64 x 64 SW128 boxes into CNST stages; warps 0-7 = consumers,
//           one 64 x 16 S box each, TMA store of the result) over the host segment table (corr.sf2_segments: X slot of head h = h).  The
//           X image is made IN the kernel: at the CTA's first tile of a head the 8 consumer warps read X_1[h] (fin3 slot h, fp32 [v][k],
//           16 independent float4 loads per thread in two batches) and write the fp16 RN image [128][136] into the X buffer -- the values
//           cp2_correct's __floats2half2_rn staging makes, and the image cpx reads (nothing upstream writes a premade fp16 image here).
//           Named barrier 1 (the 256 consumer threads) before (all done with the previous head's image) and after each staging.
//   slabs   X_end = X_1 M_1 + B_1 (8 H slabs of 16 rows), after the CTA's tiles: cp2_correct's split-fp16 tensor-core compose with the
//           same per-element MMA sequence (acc 0; per k step lo(A) hi(B), hi(A) lo(B), hi(A) hi(B); then + B_1 in fp32).  M_1 is staged
//           as fp16 hi / lo [128 k][128 n] (16-B chunks XOR-swizzled by k & 7) over the stage + X buffers (64 KB, free after the tiles);
//           warp w computes columns 16 w .. 16 w + 15 of the slab's 16 rows.
//   tiles   CTA b: [start(b), start(b + 1)), start(b) = min(nt, min(b, r) c1 + (b - min(b, r)) c2), r = ns % G: the r CTAs with
//           ceil(ns / G) slabs (slab s runs on CTA s % G) take c1 tiles, the rest c2 -- the host picks (c1, c2) with the smallest makespan
//           max(c1 + w ceil(ns / G), c2 + w floor(ns / G)) that covers nt (a slab ~ w tile-units, cp2_correct's SLAB_W idea); computed in
//           the kernel (no table, no dependent load before the first TMA).
// Numerics: out rows bitwise == cp2_correct's (cpx's correction on the same fp16 RN image), st bitwise == cp2_correct's.
// Shapes: cp2x_s1x1 (CNST 1: 67.6 KB, 2 CTAs / SM on sm_100a), cp2x_s2x1 (CNST 2: 100.4 KB, 2 / SM on sm_100a, 1 on the 99 KB parts).
constexpr int DDX = D * D;

__device__ __forceinline__ void bar_cons() { asm volatile("bar.sync 1, %0;" :: "n"(32 * NCW) : "memory"); }

__device__ __forceinline__ int cp2x_start(int nt, int ns, int c1, int c2, int G, int b) {
  const int r = ns % G, m = b < r ? b : r;
  const long long v = (long long)m * c1 + (long long)(b - m) * c2;
  return (int)(v > nt ? nt : v);
}

__device__ __forceinline__ void stage_x32(uint16_t* sX, const float* __restrict__ x, int tc) {
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    float4 f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = __ldg(reinterpret_cast<const float4*>(x) + tc + (it * 8 + j) * (32 * NCW));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q = tc + (it * 8 + j) * (32 * NCW), v = q >> 5, k = (q & 31) * 4;
      __half2 h0 = __floats2half2_rn(f[j].x, f[j].y), h1 = __floats2half2_rn(f[j].z, f[j].w);
      uint2 u;
      u.x = *reinterpret_cast<uint32_t*>(&h0);
      u.y = *reinterpret_cast<uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(sX + v * XB + k) = u;
    }
  }
}

__device__ __forceinline__ int swz2(int r, int kc) { return r * D + ((kc ^ (r & 7)) << 3); }   // cp2_correct's swz (half elements)

template <int CNST>
__host__ __device__ constexpr int cp2x_smem() { return 2 * CNST * TILE_B + X16E * 2 + 8 * (2 * CNST); }
static_assert(cp2x_smem<1>() >= 2 * D * D * 2, "slab staging (M_1 hi / lo, 64 KB) must fit over the stage + X buffers");

template <int CNST>
__device__ __forceinline__ void cp2x_body(const CUtensorMap* tm_a, const CUtensorMap* tm_c, const CUtensorMap* tm_s,
                                          const float* __restrict__ fin3, float* __restrict__ st_out, const SegTab& T, int H, int n_slab,
                                          int c1, int c2) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* stA = sm;
  uint8_t* stC = sm + CNST * TILE_B;
  uint16_t* sX = reinterpret_cast<uint16_t*>(sm + 2 * CNST * TILE_B);
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + 2 * CNST * TILE_B + X16E * 2);
  uint64_t* empty = full + CNST;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  const int G = gridDim.x, b = blockIdx.x;
  const int ts = cp2x_start(T.nt, n_slab, c1, c2, G, b), te = cp2x_start(T.nt, n_slab, c1, c2, G, b + 1);
  if (tx == 0) {
    for (int i = 0; i < CNST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tx == 32 * NCW) { prefetch_map(tm_a); prefetch_map(tm_c); prefetch_map(tm_s); }
  __syncthreads();
  if (warp == NCW) {                                        // ------------------------------ producer (no X copies: consumers stage X)
    if (lane != 0) return;
    int k = 0;
    for (int t = ts; t < te; ++t) {
      const Tile c = tile_of(T, t);
      const int st = k % CNST;
      if (k >= CNST) mbar_wait(empty + st, ((k / CNST) - 1) & 1);
      mbar_expect_tx(full + st, (c.x >= 0 ? 2 : 1) * TILE_B);
      for (int h = 0; h < 2; ++h) {
        if (c.x >= 0) tma2d_g2s(stA + st * TILE_B + h * (CT * 128), tm_a, c.ac + 64 * h, c.ar, full + st);
        tma2d_g2s(stC + st * TILE_B + h * (CT * 128), tm_c, c.cc + 64 * h, c.cr, full + st);
      }
      ++k;
    }
    return;
  }
  // ------------------------------------------------------------------------------------------ consumers: rows
  const int g = lane >> 2, t4 = lane & 3, r0 = 16 * (warp & 3), ch = warp >> 2;
  const int lr = r0 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int kh = (lane >> 4) * 8;
  const int bn = 64 * ch + 8 * (lane >> 4) + (lane & 7);
  const int bk = 8 * ((lane >> 3) & 1);
  const uint32_t xbase = sa(sX);
  int k = 0, cx = -1;
  for (int t = ts; t < te; ++t) {
    const Tile c = tile_of(T, t);
    const bool hx = c.x >= 0;
    if (hx && c.x != cx) {
      if (cx >= 0) bar_cons();                              // every consumer is done with the previous head's image
      stage_x32(sX, fin3 + (size_t)c.x * DDX, tx);
      bar_cons();
      cx = c.x;
    }
    const int st = k % CNST;
    mbar_wait(full + st, (k / CNST) & 1);
    const uint8_t* A = stA + st * TILE_B;
    uint8_t* C = stC + st * TILE_B;
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (hx) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        uint32_t a[4];
        ldsm4(a, sa(A + swz_off(lr, 16 * kk + kh)));
#pragma unroll
        for (int q = 0; q < 4; ++q) a[q] = bf2h(a[q]);
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
          uint32_t bb[4];
          ldsm4(bb, xbase + (uint32_t)(((bn + 16 * jp) * XB + 16 * kk + bk) * 2));
          mma_f16(acc[2 * jp], a, bb[0], bb[1]);
          mma_f16(acc[2 * jp + 1], a, bb[2], bb[3]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = 64 * ch + 8 * j + 2 * t4;
      uint32_t* p0 = reinterpret_cast<uint32_t*>(C + swz_off(r0 + g, col));
      uint32_t* p1 = reinterpret_cast<uint32_t*>(C + swz_off(r0 + g + 8, col));
      const float2 o0 = unpack_bf16(*p0), o1 = unpack_bf16(*p1);
      *p0 = pack_bf16(o0.x + acc[j][0], o0.y + acc[j][1]);
      *p1 = pack_bf16(o1.x + acc[j][2], o1.y + acc[j][3]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      if (r0 < c.nval) tma2d_s2g(tm_s, c.sc + 64 * ch, c.sr + r0, C + ch * (CT * 128) + r0 * 128);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the stage may be refilled (or reused by a slab) after this
      mbar_arrive(empty + st);
    }
    __syncwarp();
    ++k;
  }
  // ------------------------------------------------------------------------------------------ consumers: X_end slabs (s = b, b + G, ..)
  __half* bh = reinterpret_cast<__half*>(sm);                // [128 k][128 n] swizzled, 32 KB
  __half* bl = bh + DDX;                                     // 32 KB
  const int cq = t4 * 2;
  for (int s = b; s < n_slab; s += G) {
    bar_cons();                                              // tiles (and their TMA store reads) / the previous slab are done with smem
    const int h = s >> 3, v0 = (s & 7) * 16;
    const float* xt = fin3 + ((size_t)2 * H + h) * DDX;      // M_1[h]
#pragma unroll 4
    for (int q = tx; q < DDX / 8; q += 32 * NCW) {           // 8 floats -> one 16-B chunk of hi and of lo (cp2_correct's split)
      const int kr = q >> 4, kc = q & 15;
      const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt + (size_t)kr * D + kc * 8));
      const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + (size_t)kr * D + kc * 8 + 4));
      const float f[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      __align__(16) __half hh[8], hl[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        hh[e] = __float2half_rn(f[e]);
        hl[e] = __float2half_rn(f[e] - __half2float(hh[e]));
      }
      *reinterpret_cast<uint4*>(&bh[swz2(kr, kc)]) = *reinterpret_cast<const uint4*>(hh);
      *reinterpret_cast<uint4*>(&bl[swz2(kr, kc)]) = *reinterpret_cast<const uint4*>(hl);
    }
    const float* xs = fin3 + (size_t)h * DDX + (size_t)v0 * D;   // X_1[h] rows v0 .. v0 + 15 (A fragments, split in registers)
    uint32_t ah[8][4], al[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const int r = g + (f & 1) * 8, kq = ks * 16 + cq + (f >> 1) * 8;
        const float2 x = __ldg(reinterpret_cast<const float2*>(xs + (size_t)r * D + kq));
        const __half2 hh = __floats2half2_rn(x.x, x.y);
        const float2 hf = __half22float2(hh);
        const __half2 hl = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
        ah[ks][f] = *reinterpret_cast<const uint32_t*>(&hh);
        al[ks][f] = *reinterpret_cast<const uint32_t*>(&hl);
      }
    }
    bar_cons();
    float acc[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int nc = warp * 2 + n;                         // 8-column chunk of the slab's output
        const int kr = ks * 16 + (lane & 15);
        uint32_t b0h, b1h, b0l, b1l;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0h), "=r"(b1h) : "r"(sa(&bh[swz2(kr, nc)])));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0l), "=r"(b1l) : "r"(sa(&bl[swz2(kr, nc)])));
        mma_f16(acc[n], al[ks], b0h, b1h);
        mma_f16(acc[n], ah[ks], b0l, b1l);
        mma_f16(acc[n], ah[ks], b0h, b1h);
      }
    }
    const float* xb = fin3 + ((size_t)H + h) * DDX;          // B_1[h]
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int r = v0 + g + hf * 8, j = (warp * 2 + n) * 8 + cq;
        const float2 bb = *reinterpret_cast<const float2*>(xb + (size_t)r * D + j);
        *reinterpret_cast<float2*>(st_out + ((size_t)h * D + r) * D + j) = make_float2(acc[n][hf * 2] + bb.x, acc[n][hf * 2 + 1] + bb.y);
      }
    }
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");   // row stores complete before exit
}

extern "C" __global__ void __launch_bounds__(NT, 2)
cp2x_s1x1(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c, const __grid_constant__ CUtensorMap tm_s,
          const float* __restrict__ fin3, float* __restrict__ st_out, const __grid_constant__ SegTab T, int H, int n_slab, int c1, int c2) {
  cp2x_body<1>(&tm_a, &tm_c, &tm_s, fin3, st_out, T, H, n_slab, c1, c2);
}
extern "C" __global__ void __launch_bounds__(NT, 2)
cp2x_s2x1(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c, const __grid_constant__ CUtensorMap tm_s,
          const float* __restrict__ fin3, float* __restrict__ st_out, const __grid_constant__ SegTab T, int H, int n_slab, int c1, int c2) {
  cp2x_body<2>(&tm_a, &tm_c, &tm_s, fin3, st_out, T, H, n_slab, c1, c2);
}
extern "C" __global__ void cp2x_info(int* o) {
  o[0] = cp2x_smem<1>(); o[1] = cp2x_smem<2>(); o[2] = NSEG; o[3] = (int)sizeof(SegTab); o[4] = NT; o[5] = 2;
}
