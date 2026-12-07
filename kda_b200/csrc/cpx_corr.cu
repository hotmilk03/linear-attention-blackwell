// cpx_corr.cu -- the CP correction on any row layout (ksc/plan/e2e/CORR_KERNEL.md, 12-06): out[t] = o(0)[t] + Phi[t] . X^T per 64-row tile.
// cp_correct3h's TMA pipeline (csrc/cp21_new.cu) without its dependent global loads and with twice the consumer warps:
//   tiles    CTA b owns tiles [b nt / G, (b + 1) nt / G) of a host SEGMENT TABLE passed by value (__grid_constant__): no ranges / units
//            loads before the first TMA.  Segment g: tiles t0 .. (head-major, ntpr row tiles of 64 per head), valid rows per head nrows,
//            and per operand a (column in 128-col head units for head 0, head stride, row 0): A = Phi (otr), C = o(0) (both loaded by
//            the 64 x 64 bf16 boxes of tm_a / tm_c, SWIZZLE_128B), S = the result (stored by tm_s's 64 x 16 boxes).  X image slot
//            xo + h xs of x16 (fp16 [128][136] images, what cp_compose2's OP_STOREH writes), or xo < 0: a copy tile (no A load, no MMA).
//            PH layout (pieces as heads): A col HN + hN + p, C col hN + p, rows l; S col h, row B_p + l.  SF N = 2 (cp2SJ): A rows p0 + l,
//            C = S rows r0 + l, col h.
//   warps    warp 8 = producer (lane 0: per X slot change one 34,816-B bulk copy into X buffer xi % XBUF; per tile 2 (+ 2) TMA boxes into
//            stage k % CNST).  Warps 0-7 = consumers: warp w owns rows 16 (w & 3) .. + 15 and columns 64 (w >> 2) .. + 63 = one S box.
//   numerics = r5a fused3x's correction role (the PH back end today): A bf16 -> fp16 (RN; exact in the normal range), B = X fp16,
//            mma.sync m16n8k16 f32 with the accumulator from 0 and the k steps in order 0..7 per n-tile, o = bf16(f32(o(0)) + acc).
//            Bitwise equal to fused3x's correction on the same images.  Copy tiles: o = bf16(f32(o(0)) + 0.0f).
// Shapes: cpx_s1x1 (CNST 1, XBUF 1, 67.7 KB: <= 2 CTAs / SM on sm_100a, the 99 KB parts too), cpx_s2x1 (2, 1, 100.4 KB: 2 / SM on sm_100a),
// cpx_s4x2 (4, 2, 200.7 KB: 1 / SM; sm_100a only).  cpx_info: smem bytes of each shape + NSEG.
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

constexpr int D = 128, XB = 136, X16E = D * XB, CT = 64, TILE_B = CT * D * 2;   // X image halfs; tile bytes (bf16 64 x 128) = 16 KB
constexpr int NCW = 8, NT = 32 * (NCW + 1), NSEG = 20;

struct Seg {
  int t0, ntpr, nrows, xo;      // first tile, row tiles per head, valid rows per head, X slot of head 0 (< 0: copy tiles)
  int ac, as, ar, xs;           // A column of head 0 (128-col units), head stride, row 0; X slot head stride
  int cc, cs, cr, r0_;          // C
  int sc, ss, sr, r1_;          // S
};
struct SegTab {
  int n, nt, r2_, r3_;          // segments, tiles
  Seg s[NSEG];
};

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
               :: "r"(sa(m)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* m) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(sa(dst)), "l"(src), "r"(bytes), "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void tma2d_g2s(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(sa(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void tma2d_s2g(const CUtensorMap* map, int c0, int c1, const void* src) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(sa(src)) : "memory");
}
__device__ __forceinline__ void prefetch_map(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(map)) : "memory");
}
__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack_bf16(uint32_t u) { return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u)); }
__device__ __forceinline__ uint32_t bf2h(uint32_t u) {          // bf16x2 -> half2 bits (RN; exact in the normal range) = fused3x's bf2h
  const float2 f = unpack_bf16(u);
  __half2 h = __floats2half2_rn(f.x, f.y);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t swz_off(int r, int c) {    // byte offset of bf16 (row r, col c in [0, 128)) in a 2-box SW128 tile
  const int b = c >> 6, cc = c & 63;
  return b * (CT * 128) + r * 128 + ((((cc >> 3) ^ (r & 7))) << 4) + ((cc & 7) << 1);
}

struct Tile { int ac, ar, cc, cr, sc, sr, x, nval; };
__device__ __forceinline__ Tile tile_of(const SegTab& T, int t) {
  int g = 0;
  while (g + 1 < T.n && t >= T.s[g + 1].t0) ++g;
  const Seg& S = T.s[g];
  const int lt = t - S.t0, h = lt / S.ntpr, r = (lt - h * S.ntpr) * CT;
  Tile c;
  c.ac = (S.ac + h * S.as) * D; c.ar = S.ar + r;
  c.cc = (S.cc + h * S.cs) * D; c.cr = S.cr + r;
  c.sc = (S.sc + h * S.ss) * D; c.sr = S.sr + r;
  c.x = S.xo >= 0 ? S.xo + h * S.xs : -1;
  c.nval = S.nrows - r;
  return c;
}

template <int CNST, int XBUF>
__device__ __forceinline__ void cpx_body(const CUtensorMap* tm_a, const CUtensorMap* tm_c, const CUtensorMap* tm_s,
                                         const uint16_t* __restrict__ x16, const SegTab& T) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* stA = sm;
  uint8_t* stC = sm + CNST * TILE_B;
  uint16_t* sXb = reinterpret_cast<uint16_t*>(sm + 2 * CNST * TILE_B);
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + 2 * CNST * TILE_B + XBUF * X16E * 2);
  uint64_t* empty = full + CNST;
  uint64_t* xfull = empty + CNST;
  uint64_t* xempty = xfull + XBUF;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  const int G = gridDim.x, b = blockIdx.x;
  const int ts = (int)((long long)b * T.nt / G), te = (int)((long long)(b + 1) * T.nt / G);
  if (tx == 0) {
    for (int i = 0; i < CNST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, NCW); }
    for (int i = 0; i < XBUF; ++i) { mbar_init(xfull + i, 1); mbar_init(xempty + i, NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tx == 32 * NCW) { prefetch_map(tm_a); prefetch_map(tm_c); prefetch_map(tm_s); }
  __syncthreads();
  if (warp == NCW) {                                        // ------------------------------ producer
    if (lane != 0) return;
    int k = 0, xi = -1, cx = -1;
    for (int t = ts; t < te; ++t) {
      const Tile c = tile_of(T, t);
      if (c.x >= 0 && c.x != cx) {
        ++xi;
        const int xb = xi % XBUF;
        if (xi >= XBUF) mbar_wait(xempty + xb, ((xi / XBUF) - 1) & 1);
        mbar_expect_tx(xfull + xb, X16E * 2);
        bulk_g2s(sXb + xb * X16E, x16 + (size_t)c.x * X16E, X16E * 2, xfull + xb);
        cx = c.x;
      }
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
  // ------------------------------------------------------------------------------------------ consumers
  const int g = lane >> 2, t4 = lane & 3, r0 = 16 * (warp & 3), ch = warp >> 2;
  const int lr = r0 + (lane & 7) + ((lane >> 3) & 1) * 8;  // A ldmatrix row (matrices: rows 0-7 / 8-15 x k lo / hi)
  const int kh = (lane >> 4) * 8;                          // A k offset of this lane's matrix
  const int bn = 64 * ch + 8 * (lane >> 4) + (lane & 7);   // B ldmatrix row (X row n) of pair jp = 0: matrices (j, k lo/hi), (j+1, k lo/hi)
  const int bk = 8 * ((lane >> 3) & 1);
  int k = 0, xi = -1, cx = -1;
  for (int t = ts; t < te; ++t) {
    const Tile c = tile_of(T, t);
    const bool hx = c.x >= 0;
    if (hx && c.x != cx) {
      if (xi >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(xempty + (xi % XBUF)); }
      ++xi;
      mbar_wait(xfull + (xi % XBUF), (xi / XBUF) & 1);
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
      const uint32_t xbase = sa(sXb + (xi % XBUF) * X16E);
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
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes -> visible to the TMA store
    __syncwarp();
    if (lane == 0) {
      if (r0 < c.nval) tma2d_s2g(tm_s, c.sc + 64 * ch, c.sr + r0, C + ch * (CT * 128) + r0 * 128);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the stage may be refilled after this
      mbar_arrive(empty + st);
    }
    __syncwarp();
    ++k;
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");   // stores complete before exit
}

template <int CNST, int XBUF>
__host__ __device__ constexpr int smem_of() { return 2 * CNST * TILE_B + XBUF * X16E * 2 + 8 * (2 * CNST + 2 * XBUF); }

#ifndef CPX_NO_KERNELS          // csrc/cp2x_corr.cu is built on this file's helpers with -DCPX_NO_KERNELS (tools/build_cubins.py)
extern "C" __global__ void __launch_bounds__(NT, 2)
cpx_s1x1(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c, const __grid_constant__ CUtensorMap tm_s,
         const uint16_t* __restrict__ x16, const __grid_constant__ SegTab T) {
  cpx_body<1, 1>(&tm_a, &tm_c, &tm_s, x16, T);
}
extern "C" __global__ void __launch_bounds__(NT, 2)
cpx_s2x1(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c, const __grid_constant__ CUtensorMap tm_s,
         const uint16_t* __restrict__ x16, const __grid_constant__ SegTab T) {
  cpx_body<2, 1>(&tm_a, &tm_c, &tm_s, x16, T);
}
extern "C" __global__ void __launch_bounds__(NT, 1)
cpx_s4x2(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c, const __grid_constant__ CUtensorMap tm_s,
         const uint16_t* __restrict__ x16, const __grid_constant__ SegTab T) {
  cpx_body<4, 2>(&tm_a, &tm_c, &tm_s, x16, T);
}
extern "C" __global__ void cpx_info(int* o) {
  o[0] = smem_of<1, 1>(); o[1] = smem_of<2, 1>(); o[2] = smem_of<4, 2>(); o[3] = NSEG; o[4] = (int)sizeof(SegTab); o[5] = NT;
}
#endif
