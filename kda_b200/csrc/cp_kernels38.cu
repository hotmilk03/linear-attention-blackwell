// cp_kernels38.cu -- cp_kernels2.cu (unchanged above the marker) + cp_correct3f:
// the CP v2 correction for the CP-H FOLDED layout (CP-H v0, world cph0).  CP-H runs every CP piece of one sequence as a HEAD BLOCK of one
// single-sequence k8-hybrid call: out_f [L rows x H' * 128 cols], head block b < N = main piece b, block N + p - 1 = transfer piece p
// (v = 0, init I).  cp_correct3f reads the main tile (block p) and the transfer tile (block N + p - 1) of piece p at local row
// tok0 - p * L, adds otr . X_p (fp16 image slot U.w), and stores into the USER output [T rows x H * 128 cols] at the absolute row tok0.
// Units with p = 0 point U.w at an all-zero image (pure copy of the main tile: bf16 -> fp32 + 0 -> bf16 is exact).
// cp_kernels2.cu -- cpds v2 compose + correction (2026-10-30, after the first B200 run: results/cpds-vast/).
// v1 measured compose 2.37 us/step for NST 2 and 3 alike and +0.8 us for 3xTF32: the step is not load latency but the
// LSU cp.async path (64 KB of M_p per step at ~18 B/clk/SM, the same rate kcomp_rs and CAKE's split_scan show) plus the
// GEMM.  v1 correction ran at 0.125 mma/clk/SM and 1.3-1.8 TB/s: load -> compute -> store with no overlap.
//
// compose (cp_compose2): one kernel walks a host-built per-CTA PROGRAM of ops over one fp32 workspace `base`:
//   LOADZ src            consumers load the CTA's 16-row slab Z (row stride 128) into smem
//   STOREZ dst           consumers store Z to dst
//   STEP m bias out      Z <- Z . M + bias (16 x 128, or none) ; out <- Z (or none)
//   BARRIER              grid-wide barrier (all CTAs co-resident: grid <= #SMs, 1 CTA / SM)
//   END
// A producer warp (warp 4) streams every STEP's M (128 row copies of 512 B into padded [128][136] smem) and bias rows
// (16 x 512 B) with cp.async.bulk + mbarrier complete_tx, NST stages ahead; 4 consumer warps do the tf32 mma.sync GEMM
// (warp w: output columns 32w..32w+31) and the stores.  The same kernel runs
//   sequential : LOADZ X_1, STOREZ carry[1], STEP(M_p, b_p, carry[p+1] / fin) for p = 1..N-1        (N-1 steps)
//   two-level  : phase 1 group prefixes [c; A] (256 rows: 16 slabs / group) -> BARRIER -> phase 2 sequential over
//                group ends -> BARRIER -> phase 3 parallel fill X_q = X_{e_j} A_{q-1} + c_{q-1}  (~2 sqrt(N) steps)
// correct (cp_correct2): out[t] += X_p . otr[t]; items of up to ITEM tokens of one (piece, head); X_p staged once per
// item in smem as fp16 (XMODE 0: one GEMM, X to 2^-11, A = bf16 -> fp16 exact) or bf16 hi + lo (XMODE 2: two GEMMs);
// each warp walks 16-token sub-tiles with the next sub-tile's A and C prefetched in registers (loads overlap MMAs).
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef TMAP
#define TMAP 1                        // compose M ingest: 1 = 4 x 2D TMA boxes (128 rows x 32 fp32, SWIZZLE_128B) per step
#endif                                //                   0 = 128 row bulk copies into padded smem (v2a; slow: per-copy cost)
#ifndef NST
#define NST 2
#endif
#ifndef NOLOAD
#define NOLOAD 0                      // diagnostic: the producer completes each stage without copying (compute-only step)
#endif
#ifndef SPLIT
#define SPLIT 1                       // compose operands: 1 = tf32 RNA, 3 = 3xTF32
#endif
#ifndef XMODE
#define XMODE 0                       // correction X: 0 = fp16, 2 = bf16 hi + lo
#endif
constexpr int D = 128, MS = 136, XS = 132, ROWS = 16, XB = 136;
#if TMAP
constexpr int ST_M = D * D, ST_B = ROWS * D, ST = ST_M + ST_B;         // floats per stage: 4 swizzled boxes + bias rows
#else
constexpr int ST_M = D * MS, ST_B = ROWS * XS, ST = ST_M + ST_B;       // floats per stage (padded rows)
#endif
constexpr int SMEM_COMPOSE = (NST * ST + ROWS * XS) * 4 + 128;          // + mbarriers
constexpr int SMEM_CORRECT = (XMODE == 2 ? 2 : 1) * D * XB * 2;
enum { OP_END = 0, OP_LOADZ = 1, OP_STOREZ = 2, OP_STEP = 3, OP_BARRIER = 4, OP_STOREH = 5 };
// OP_STOREH dst: Z rows as fp16 into the padded [128][XB] X_p image read by cp_correct3 (offset in halfs, row stride XB)

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t tf32(float x) { uint32_t r; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ void mma_tf32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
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
// physical output column of logical n-tile j, tile column c (0..7) for warp w.  TMAP: n = 32w + 4 (j + 4 (c >> 2)) + (c & 3)
// makes the swizzled B reads conflict-free (chunk j + 4u XOR row bits); else the plain n = 32w + 8j + c.
__device__ __forceinline__ int pcol(int w, int j, int c) {
#if TMAP
  return 32 * w + 4 * (j + 4 * (c >> 2)) + (c & 3);
#else
  return 32 * w + 8 * j + c;
#endif
}
__device__ __forceinline__ float ldB(const float* sM, int k, int w, int j, int c) {
#if TMAP
  const int chunk = (j + 4 * (c >> 2)) ^ (k & 7);           // SWIZZLE_128B: 16-B chunk index XOR (row mod 8)
  return *reinterpret_cast<const float*>(reinterpret_cast<const char*>(sM) + w * 16384 + k * 128 + (chunk << 4) + ((c & 3) << 2));
#else
  return sM[k * MS + pcol(w, j, c)];
#endif
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ldg32(const void* p) { uint32_t v; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack_bf16(uint32_t u) { return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u)); }
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t u) { const float2 f = unpack_bf16(u); return pack_f16(f.x, f.y); }

// grid barrier: bar[0] = arrivals, bar[1] = generation (monotone across launches; bar[0] returns to 0)
__device__ __forceinline__ void grid_barrier(int* bar) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const int gen = ld_acquire(bar + 1);
    if (atomicAdd(bar, 1) == (int)gridDim.x - 1) {
      atomicExch(bar, 0);
      __threadfence();
      st_release(bar + 1, gen + 1);
    } else {
      while (ld_acquire(bar + 1) == gen) __nanosleep(32);
    }
  }
  __syncthreads();
}

// ------------------------------------------------------------------------------------------------------------ compose
// prog: int4 [n_cta][max_ops] = (op, a, b, c) float offsets into base (-1 = none)
extern "C" __global__ void __launch_bounds__(160, 1)
cp_compose2(const __grid_constant__ CUtensorMap tmap, float* __restrict__ base, const int4* __restrict__ prog, int max_ops,
            int* bar, uint16_t* __restrict__ h16) {
  extern __shared__ __align__(1024) float smem[];
  float* sZ = smem + NST * ST;                              // [16][XS]
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST * ST + ROWS * XS);
  uint64_t* empty = full + NST;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  const int4* P = prog + (size_t)blockIdx.x * max_ops;
  if (tx == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4) {                                          // ------------------------------ producer
    int k = 0;                                              // STEP counter
    for (int i = 0; i < max_ops; ++i) {
      const int4 op = P[i];
      if (op.x == OP_END) break;
      if (op.x == OP_BARRIER) {
        grid_barrier(bar);
        asm volatile("fence.proxy.async.global;" ::: "memory");   // later TMA reads see the other CTAs' stores
        continue;
      }
      if (op.x != OP_STEP) continue;
      const int st = k % NST;
      if (lane == 0) {
        if (k >= NST) mbar_wait(empty + st, ((k / NST) - 1) & 1);
        if (NOLOAD) mbar_arrive(full + st);
        else mbar_expect_tx(full + st, D * 512u + (op.z >= 0 ? ROWS * 512u : 0u));
      }
      __syncwarp();
      if (NOLOAD) { ++k; continue; }
      float* sM = smem + st * ST;
#if TMAP
      if (lane < 4) tma2d_g2s(sM + lane * 4096, &tmap, 32 * lane, op.y / D, full + st);   // box = 128 rows x 32 cols
      if (op.z >= 0 && lane == 4) bulk_g2s(sM + ST_M, base + op.z, ROWS * 512u, full + st);
#else
      const float* M = base + op.y;
#pragma unroll
      for (int r = lane; r < D; r += 32) bulk_g2s(sM + r * MS, M + (size_t)r * D, 512u, full + st);
      if (op.z >= 0 && lane < ROWS) bulk_g2s(sM + ST_M + lane * XS, base + op.z + (size_t)lane * D, 512u, full + st);
#endif
      ++k;
    }
    return;
  }
  // ------------------------------------------------------------------------------------- consumers (warps 0-3)
  const int g = lane >> 2, t = lane & 3;
  int k = 0;
  for (int i = 0; i < max_ops; ++i) {
    const int4 op = P[i];
    if (op.x == OP_END) break;
    if (op.x == OP_BARRIER) { grid_barrier(bar); continue; }
    if (op.x == OP_LOADZ) {
      asm volatile("bar.sync 1, 128;" ::: "memory");      // previous readers of sZ are done
      for (int e = tx; e < ROWS * D / 4; e += 128) {
        const int r = e >> 5, c = (e & 31) * 4;
        *reinterpret_cast<float4*>(sZ + r * XS + c) = __ldcg(reinterpret_cast<const float4*>(base + op.y + (size_t)r * D + c));
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      continue;
    }
    if (op.x == OP_STOREZ) {
      for (int e = tx; e < ROWS * D / 4; e += 128) {
        const int r = e >> 5, c = (e & 31) * 4;
        *reinterpret_cast<float4*>(base + op.y + (size_t)r * D + c) = *reinterpret_cast<const float4*>(sZ + r * XS + c);
      }
      continue;
    }
    if (op.x == OP_STOREH) {
      for (int e = tx; e < ROWS * D / 4; e += 128) {
        const int r = e >> 5, c = (e & 31) * 4;
        const float4 z = *reinterpret_cast<const float4*>(sZ + r * XS + c);
        *reinterpret_cast<uint2*>(h16 + op.y + (size_t)r * XB + c) = make_uint2(pack_f16(z.x, z.y), pack_f16(z.z, z.w));
      }
      continue;
    }
    // STEP
    const int st = k % NST;
    mbar_wait(full + st, (k / NST) & 1);
    const float* sM = smem + st * ST;
    const float* sB = sM + ST_M;
#if TMAP
    constexpr int BS = D;                                   // bias rows: unpadded (one 8-KB bulk copy)
#else
    constexpr int BS = XS;
#endif
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = pcol(warp, j, 2 * t);                   // columns c0, c0 + 1 (contiguous in both maps)
      if (op.z >= 0) {
        const float2 u = *reinterpret_cast<const float2*>(sB + g * BS + c0);
        const float2 w = *reinterpret_cast<const float2*>(sB + (g + 8) * BS + c0);
        acc[j][0] = u.x; acc[j][1] = u.y; acc[j][2] = w.x; acc[j][3] = w.y;
      } else {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      }
    }
#pragma unroll 2
    for (int k0 = 0; k0 < D; k0 += 8) {
      const float x0 = sZ[g * XS + k0 + t], x1 = sZ[(g + 8) * XS + k0 + t];
      const float x2 = sZ[g * XS + k0 + t + 4], x3 = sZ[(g + 8) * XS + k0 + t + 4];
      uint32_t a[4] = {tf32(x0), tf32(x1), tf32(x2), tf32(x3)};
#if SPLIT == 3
      uint32_t al[4] = {tf32(x0 - __uint_as_float(a[0])), tf32(x1 - __uint_as_float(a[1])),
                        tf32(x2 - __uint_as_float(a[2])), tf32(x3 - __uint_as_float(a[3]))};
#endif
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float y0 = ldB(sM, k0 + t, warp, j, g), y1 = ldB(sM, k0 + t + 4, warp, j, g);
        const uint32_t b0 = tf32(y0), b1 = tf32(y1);
        mma_tf32(acc[j], a, b0, b1);
#if SPLIT == 3
        mma_tf32(acc[j], al, b0, b1);
        mma_tf32(acc[j], a, tf32(y0 - __uint_as_float(b0)), tf32(y1 - __uint_as_float(b1)));
#endif
      }
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");        // all reads of sZ / stage st done
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + st);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = pcol(warp, j, 2 * t);
      *reinterpret_cast<float2*>(sZ + g * XS + c0) = make_float2(acc[j][0], acc[j][1]);
      *reinterpret_cast<float2*>(sZ + (g + 8) * XS + c0) = make_float2(acc[j][2], acc[j][3]);
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (op.w >= 0) {
      for (int e = tx; e < ROWS * D / 4; e += 128) {
        const int r = e >> 5, c = (e & 31) * 4;
        *reinterpret_cast<float4*>(base + op.w + (size_t)r * D + c) = *reinterpret_cast<const float4*>(sZ + r * XS + c);
      }
    }
    ++k;
  }
}

// ------------------------------------------------------------------------------------------------------------ correct
// items[i] = {p, h, tok0, ntok}; carry: fp32 [N][H][128][128] (piece p uses carry[p]); out / otr: bf16 [T][H][128]
extern "C" __global__ void __launch_bounds__(128)
cp_correct2(const __nv_bfloat16* __restrict__ otr, __nv_bfloat16* __restrict__ out, const float* __restrict__ carry,
            const int4* __restrict__ items, int n_items, int H) {
  extern __shared__ __align__(16) uint16_t smx[];
  uint16_t* sXh = smx;
  uint16_t* sXl = smx + D * XB;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31, g = lane >> 2, t = lane & 3;
  const size_t PS = (size_t)H * D * D;
  for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
    const int4 T = items[it];
    const int p = T.x, h = T.y, tok_item = T.z, ntok_item = T.w;
    __syncthreads();
    const float* X = carry + (size_t)p * PS + (size_t)h * D * D;
    for (int e = tx; e < D * D / 4; e += 128) {
      const int v = e >> 5, k = (e & 31) * 4;
      const float4 x = __ldcg(reinterpret_cast<const float4*>(X + (size_t)v * D + k));
#if XMODE == 2
      const uint32_t h01 = pack_bf16(x.x, x.y), h23 = pack_bf16(x.z, x.w);
      *reinterpret_cast<uint2*>(sXh + v * XB + k) = make_uint2(h01, h23);
      const float2 f01 = unpack_bf16(h01), f23 = unpack_bf16(h23);
      *reinterpret_cast<uint2*>(sXl + v * XB + k) = make_uint2(pack_bf16(x.x - f01.x, x.y - f01.y), pack_bf16(x.z - f23.x, x.w - f23.y));
#else
      *reinterpret_cast<uint2*>(sXh + v * XB + k) = make_uint2(pack_f16(x.x, x.y), pack_f16(x.z, x.w));
#endif
    }
    __syncthreads();
    const int nsub = (ntok_item + 15) / 16;
    uint32_t a[8][4], cin[16][2];                          // current sub-tile operands
    uint32_t an[8][4], cn[16][2];                          // next sub-tile (prefetched while the current one computes)
    auto load = [&](int sub, uint32_t (*A)[4], uint32_t (*C)[2]) {
      const int r0 = 16 * sub + g, r1 = r0 + 8;
      const bool v0 = r0 < ntok_item, v1 = r1 < ntok_item;
      const size_t row0 = ((size_t)(tok_item + r0) * H + h) * D, row1 = ((size_t)(tok_item + r1) * H + h) * D;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int kc = 16 * kk + 2 * t;
        A[kk][0] = v0 ? ldg32(otr + row0 + kc) : 0u;
        A[kk][1] = v1 ? ldg32(otr + row1 + kc) : 0u;
        A[kk][2] = v0 ? ldg32(otr + row0 + kc + 8) : 0u;
        A[kk][3] = v1 ? ldg32(otr + row1 + kc + 8) : 0u;
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int c = 8 * j + 2 * t;
        C[j][0] = v0 ? *reinterpret_cast<const uint32_t*>(out + row0 + c) : 0u;
        C[j][1] = v1 ? *reinterpret_cast<const uint32_t*>(out + row1 + c) : 0u;
      }
    };
    int sub = warp;
    if (sub < nsub) load(sub, a, cin);
    for (; sub < nsub; sub += 4) {
      const int nxt = sub + 4;
      if (nxt < nsub) load(nxt, an, cn);
      const int r0 = 16 * sub + g, r1 = r0 + 8;
      const bool v0 = r0 < ntok_item, v1 = r1 < ntok_item;
      const size_t row0 = ((size_t)(tok_item + r0) * H + h) * D, row1 = ((size_t)(tok_item + r1) * H + h) * D;
#if XMODE == 0
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
#pragma unroll
        for (int q = 0; q < 4; ++q) a[kk][q] = bf16x2_to_f16x2(a[kk][q]);
#endif
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int c = 8 * j + 2 * t;
        const float2 f0 = unpack_bf16(cin[j][0]), f1 = unpack_bf16(cin[j][1]);
        float acc[4] = {f0.x, f0.y, f1.x, f1.y};
        const int nb = (8 * j + g) * XB + 2 * t;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sXh + nb + 16 * kk);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sXh + nb + 16 * kk + 8);
#if XMODE == 2
          mma_bf16(acc, a[kk], b0, b1);
          mma_bf16(acc, a[kk], *reinterpret_cast<const uint32_t*>(sXl + nb + 16 * kk),
                   *reinterpret_cast<const uint32_t*>(sXl + nb + 16 * kk + 8));
#else
          mma_f16(acc, a[kk], b0, b1);
#endif
        }
        if (v0) *reinterpret_cast<uint32_t*>(out + row0 + c) = pack_bf16(acc[0], acc[1]);
        if (v1) *reinterpret_cast<uint32_t*>(out + row1 + c) = pack_bf16(acc[2], acc[3]);
      }
      if (nxt < nsub) {
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
#pragma unroll
          for (int q = 0; q < 4; ++q) a[kk][q] = an[kk][q];
#pragma unroll
        for (int j = 0; j < 16; ++j) { cin[j][0] = cn[j][0]; cin[j][1] = cn[j][1]; }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------ correct v3
// out[t] += X_p . otr[t], persistent: CTA b walks units [ranges[b].x, ranges[b].y) of units[] = {p, h, tok0, -} (64-token
// tiles, p-major then h then token, so a range touches 1-2 (piece, head) pairs).  Warp 4 = producer: per unit 2 + 2 TMA
// boxes (64 rows x 64 bf16, SWIZZLE_128B) of otr and out into stage st (CNST deep); per (p, h) change one 34,816-B bulk
// copy of the fp16 X_p image (written by the compose's OP_STOREH) into X buffer xi % XBUF.  Warps 0-3 = consumers, warp w
// owns tile rows 16w..16w+15: A by ldmatrix.x4 (swizzled) -> fp16, C seeded from the out tile, mma.sync m16n8k16 f16,
// result written back into the out tile, then the warp TMA-stores its 16 rows (box 64 x 16) and releases the stage.
#ifndef CNST
#define CNST 4
#endif
#ifndef XBUF
#define XBUF 2
#endif
constexpr int CT = 64, X16E = D * XB, TILE_B = CT * D * 2;                 // tile bytes (bf16 64 x 128) = 16 KB
constexpr int SMEM_C3 = 2 * CNST * TILE_B + XBUF * X16E * 2 + 256;
__device__ __forceinline__ void tma2d_s2g(const CUtensorMap* map, int c0, int c1, const void* src) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(sa(src)) : "memory");
}
__device__ __forceinline__ uint32_t swz_off(int r, int c) {   // byte offset of bf16 (row r, col c in [0,128)) in a tile
  const int b = c >> 6, cc = c & 63;
  return b * (CT * 128) + r * 128 + ((((cc >> 3) ^ (r & 7))) << 4) + ((cc & 7) << 1);
}
extern "C" __global__ void __launch_bounds__(160, 1)
cp_correct3(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c,
            const __grid_constant__ CUtensorMap tm_s, const uint16_t* __restrict__ x16, const int4* __restrict__ units,
            const int2* __restrict__ ranges, int H) {
  extern __shared__ __align__(1024) uint8_t sm3[];
  uint8_t* stA = sm3;
  uint8_t* stC = sm3 + CNST * TILE_B;
  uint16_t* sXb = reinterpret_cast<uint16_t*>(sm3 + 2 * CNST * TILE_B);
  uint64_t* full = reinterpret_cast<uint64_t*>(sm3 + 2 * CNST * TILE_B + XBUF * X16E * 2);
  uint64_t* empty = full + CNST;
  uint64_t* xfull = empty + CNST;
  uint64_t* xempty = xfull + XBUF;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  const int2 R = ranges[blockIdx.x];
  if (tx == 0) {
    for (int i = 0; i < CNST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    for (int i = 0; i < XBUF; ++i) { mbar_init(xfull + i, 1); mbar_init(xempty + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4) {                                          // ------------------------------ producer
    if (lane != 0) return;
    int k = 0, xi = -1, cp = -1, ch = -1;
    for (int u = R.x; u < R.y; ++u) {
      const int4 U = units[u];
      if (U.x != cp || U.y != ch) {
        ++xi;
        const int xb = xi % XBUF;
        if (xi >= XBUF) mbar_wait(xempty + xb, ((xi / XBUF) - 1) & 1);
        mbar_expect_tx(xfull + xb, X16E * 2);
        bulk_g2s(sXb + xb * X16E, x16 + ((size_t)U.x * H + U.y) * X16E, X16E * 2, xfull + xb);
        cp = U.x; ch = U.y;
      }
      const int st = k % CNST;
      if (k >= CNST) mbar_wait(empty + st, ((k / CNST) - 1) & 1);
      mbar_expect_tx(full + st, 2 * TILE_B);
      for (int b = 0; b < 2; ++b) {
        tma2d_g2s(stA + st * TILE_B + b * (CT * 128), &tm_a, U.y * D + 64 * b, U.z, full + st);
        tma2d_g2s(stC + st * TILE_B + b * (CT * 128), &tm_c, U.y * D + 64 * b, U.z, full + st);
      }
      ++k;
    }
    return;
  }
  // ------------------------------------------------------------------------------------------ consumers
  const int g = lane >> 2, t = lane & 3, r0 = 16 * warp;
  int k = 0, xi = -1, cp = -1, ch = -1;
  for (int u = R.x; u < R.y; ++u) {
    const int4 U = units[u];
    if (U.x != cp || U.y != ch) {
      if (xi >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(xempty + (xi % XBUF)); }
      ++xi;
      mbar_wait(xfull + (xi % XBUF), (xi / XBUF) & 1);
      cp = U.x; ch = U.y;
    }
    const uint16_t* sX = sXb + (xi % XBUF) * X16E;
    const int st = k % CNST;
    mbar_wait(full + st, (k / CNST) & 1);
    const uint8_t* A = stA + st * TILE_B;
    uint8_t* C = stC + st * TILE_B;
    uint32_t a[8][4];
    {
      const int lr = r0 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t addr = sa(A + swz_off(lr, 16 * kk + (lane >> 4) * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[kk][0]), "=r"(a[kk][1]), "=r"(a[kk][2]), "=r"(a[kk][3]) : "r"(addr));
#pragma unroll
        for (int q = 0; q < 4; ++q) a[kk][q] = bf16x2_to_f16x2(a[kk][q]);
      }
    }
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const int c = 8 * j + 2 * t;
      uint32_t* c0p = reinterpret_cast<uint32_t*>(C + swz_off(r0 + g, c));
      uint32_t* c1p = reinterpret_cast<uint32_t*>(C + swz_off(r0 + g + 8, c));
      const float2 f0 = unpack_bf16(*c0p), f1 = unpack_bf16(*c1p);
      float acc[4] = {f0.x, f0.y, f1.x, f1.y};
      const int nb = (8 * j + g) * XB + 2 * t;              // B[k][n] = X[n][k]
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        mma_f16(acc, a[kk], *reinterpret_cast<const uint32_t*>(sX + nb + 16 * kk),
                *reinterpret_cast<const uint32_t*>(sX + nb + 16 * kk + 8));
      *c0p = pack_bf16(acc[0], acc[1]);
      *c1p = pack_bf16(acc[2], acc[3]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes -> visible to the TMA store
    __syncwarp();
    if (lane == 0) {
      for (int b = 0; b < 2; ++b) tma2d_s2g(&tm_s, U.y * D + 64 * b, U.z + r0, C + b * (CT * 128) + r0 * 128);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the stage may be refilled after this
      mbar_arrive(empty + st);
    }
    __syncwarp();
    ++k;
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");   // stores complete before exit
}

extern "C" __global__ void cp3_info(int* o) { o[0] = SMEM_C3; o[1] = CNST; o[2] = XBUF; }

extern "C" __global__ void cp2_info(int* o) {
  o[0] = SMEM_COMPOSE; o[1] = SMEM_CORRECT; o[2] = NST; o[3] = SPLIT; o[4] = XMODE; o[5] = TMAP;
}

// ------------------------------------------------------------------------------------------------------------ correct v3, folded (CP-H v0)
// CP-H v0: everything below is new here.    Same pipeline as cp_correct3 (producer warp 4, consumers 0-3, CNST stages, XBUF X
// images); only the TMA coordinates and the X image slot differ: units[] = {p, h, tok0 (absolute), x16 slot}.
extern "C" __global__ void __launch_bounds__(160, 1)
cp_correct3f(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c,
             const __grid_constant__ CUtensorMap tm_s, const uint16_t* __restrict__ x16, const int4* __restrict__ units,
             const int2* __restrict__ ranges, int H, int L, int NP) {
  extern __shared__ __align__(1024) uint8_t sm3[];
  uint8_t* stA = sm3;
  uint8_t* stC = sm3 + CNST * TILE_B;
  uint16_t* sXb = reinterpret_cast<uint16_t*>(sm3 + 2 * CNST * TILE_B);
  uint64_t* full = reinterpret_cast<uint64_t*>(sm3 + 2 * CNST * TILE_B + XBUF * X16E * 2);
  uint64_t* empty = full + CNST;
  uint64_t* xfull = empty + CNST;
  uint64_t* xempty = xfull + XBUF;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  const int2 R = ranges[blockIdx.x];
  if (tx == 0) {
    for (int i = 0; i < CNST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    for (int i = 0; i < XBUF; ++i) { mbar_init(xfull + i, 1); mbar_init(xempty + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4) {                                          // ------------------------------ producer
    if (lane != 0) return;
    int k = 0, xi = -1, cp = -1, ch = -1;
    for (int u = R.x; u < R.y; ++u) {
      const int4 U = units[u];
      if (U.x != cp || U.y != ch) {
        ++xi;
        const int xb = xi % XBUF;
        if (xi >= XBUF) mbar_wait(xempty + xb, ((xi / XBUF) - 1) & 1);
        mbar_expect_tx(xfull + xb, X16E * 2);
        bulk_g2s(sXb + xb * X16E, x16 + (size_t)U.w * X16E, X16E * 2, xfull + xb);
        cp = U.x; ch = U.y;
      }
      const int st = k % CNST;
      if (k >= CNST) mbar_wait(empty + st, ((k / CNST) - 1) & 1);
      mbar_expect_tx(full + st, 2 * TILE_B);
      const int row = U.z - U.x * L;                        // local row inside the piece
      const int colm = (U.x * H + U.y) * D;                 // main block p
      const int colt = U.x > 0 ? ((NP + U.x - 1) * H + U.y) * D : colm;   // transfer block of piece p (p = 0: any finite tile)
      for (int b = 0; b < 2; ++b) {
        tma2d_g2s(stA + st * TILE_B + b * (CT * 128), &tm_a, colt + 64 * b, row, full + st);
        tma2d_g2s(stC + st * TILE_B + b * (CT * 128), &tm_c, colm + 64 * b, row, full + st);
      }
      ++k;
    }
    return;
  }
  // ------------------------------------------------------------------------------------------ consumers (cp_correct3's)
  const int g = lane >> 2, t = lane & 3, r0 = 16 * warp;
  int k = 0, xi = -1, cp = -1, ch = -1;
  for (int u = R.x; u < R.y; ++u) {
    const int4 U = units[u];
    if (U.x != cp || U.y != ch) {
      if (xi >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(xempty + (xi % XBUF)); }
      ++xi;
      mbar_wait(xfull + (xi % XBUF), (xi / XBUF) & 1);
      cp = U.x; ch = U.y;
    }
    const uint16_t* sX = sXb + (xi % XBUF) * X16E;
    const int st = k % CNST;
    mbar_wait(full + st, (k / CNST) & 1);
    const uint8_t* A = stA + st * TILE_B;
    uint8_t* C = stC + st * TILE_B;
    uint32_t a[8][4];
    {
      const int lr = r0 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t addr = sa(A + swz_off(lr, 16 * kk + (lane >> 4) * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[kk][0]), "=r"(a[kk][1]), "=r"(a[kk][2]), "=r"(a[kk][3]) : "r"(addr));
#pragma unroll
        for (int q = 0; q < 4; ++q) a[kk][q] = bf16x2_to_f16x2(a[kk][q]);
      }
    }
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const int c = 8 * j + 2 * t;
      uint32_t* c0p = reinterpret_cast<uint32_t*>(C + swz_off(r0 + g, c));
      uint32_t* c1p = reinterpret_cast<uint32_t*>(C + swz_off(r0 + g + 8, c));
      const float2 f0 = unpack_bf16(*c0p), f1 = unpack_bf16(*c1p);
      float acc[4] = {f0.x, f0.y, f1.x, f1.y};
      const int nb = (8 * j + g) * XB + 2 * t;              // B[k][n] = X[n][k]
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        mma_f16(acc, a[kk], *reinterpret_cast<const uint32_t*>(sX + nb + 16 * kk),
                *reinterpret_cast<const uint32_t*>(sX + nb + 16 * kk + 8));
      *c0p = pack_bf16(acc[0], acc[1]);
      *c1p = pack_bf16(acc[2], acc[3]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes -> visible to the TMA store
    __syncwarp();
    if (lane == 0) {
      for (int b = 0; b < 2; ++b) tma2d_s2g(&tm_s, U.y * D + 64 * b, U.z + r0, C + b * (CT * 128) + r0 * 128);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the stage may be refilled after this
      mbar_arrive(empty + st);
    }
    __syncwarp();
    ++k;
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");   // stores complete before exit
}
