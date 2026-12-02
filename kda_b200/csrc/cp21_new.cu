
// ============================================================================================================ c20d B1 (cp21_new.cu)
// C20D_MARKER: everything below is new in c20d (appended by cp21.py build to a pinned copy of cpds/cp_kernels2.cu).
// cp_correct3h  the fp16 (O16) correction: A = otr tile (fp16 bits, no conversion), C = main tile (fp16; bf16 for p == 0 units: HF piece-0
//               conversion copy with the all-zero X slot), result bf16 -> tm_s.  units[] = {p, h, tok0, x16 slot}; A column = (h + acol) * 128,
//               C / S column = h * 128.  SF: tm_c and tm_s are the same user-output tensor (in place: a CTA loads its tile before it stores it).
// cp_corrfuse   CF (N <= 4): compose fused into the correction.  CTA b < n_comp first runs its cp_compose2 program (sequential, no grid
//               barrier; every OP_STOREH of a 16-row slab of X_p bumps flags[slot]); then every CTA walks its correction units; the producer
//               stages an X image only after flags[slot] == 8 (all 8 slabs; ld.acquire + fence.proxy.async).  All CTAs co-resident (grid <= SMs,
//               1 CTA / SM by smem).  The last CTA to finish zeroes flags and the done counter (stream order makes it visible to the next call).
__device__ __forceinline__ float2 unpack_f16(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }

template <bool FUSE>
__device__ __forceinline__ void corr_units(uint8_t* sm3, const CUtensorMap* tm_a, const CUtensorMap* tm_c, const CUtensorMap* tm_s,
                                           const uint16_t* __restrict__ x16, const int4* __restrict__ units, int2 R, int acol,
                                           const int* flags) {
  uint8_t* stA = sm3;
  uint8_t* stC = sm3 + CNST * TILE_B;
  uint16_t* sXb = reinterpret_cast<uint16_t*>(sm3 + 2 * CNST * TILE_B);
  uint64_t* full = reinterpret_cast<uint64_t*>(sm3 + 2 * CNST * TILE_B + XBUF * X16E * 2);
  uint64_t* empty = full + CNST;
  uint64_t* xfull = empty + CNST;
  uint64_t* xempty = xfull + XBUF;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  if (tx == 0) {
    for (int i = 0; i < CNST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    for (int i = 0; i < XBUF; ++i) { mbar_init(xfull + i, 1); mbar_init(xempty + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4) {                                          // ------------------------------ producer
    if (lane == 0) {
      int k = 0, xi = -1, cs = -1;
      for (int u = R.x; u < R.y; ++u) {
        const int4 U = units[u];
        if (U.w != cs) {
          ++xi;
          const int xb = xi % XBUF;
          if (xi >= XBUF) mbar_wait(xempty + xb, ((xi / XBUF) - 1) & 1);
          if (FUSE && U.x > 0) {                            // CF: wait for the 8 slabs of X_p (written by compose CTAs, generic proxy)
            while (ld_acquire(flags + U.w) < 8) __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          mbar_expect_tx(xfull + xb, X16E * 2);
          bulk_g2s(sXb + xb * X16E, x16 + (size_t)U.w * X16E, X16E * 2, xfull + xb);
          cs = U.w;
        }
        const int st = k % CNST;
        if (k >= CNST) mbar_wait(empty + st, ((k / CNST) - 1) & 1);
        mbar_expect_tx(full + st, 2 * TILE_B);
        for (int b = 0; b < 2; ++b) {
          tma2d_g2s(stA + st * TILE_B + b * (CT * 128), tm_a, (U.y + acol) * D + 64 * b, U.z, full + st);
          tma2d_g2s(stC + st * TILE_B + b * (CT * 128), tm_c, U.y * D + 64 * b, U.z, full + st);
        }
        ++k;
      }
    }
    return;
  }
  // ------------------------------------------------------------------------------------------ consumers
  const int g = lane >> 2, t = lane & 3, r0 = 16 * warp;
  int k = 0, xi = -1, cs = -1;
  for (int u = R.x; u < R.y; ++u) {
    const int4 U = units[u];
    if (U.w != cs) {
      if (xi >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(xempty + (xi % XBUF)); }
      ++xi;
      mbar_wait(xfull + (xi % XBUF), (xi / XBUF) & 1);
      cs = U.w;
    }
    const uint16_t* sX = sXb + (xi % XBUF) * X16E;
    const int st = k % CNST;
    mbar_wait(full + st, (k / CNST) & 1);
    const uint8_t* Ab = stA + st * TILE_B;
    uint8_t* Cb = stC + st * TILE_B;
    const bool c16 = U.x > 0;                               // main tile dtype: fp16 (CP row) / bf16 (piece 0, HF)
    uint32_t a[8][4];
    {
      const int lr = r0 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t addr = sa(Ab + swz_off(lr, 16 * kk + (lane >> 4) * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[kk][0]), "=r"(a[kk][1]), "=r"(a[kk][2]), "=r"(a[kk][3]) : "r"(addr));
      }
    }
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const int c = 8 * j + 2 * t;
      uint32_t* c0p = reinterpret_cast<uint32_t*>(Cb + swz_off(r0 + g, c));
      uint32_t* c1p = reinterpret_cast<uint32_t*>(Cb + swz_off(r0 + g + 8, c));
      const float2 f0 = c16 ? unpack_f16(*c0p) : unpack_bf16(*c0p);
      const float2 f1 = c16 ? unpack_f16(*c1p) : unpack_bf16(*c1p);
      float acc[4] = {f0.x, f0.y, f1.x, f1.y};
      const int nb = (8 * j + g) * XB + 2 * t;              // B[k][n] = X[n][k]
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        mma_f16(acc, a[kk], *reinterpret_cast<const uint32_t*>(sX + nb + 16 * kk),
                *reinterpret_cast<const uint32_t*>(sX + nb + 16 * kk + 8));
      *c0p = pack_bf16(acc[0], acc[1]);
      *c1p = pack_bf16(acc[2], acc[3]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      for (int b = 0; b < 2; ++b) tma2d_s2g(tm_s, U.y * D + 64 * b, U.z + r0, Cb + b * (CT * 128) + r0 * 128);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      mbar_arrive(empty + st);
    }
    __syncwarp();
    ++k;
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(160, 1)
cp_correct3h(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c,
             const __grid_constant__ CUtensorMap tm_s, const uint16_t* __restrict__ x16, const int4* __restrict__ units,
             const int2* __restrict__ ranges, int H, int acol) {
  extern __shared__ __align__(1024) uint8_t sm3[];
  corr_units<false>(sm3, &tm_a, &tm_c, &tm_s, x16, units, ranges[blockIdx.x], acol, nullptr);
}

// compose program of one CTA (cp_compose2's body; programs here are sequential: no OP_BARRIER), smem = float [NST * ST + ROWS * XS] + bars
__device__ __forceinline__ void compose_prog(float* smem, uint64_t* full, uint64_t* empty, const CUtensorMap* tmap, float* __restrict__ base,
                                             const int4* P, int max_ops, uint16_t* __restrict__ h16, int* flags) {
  float* sZ = smem + NST * ST;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  if (tx == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4) {                                          // producer
    int k = 0;
    for (int i = 0; i < max_ops; ++i) {
      const int4 op = P[i];
      if (op.x == OP_END) break;
      if (op.x != OP_STEP) continue;
      const int st = k % NST;
      if (lane == 0) {
        if (k >= NST) mbar_wait(empty + st, ((k / NST) - 1) & 1);
        mbar_expect_tx(full + st, D * 512u + (op.z >= 0 ? ROWS * 512u : 0u));
      }
      __syncwarp();
      float* sM = smem + st * ST;
      if (lane < 4) tma2d_g2s(sM + lane * 4096, tmap, 32 * lane, op.y / D, full + st);
      if (op.z >= 0 && lane == 4) bulk_g2s(sM + ST_M, base + op.z, ROWS * 512u, full + st);
      ++k;
    }
    // drain: the last stages' empty arrivals are not waited for (their consumers finish before the CTA's __syncthreads)
    return;
  }
  const int g = lane >> 2, t = lane & 3;
  int k = 0;
  for (int i = 0; i < max_ops; ++i) {
    const int4 op = P[i];
    if (op.x == OP_END) break;
    if (op.x == OP_LOADZ) {
      asm volatile("bar.sync 1, 128;" ::: "memory");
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
      __threadfence();                                      // the slab's stores before the flag (other CTAs' bulk copies read it)
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (tx == 0) atomicAdd(flags + op.y / X16E, 1);
      continue;
    }
    const int st = k % NST;                                 // STEP (cp_compose2 verbatim)
    mbar_wait(full + st, (k / NST) & 1);
    const float* sM = smem + st * ST;
    const float* sB = sM + ST_M;
    constexpr int BS = D;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = pcol(warp, j, 2 * t);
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
    asm volatile("bar.sync 1, 128;" ::: "memory");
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

constexpr int SMEM_CMP_DATA = (NST * ST + ROWS * XS) * 4;
constexpr int SMEM_C3_DATA = 2 * CNST * TILE_B + XBUF * X16E * 2;
constexpr int SMEM_CF_DATA = ((SMEM_CMP_DATA > SMEM_C3_DATA ? SMEM_CMP_DATA : SMEM_C3_DATA) + 1023) / 1024 * 1024;
constexpr int SMEM_CF = SMEM_CF_DATA + 256 + 128;            // + correction mbarriers (<= 96 B at SMEM_C3_DATA <= SMEM_CF_DATA) + compose mbarriers

extern "C" __global__ void __launch_bounds__(160, 1)
cp_corrfuse(const __grid_constant__ CUtensorMap tmap, float* __restrict__ base, const int4* __restrict__ prog, int max_ops, int n_comp,
            int* flags, int n_flags, uint16_t* __restrict__ h16,
            const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_c, const __grid_constant__ CUtensorMap tm_s,
            const int4* __restrict__ units, const int2* __restrict__ ranges, int H, int acol) {
  extern __shared__ __align__(1024) uint8_t smf[];
  uint64_t* cbar = reinterpret_cast<uint64_t*>(smf + SMEM_CF_DATA + 256);   // never reused as data or as a correction barrier
  if ((int)blockIdx.x < n_comp)
    compose_prog(reinterpret_cast<float*>(smf), cbar, cbar + NST, &tmap, base, prog + (size_t)blockIdx.x * max_ops, max_ops, h16, flags);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes of the compose part before TMA reuses the bytes
  __syncthreads();
  // correction: data at offset 0, its mbarriers at SMEM_C3_DATA (inside [0, SMEM_CF_DATA + 256): disjoint from the compose barriers)
  corr_units<true>(smf, &tm_a, &tm_c, &tm_s, h16, units, ranges[blockIdx.x], acol, flags);
  __syncthreads();
  if (threadIdx.x == 0) {                                   // last CTA out resets the flags (done counter = flags[n_flags])
    __threadfence();
    if (atomicAdd(flags + n_flags, 1) == (int)gridDim.x - 1) {
      for (int i = 0; i < n_flags; ++i) flags[i] = 0;
      flags[n_flags] = 0;
      __threadfence();
    }
  }
}

extern "C" __global__ void cp21_info(int* o) { o[0] = SMEM_C3; o[1] = SMEM_CF; o[2] = CNST; o[3] = XBUF; o[4] = NST; o[5] = SPLIT; }
