// cp2 CP-LB back end (srv/DESIGN.md section 18): the correction + compose launch rebuilt for bandwidth.
//   cp2_correct: persistent grid (<= 2 CTAs / SM, 128 threads), every CTA a CONTIGUOUS range of 64-row tiles (head-major: one X_s staging per
//   head change), Phi / o(0) tiles double-buffered with cp.async (the next tile streams while the current one computes), the X_s fp16 image
//   staged once per head, o written back from shared memory with 16-B stores; the compose slabs (8 rows of X_end per slab, X_tr staged in
//   shared memory: no dependent global loads) are part of the same static weighted partition (a slab ~ one tile), done after the tiles.
//   Numerics = cp1_correct's: A = fp16(Phi) (exact from bf16), B = fp16(X_s), mma.sync m16n8k16 f32 in the same k / n order,
//   o = bf16(f32(o(0)) + acc) (bit-identical to cp1); X_end = X_s X_tr + X_b1 in split fp16 (not bitwise vs cp1's fp32 fmaf; ~1e-6).
//   cp2_stream: the bandwidth roof of the same traffic (o = o + Phi, elementwise; 768 B / token-head) -- measurement only.
//   cp2_empty: launch / graph-node floor -- measurement only.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define D 128
#define TR 64                 // tile rows
#define LDB (D + 8)           // padded X_s row (16-bit elements)
#define NT 128                // threads

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* sdst, const void* gsrc, bool valid) {
    uint32_t s = (uint32_t)__cvta_generic_to_shared(sdst);
    int n = valid ? 16 : 0;      // src-size 0: zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gsrc), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint32_t bf2h(uint32_t x) {          // bf16x2 bits -> half2 bits (exact in the normal range)
    __nv_bfloat162 b = *reinterpret_cast<__nv_bfloat162*>(&x);
    float2 f = __bfloat1622float2(b);
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<uint32_t*>(&h);
}

// a / o tiles: unpadded 128-element rows, 16-B chunks XOR-swizzled by (row & 7) (ldmatrix rows conflict-free; 98 KB total fits the
// 99 KB opt-in of sm_89 / sm_120 test GPUs, so the SAME code runs there)
__device__ __forceinline__ int swz(int r, int kc) { return r * D + ((kc ^ (r & 7)) << 3); }
struct Smem {
    __half xs[D * LDB];                  // fp16 X_s[v][k] (padded rows)
    __nv_bfloat16 a[2][TR * D];          // Phi tiles (raw bf16, swizzled)
    __nv_bfloat16 o[2][TR * D];          // o(0) tiles (raw bf16, swizzled), then the result
};

// part: int32 [n_cta + 1] tile starts (host weighted partition); n_slab = 8 H compose slabs (16 rows each) when do_state
extern "C" __global__ void __launch_bounds__(NT, 2)
cp2_correct(__nv_bfloat16* __restrict__ out, const float* __restrict__ fin3, float* __restrict__ st_out, const int* __restrict__ part,
            int H, int r0, int p0, int nrows, int ntpr, int n_slab) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& S = *reinterpret_cast<Smem*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = blockIdx.x, P = gridDim.x;
    const size_t HD = (size_t)H * D;
    const int ts = part[c], te = part[c + 1];

    auto issue = [&](int t, int buf) {
        const int h = t / ntpr, rt = t - h * ntpr, row0 = rt * TR;
#pragma unroll
        for (int i = 0; i < (TR * D / 8) / NT; ++i) {             // 8 x 16 B per thread per array
            const int q = tid + i * NT, r = q >> 4, kc = q & 15, k = kc * 8;
            const bool v = row0 + r < nrows;
            const size_t gr = v ? (size_t)(row0 + r) : 0;
            cp16(&S.a[buf][swz(r, kc)], out + (size_t)(p0 + gr) * HD + (size_t)h * D + k, v);
            cp16(&S.o[buf][swz(r, kc)], out + (size_t)(r0 + gr) * HD + (size_t)h * D + k, v);
        }
        cp_commit();
    };

    int cur_h = -1;
    if (ts < te) issue(ts, 0);
    for (int t = ts, i = 0; t < te; ++t, ++i) {
        const int buf = i & 1;
        __syncthreads();                                           // everyone is done with buf ^ 1 (last iteration's stores)
        if (t + 1 < te) issue(t + 1, buf ^ 1);
        const int h = t / ntpr;
        if (h != cur_h) {                                          // X_s of head h -> fp16 (once per head change)
            const float* xs = fin3 + (size_t)h * D * D;
#pragma unroll 4
            for (int q = tid; q < D * D / 4; q += NT) {
                const int v = (q * 4) / D, k = (q * 4) % D;
                const float4 x = __ldg(reinterpret_cast<const float4*>(xs + (size_t)v * D + k));
                __half2* d = reinterpret_cast<__half2*>(&S.xs[v * LDB + k]);
                d[0] = __floats2half2_rn(x.x, x.y);
                d[1] = __floats2half2_rn(x.z, x.w);
            }
            cur_h = h;
        }
        if (t + 1 < te) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();
        float acc[16][4];
#pragma unroll
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
        const int wr = warp * 16;
        const __nv_bfloat16* A = S.a[buf];
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, A + swz(wr + (lane & 15), ks * 2 + (lane >> 4)));
            a0 = bf2h(a0); a1 = bf2h(a1); a2 = bf2h(a2); a3 = bf2h(a3);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, S.xs + (n * 8 + (lane & 7)) * LDB + ks * 16 + ((lane >> 3) & 1) * 8);
                mma16816(acc[n], a0, a1, a2, a3, b0, b1);
            }
        }
        const int g = lane >> 2, cq = (lane & 3) * 2;
        __nv_bfloat16* O = S.o[buf];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int r = wr + g + hf * 8;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(O + swz(r, n) + cq);
                const float2 o = __bfloat1622float2(*p);
                *p = __floats2bfloat162_rn(o.x + acc[n][hf * 2 + 0], o.y + acc[n][hf * 2 + 1]);
            }
        }
        __syncthreads();
        {
            const int rt = t - h * ntpr, row0 = rt * TR;
#pragma unroll
            for (int j = 0; j < (TR * D / 8) / NT; ++j) {
                const int q = tid + j * NT, r = q >> 4, kc = q & 15, k = kc * 8;
                if (row0 + r < nrows)
                    *reinterpret_cast<uint4*>(out + (size_t)(r0 + row0 + r) * HD + (size_t)h * D + k) =
                        *reinterpret_cast<const uint4*>(&O[swz(r, kc)]);
            }
        }
    }
    // ---- compose slabs s = c, c + P, ... (16 rows of X_end each, n_slab = 8 H): X_end = X_s X_tr + X_b1 on the tensor cores in split fp16:
    //      A = X_s rows = Ah + Al, B = X_tr = Bh + Bl (fp16 hi / lo), acc(f32) += Al Bh + Ah Bl + Ah Bh  (~2^-21 relative; the lo x lo term and
    //      fp16 subnormal lo parts are below fp32's own rounding of a 128-term sum).  X_tr (fp16 hi / lo, 2 x 32 KB) is staged over the tile
    //      buffers; warp w computes columns 32 w .. 32 w + 31 (4 n-tiles) of the slab's 16 rows.
    for (int s = c; s < n_slab; s += P) {
        __syncthreads();
        const int h = s >> 3, v0 = (s & 7) * 16;
        __half* bh = reinterpret_cast<__half*>(&S.a[0][0]);          // [128 k][128 n] swizzled, 32 KB
        __half* bl = reinterpret_cast<__half*>(&S.o[0][0]);          // [128 k][128 n] swizzled, 32 KB
        const float* xt = fin3 + ((size_t)2 * H + h) * D * D;
#pragma unroll 4
        for (int q = tid; q < D * D / 8; q += NT) {                  // 8 floats -> one 16-B chunk of hi and of lo
            const int k = q >> 4, kc = q & 15;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt + (size_t)k * D + kc * 8));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + (size_t)k * D + kc * 8 + 4));
            const float f[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            __align__(16) __half hh[8], hl[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                hh[e] = __float2half_rn(f[e]);
                hl[e] = __float2half_rn(f[e] - __half2float(hh[e]));
            }
            *reinterpret_cast<uint4*>(&bh[swz(k, kc)]) = *reinterpret_cast<const uint4*>(hh);
            *reinterpret_cast<uint4*>(&bl[swz(k, kc)]) = *reinterpret_cast<const uint4*>(hl);
        }
        // A fragments of the 16 rows (fp32 from L2, split in registers): rows v0 + g / v0 + g + 8, k = 16 ks + cq (+1), + 8
        const int g = lane >> 2, cq = (lane & 3) * 2;
        const float* xs = fin3 + (size_t)h * D * D + (size_t)v0 * D;
        uint32_t ah[8][4], al[8][4];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int r = g + (f & 1) * 8, k = ks * 16 + cq + (f >> 1) * 8;
                const float2 x = __ldg(reinterpret_cast<const float2*>(xs + (size_t)r * D + k));
                const __half2 hh = __floats2half2_rn(x.x, x.y);
                const float2 hf = __half22float2(hh);
                const __half2 hl = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
                ah[ks][f] = *reinterpret_cast<const uint32_t*>(&hh);
                al[ks][f] = *reinterpret_cast<const uint32_t*>(&hl);
            }
        }
        __syncthreads();
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int nc = warp * 4 + n;                            // 8-column chunk of the slab's output
                uint32_t b0h, b1h, b0l, b1l;
                // B (k x n, col) from [k][n] storage: ldmatrix .trans; lanes 0-7 rows k 16 ks .. +7, lanes 8-15 rows + 8
                const int kr = ks * 16 + (lane & 15);
                uint32_t a = (uint32_t)__cvta_generic_to_shared(&bh[swz(kr, nc)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0h), "=r"(b1h) : "r"(a));
                a = (uint32_t)__cvta_generic_to_shared(&bl[swz(kr, nc)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0l), "=r"(b1l) : "r"(a));
                mma16816(acc[n], al[ks][0], al[ks][1], al[ks][2], al[ks][3], b0h, b1h);
                mma16816(acc[n], ah[ks][0], ah[ks][1], ah[ks][2], ah[ks][3], b0l, b1l);
                mma16816(acc[n], ah[ks][0], ah[ks][1], ah[ks][2], ah[ks][3], b0h, b1h);
            }
        }
        const float* xb = fin3 + ((size_t)H + h) * D * D;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int r = v0 + g + hf * 8, j = (warp * 4 + n) * 8 + cq;
                const size_t o = ((size_t)h * D + r) * D + j;
                const float2 b = *reinterpret_cast<const float2*>(xb + (size_t)r * D + j);
                *reinterpret_cast<float2*>(st_out + o) = make_float2(acc[n][hf * 2] + b.x, acc[n][hf * 2 + 1] + b.y);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
cp2_stream(__nv_bfloat16* __restrict__ out, int H, int r0, int p0, int nrows) {
    // o[r0 + t] += Phi[p0 + t] elementwise, 16 B per thread-iteration: the same 768 B / token-head traffic, no math (bandwidth roof)
    const size_t HD = (size_t)H * D, n16 = (size_t)nrows * HD / 8;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        const size_t e = i * 8;
        uint4 a = *reinterpret_cast<const uint4*>(out + (size_t)p0 * HD + e);
        uint4 o = *reinterpret_cast<const uint4*>(out + (size_t)r0 * HD + e);
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&a);
#pragma unroll
        for (int q = 0; q < 4; ++q) ob[q] = __hadd2(ob[q], ab[q]);
        *reinterpret_cast<uint4*>(out + (size_t)r0 * HD + e) = o;
    }
}

extern "C" __global__ void cp2_empty(int* o) {
    if (o && blockIdx.x == 0 && threadIdx.x == 0) o[0] = (int)sizeof(Smem);
}
