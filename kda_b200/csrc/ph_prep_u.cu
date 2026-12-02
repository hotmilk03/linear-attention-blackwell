// pu0 (srv/DESIGN.md section 20.51): ph_prep for PH-map with UNEQUAL pieces (PHU) -- beta_k [Lmax][2HN] in the kernel layout (heads j and
// HN + j = user (row B_p + r, head h), j = h N + p, r < L_p = B_{p+1} - B_p) and the h0 slots init[h N + 0] = h0[h], one launch.
// bases: N + 1 int32 (B_0 = 0 .. B_N = T).  Same arithmetic as srv/u3d/ph_prep.cu with p L replaced by the base table.
#include <stdint.h>
extern "C" __global__ void __launch_bounds__(256)
ph_prep_u(const uint16_t* __restrict__ beta, const float4* __restrict__ h0, uint16_t* __restrict__ bk, float4* __restrict__ init,
          const int* __restrict__ bases, int T, int H, int N, int has_h0) {
    const int HN = H * N, HK = 2 * HN;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long nb = (long long)T * H;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride) {
        const int h = (int)(i % H);
        const int t = (int)(i / H);
        int p = 0;
        while (p + 1 < N && bases[p + 1] <= t) ++p;          // N <= 32: linear search
        const int r = t - bases[p];
        const int j = h * N + p;
        const uint16_t b = beta[i];
        bk[(long long)r * HK + j] = b;
        bk[(long long)r * HK + HN + j] = b;
    }
    if (has_h0) {
        const long long per = 128 * 128 / 4;
        const long long n4 = (long long)H * per;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            const int hh = (int)(i / per);
            init[(long long)(hh * N) * per + (i - (long long)hh * per)] = h0[i];
        }
    }
}
