// U3d (srv/DESIGN.md section 20.28): the PH-map pass's only host-side prep -- beta_k [L][2HN] (the kernel layout: heads j and HN + j =
// user (row p L + r, head h), j = h N + p) and the h0 slots init[h N + 0] = h0[h], in ONE launch (q / k / g / v are read in place by the generator).
#include <stdint.h>
extern "C" __global__ void __launch_bounds__(256)
ph_prep(const uint16_t* __restrict__ beta, const float4* __restrict__ h0, uint16_t* __restrict__ bk, float4* __restrict__ init,
        int T, int H, int N, int has_h0) {
    const int L = T / N, HN = H * N, HK = 2 * HN;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long nb = (long long)T * H;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride) {
        const int h = (int)(i % H);
        const int t = (int)(i / H);
        const int p = t / L, r = t - p * L;
        const int j = h * N + p;
        const uint16_t b = beta[i];
        bk[(long long)r * HK + j] = b;
        bk[(long long)r * HK + HN + j] = b;
    }
    if (has_h0) {
        const long long per = 128 * 128 / 4;
        const long long n4 = (long long)H * per;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            const int h = (int)(i / per);
            init[(long long)(h * N) * per + (i - (long long)h * per)] = h0[i];
        }
    }
}
