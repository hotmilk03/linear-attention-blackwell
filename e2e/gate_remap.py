"""Run a softplus-gate model (Kimi-Linear-48B, AFM-KDA) on a bounded-gate kernel.

The model's gate is  g = -exp(A_log) * softplus(g_raw + dt_bias)  (unbounded below).  A bounded kernel computes
lb * sigmoid(exp(A_log') * (z + dt_bias')).  With A_log' = 0 and dt_bias' = 0 it computes lb * sigmoid(z), so feeding
    z = bf16( logit( clamp(g, lb) / lb ) )
gives the model's gate clamped at lb (up to the bf16 rounding of z).  The E0 study (Kimi-Linear-48B, PG-19, 4K / 16K) measured
what this does to the model: the clamp at lb = -5 plus the bf16 z (arm LBM@-5) has KL vs the exact model inside the run-to-run
noise floor (see e2e/README.md).

remap(g_raw, A_log, dt_bias) -> z (bf16, same shape): one fused elementwise pass (Triton), the cost a serving stack pays in place of
its own gate pass (fla's fused_kda_gate)."""
import torch
import triton
import triton.language as tl

LB = -5.0


@triton.jit
def _remap(G, A, DT, Z, n, HK: tl.constexpr, K: tl.constexpr, lb, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    col = i % HK
    h = col // K
    x = tl.load(G + i, mask=m, other=0.0).to(tl.float32) + tl.load(DT + col, mask=m, other=0.0)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = -tl.exp(tl.load(A + h, mask=m, other=0.0)) * sp
    r = tl.maximum(g, lb) / lb                              # in [0, 1]
    r = tl.minimum(tl.maximum(r, 1e-7), 1.0 - 1e-7)
    z = tl.log(r / (1.0 - r))
    tl.store(Z + i, z.to(tl.bfloat16), mask=m)


def remap(g_raw, A_log, dt_bias, out=None, lb=LB):
    H, K = g_raw.shape[-2], g_raw.shape[-1]
    z = out if out is not None else torch.empty_like(g_raw)
    n = g_raw.numel()
    BLOCK = 1024
    _remap[(triton.cdiv(n, BLOCK),)](g_raw, A_log.reshape(-1).float().contiguous(), dt_bias.reshape(-1).float().contiguous(), z, n,
                                     HK=H * K, K=K, lb=float(lb), BLOCK=BLOCK)
    return z


def reference(g_raw, A_log, dt_bias, lb=LB):
    H, K = g_raw.shape[-2], g_raw.shape[-1]
    g = -A_log.reshape(H, 1).float().exp() * torch.nn.functional.softplus(g_raw.float() + dt_bias.reshape(H, K).float())
    r = (g.clamp(min=lb) / lb).clamp(1e-7, 1 - 1e-7)
    return torch.log(r / (1 - r)).to(torch.bfloat16)


if __name__ == "__main__":                                  # self-check on any CUDA GPU
    torch.manual_seed(0)
    T, H, K = 4096, 8, 128
    g = (torch.randn(1, T, H, K, device="cuda") * 3).bfloat16()
    A = torch.log(torch.empty(H, device="cuda").uniform_(1, 16))
    dt = torch.empty(H * K, device="cuda").uniform_(-4, 1)
    z, zr = remap(g, A, dt), reference(g, A, dt)
    d = (z.float() - zr.float()).abs()
    ulps = (d / (zr.float().abs() * 2.0 ** -7).clamp_min(2.0 ** -133)).max().item()   # in bf16 ulps of the reference
    back = LB * torch.sigmoid(z.float())
    ex = (-A.view(H, 1).exp() * torch.nn.functional.softplus(g.float() + dt.view(H, K))).clamp(min=LB)
    eg = (back - ex).abs().max().item()
    er = (back - LB * torch.sigmoid(zr.float())).abs().max().item()
    print(f"GATE_REMAP max |z - ref| {d.max().item():.3e} (max {ulps:.2f} bf16 ulp of ref); max |gate(z) - gate(ref)| {er:.3e}; "
          f"max |gate(z) - clamp(gate)| {eg:.3e}")
    assert er <= 1e-2, er             # Triton vs torch: equal up to fp32 math order + one bf16 rounding of z, seen in log-decay
    assert eg <= 1e-2, eg             # the bf16 z costs <= 1e-2 in log-decay (E0: LBM@-5 within the noise floor)
