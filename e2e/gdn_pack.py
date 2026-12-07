"""The GDN plugin's one pre-pass (e2e/vllm_gdn.py, ksc/plan/gdn/GDN_E2E.md section 1): vLLM 0.33's GDN prefill inputs -> kda_b200's
scalar-gate (P44_ SG) inputs.

  g     [T, H] fp32 log-decay, unbounded (vLLM: -exp(A_log) * softplus(a + dt_bias))
        -> z [T, H] bf16 with lb * sigmoid(z) = max(g, lb)            (z = logit(max(g, lb) / lb), lb = -5; E0_GDN.md: inside fla's noise)
  beta  [T, H] fp32 post-sigmoid  -> beta logits [T, H] bf16           (logit(beta) = vLLM's b up to fp32 rounding, then bf16)
  rows t >= T (tail padding to the arm's granule): z = beta logit = -1e4 -> decay 1, beta 0: identity tokens (q / k / v rows are zero)

One launch over Tp * H elements; rows of H contiguous, any token stride on the sources (vLLM's are contiguous).  Captured in the plugin's
CUDA graph (fixed buffers per T), so its cost is the bytes (12 B per token-head) plus one in-graph launch.

gate_ab (GDN L2, the 'ours:l2' / 'ref:l2' modes: vLLM's post-conv prep skipped): the same z / beta logits straight from vLLM's a / b
[T, H] bf16 (any token stride) and A_log / dt_bias [H]: vLLM 0.33 _fused_post_conv_kernel's gate / sigmoid maths, then convert's,
in fp32 in one pass (4 B read + 4 B written per token-head; eager, outside the graph: a / b move per layer).  Bitwise the pooled prep +
convert pair (e2e/vllm_gdn.py selftest checks it against vLLM's own kernel).

  python e2e/gdn_pack.py            self-check on any CUDA GPU (vs a torch reference; pad rows; the gate lb * sigmoid(z) vs max(g, lb);
                                    gate_ab vs convert on the formula's g / beta)"""
import torch
import triton
import triton.language as tl

LB = -5.0
PAD_Z = -1.0e4
EPS = 1.0e-7


@triton.jit
def _convert(G, BT, OZ, OB, sg, sb, T, n, H: tl.constexpr, lb, padz, eps, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    row = i // H
    h = i - row * H
    real = m & (row < T)
    r64 = row.to(tl.int64)
    g = tl.load(G + r64 * sg + h, mask=real, other=0.0).to(tl.float32)
    r = tl.maximum(g, lb) / lb                                   # in [0, 1]
    r = tl.minimum(tl.maximum(r, eps), 1.0 - eps)
    z = tl.log(r / (1.0 - r))
    b = tl.load(BT + r64 * sb + h, mask=real, other=0.5).to(tl.float32)
    b = tl.minimum(tl.maximum(b, eps), 1.0 - eps)
    bl = tl.log(b / (1.0 - b))
    z = tl.where(row < T, z, padz)
    bl = tl.where(row < T, bl, padz)
    tl.store(OZ + i, z.to(tl.bfloat16), mask=m)
    tl.store(OB + i, bl.to(tl.bfloat16), mask=m)


def convert(g, beta, oz, ob, T, lb=LB):
    """g / beta [>= T, H] (or [1, >= T, H]) fp32 (any float dtype), rows contiguous; oz / ob [1, Tp, H] or [Tp, H] bf16 contiguous.
    Rows [0, T) converted, rows [T, Tp) written as identity pads."""
    g2 = g.reshape(-1, g.shape[-1]) if g.dim() == 3 else g
    b2 = beta.reshape(-1, beta.shape[-1]) if beta.dim() == 3 else beta
    H = int(oz.shape[-1])
    Tp = oz.numel() // H
    assert g2.shape[-1] == H and b2.shape[-1] == H and g2.stride(-1) == 1 and b2.stride(-1) == 1
    assert g2.shape[0] >= T and b2.shape[0] >= T and Tp >= T
    assert oz.is_contiguous() and ob.is_contiguous() and oz.dtype == torch.bfloat16 and ob.dtype == torch.bfloat16
    n = Tp * H
    BLOCK = 1024
    _convert[(triton.cdiv(n, BLOCK),)](g2, b2, oz, ob, g2.stride(0), b2.stride(0), int(T), n, H=H, lb=float(lb), padz=PAD_Z,
                                       eps=EPS, BLOCK=BLOCK)


@triton.jit
def _gate_ab(A_, B_, ALOG, DTB, OZ, OB, sa, sb, T, n, H: tl.constexpr, lb, padz, eps, SOFTPLUS_THRESHOLD: tl.constexpr,
             BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    row = i // H
    h = i - row * H
    real = m & (row < T)
    r64 = row.to(tl.int64)
    # vLLM 0.33 _fused_post_conv_kernel (V head + gating branch), op for op: g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
    A_log_val = tl.load(ALOG + h, mask=m, other=0.0).to(tl.float32)
    dt_bias_val = tl.load(DTB + h, mask=m, other=0.0).to(tl.float32)
    a_vals = tl.load(A_ + r64 * sa + h, mask=real, other=0).to(tl.float32)
    b_vals = tl.load(B_ + r64 * sb + h, mask=real, other=0).to(tl.float32)
    x = a_vals + dt_bias_val
    sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
    sp = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
    g = -tl.exp(A_log_val) * sp
    bt = tl.sigmoid(b_vals)
    # ... then _convert's maths on that (g, beta)
    r = tl.maximum(g, lb) / lb
    r = tl.minimum(tl.maximum(r, eps), 1.0 - eps)
    z = tl.log(r / (1.0 - r))
    bt = tl.minimum(tl.maximum(bt, eps), 1.0 - eps)
    bl = tl.log(bt / (1.0 - bt))
    z = tl.where(row < T, z, padz)
    bl = tl.where(row < T, bl, padz)
    tl.store(OZ + i, z.to(tl.bfloat16), mask=m)
    tl.store(OB + i, bl.to(tl.bfloat16), mask=m)


def gate_ab(a, b, A_log, dt_bias, oz, ob, T, lb=LB):
    """a / b [>= T, H] (or [1, >= T, H]) any float dtype, rows contiguous; A_log / dt_bias [H]; oz / ob [1, Tp, H] or [Tp, H] bf16
    contiguous.  Rows [0, T): convert(vLLM's g, vLLM's beta) bitwise; rows [T, Tp): identity pads."""
    a2 = a.reshape(-1, a.shape[-1]) if a.dim() == 3 else a
    b2 = b.reshape(-1, b.shape[-1]) if b.dim() == 3 else b
    H = int(oz.shape[-1])
    Tp = oz.numel() // H
    assert a2.shape[-1] == H and b2.shape[-1] == H and a2.stride(-1) == 1 and b2.stride(-1) == 1
    assert a2.shape[0] >= T and b2.shape[0] >= T and Tp >= T and A_log.numel() == H and dt_bias.numel() == H
    assert oz.is_contiguous() and ob.is_contiguous() and oz.dtype == torch.bfloat16 and ob.dtype == torch.bfloat16
    n = Tp * H
    BLOCK = 1024
    _gate_ab[(triton.cdiv(n, BLOCK),)](a2, b2, A_log, dt_bias, oz, ob, a2.stride(0), b2.stride(0), int(T), n, H=H, lb=float(lb),
                                       padz=PAD_Z, eps=EPS, SOFTPLUS_THRESHOLD=20.0, BLOCK=BLOCK)


def reference(g, beta, T, Tp, lb=LB):
    """(z, beta logits) [Tp, H] bf16, torch"""
    H = g.shape[-1]
    g2, b2 = g.reshape(-1, H)[:T].float(), beta.reshape(-1, H)[:T].float()
    r = (g2.clamp(min=lb) / lb).clamp(EPS, 1 - EPS)
    b = b2.clamp(EPS, 1 - EPS)
    z = torch.full((Tp, H), PAD_Z, device=g.device)
    bl = torch.full((Tp, H), PAD_Z, device=g.device)
    z[:T] = torch.log(r / (1 - r))
    bl[:T] = torch.log(b / (1 - b))
    return z.bfloat16(), bl.bfloat16()


if __name__ == "__main__":
    torch.manual_seed(0)
    ok = True
    for T, Tp, H in ((8192, 8192, 32), (8100, 8128, 32), (2000, 2048, 16), (777, 832, 48), (64, 64, 8)):
        # vLLM-like inputs: g = -exp(A) * softplus(a + dt) (a few below lb), beta = sigmoid(b), b bf16
        a = (torch.randn(T, H, device="cuda") * 2).bfloat16()
        b = (torch.randn(T, H, device="cuda") * 4).bfloat16()
        A = torch.log(torch.empty(H, device="cuda").uniform_(0.5, 16))
        dt = torch.empty(H, device="cuda").uniform_(-4, 1)
        g = -A.exp() * torch.nn.functional.softplus(a.float() + dt)
        beta = torch.sigmoid(b.float())
        gp = torch.zeros(Tp, H, device="cuda")                    # pool-like [Tp, H] buffers, rows >= T stale
        bp = torch.zeros(Tp, H, device="cuda")
        gp[:T], bp[:T] = g, beta
        gp[T:], bp[T:] = 123.0, 0.7
        oz = torch.empty(1, Tp, H, dtype=torch.bfloat16, device="cuda")
        ob = torch.empty(1, Tp, H, dtype=torch.bfloat16, device="cuda")
        convert(gp, bp, oz, ob, T)
        zr, blr = reference(gp, bp, T, Tp)
        ez = (oz[0].float() - zr.float()).abs().max().item()
        eb = (ob[0].float() - blr.float()).abs().max().item()
        gate = LB * torch.sigmoid(oz[0, :T].float())
        egate = (gate - g.clamp(min=LB)).abs().max().item()           # bf16 z: <= ~1e-2 in log-decay (E0's LBM)
        beta_back = torch.sigmoid(ob[0, :T].float())
        ebeta = (beta_back - beta).abs().max().item()
        eb_exact = (ob[0, :T] == b).float().mean().item()            # logit(sigmoid(b)) back to b's bf16
        pads = bool((oz[0, T:] == PAD_Z).all() and (ob[0, T:] == PAD_Z).all())
        print(f"GDN_PACK T{T} Tp{Tp} H{H}: |z - ref| {ez:.3g}  |bl - ref| {eb:.3g}  max |lb sig(z) - max(g, lb)| {egate:.3g}  "
              f"max |sig(bl) - beta| {ebeta:.3g}  bl == b {100 * eb_exact:.2f} %  pads {pads}")
        ok &= ez <= 0.0625 and eb <= 0.0625 and egate <= 2e-2 and ebeta <= 4e-3 and pads and eb_exact >= 0.98
    # gate_ab (L2) vs convert on the torch formula's g / beta: equal up to fp32 rounding of softplus / sigmoid (bf16 z / bl differ only at
    # rounding boundaries; near the clamp, r -> 1 - eps, z = logit(r) is ill-conditioned, so the gate lb * sigmoid(z) is compared there);
    # the bitwise check against vLLM's own prep kernel is e2e/vllm_gdn.py selftest.  a / b: column slices of one [T, 2 H] tensor (vLLM's
    # ba projection layout: a token stride != H)
    for T, Tp, H in ((8192, 8192, 32), (2000, 2048, 16)):
        ba = (torch.randn(T, 2 * H, device="cuda") * 3).bfloat16()
        b, a = ba[:, :H], ba[:, H:]
        A = torch.log(torch.empty(H, device="cuda").uniform_(0.5, 16))
        dt = torch.empty(H, device="cuda").uniform_(-4, 1)
        g = -A.exp() * torch.nn.functional.softplus(a.float() + dt)
        beta = torch.sigmoid(b.float())
        oz, ob, oz2, ob2 = (torch.empty(1, Tp, H, dtype=torch.bfloat16, device="cuda") for _ in range(4))
        convert(g, beta, oz, ob, T)
        gate_ab(a, b, A, dt, oz2, ob2, T)
        same_z = (oz == oz2).float().mean().item()
        same_b = (ob == ob2).float().mean().item()
        dgate = (LB * torch.sigmoid(oz[0, :T].float()) - LB * torch.sigmoid(oz2[0, :T].float())).abs().max().item()
        db = (ob.float() - ob2.float()).abs().max().item()
        pads = bool((oz2[0, T:] == PAD_Z).all() and (ob2[0, T:] == PAD_Z).all())
        print(f"GDN_PACK gate_ab T{T} Tp{Tp} H{H}: == convert(formula) z {100 * same_z:.3f} %  bl {100 * same_b:.3f} %  "
              f"max |lb sig(z) diff| {dgate:.3g}  max |dbl| {db:.3g}  pads {pads}")
        ok &= same_z >= 0.999 and same_b >= 0.999 and dgate <= 1e-2 and db <= 0.13 and pads
    print("GDN_PACK_OK" if ok else "GDN_PACK_FAIL")
    raise SystemExit(0 if ok else 1)
