"""One fused pass that lays vLLM's KDA inputs out for a kda_b200 call (the plugin's copy into its own buffers, e2e/vllm_kda.py):

  dst row t of the padded layout  <-  src row map[t]   (map[t] = -1: an identity pad token)
    q, k, v : copied (pad: 0)
    gate    : remapped softplus -> z = logit(clamp(g, lb) / lb) (e2e/gate_remap.py), or copied when the gate is already bounded
              (pad: -1e4 -> lb * sigmoid(z) = 0: no decay)
    beta    : copied (pad: 0)
Pad tokens (k = 0, decay 1) leave the state unchanged, so each sequence can be padded at its tail to a multiple of 64 and an unaligned
call reaches the chunk-64 arms (L1).  Sources may be row-strided (vLLM's beta is a column slice); rows of H * 128 / H elements are
contiguous.  Replaces the plugin's remap pass + four copies with one launch (same bytes: read 5 tensors, write 5).

FASTB (KDA_PLUGIN_FASTB=1, default 0; ksc/plan/e2e/SPG.md section 3.1): the gate remap of _pack / _gate_beta / _pack_conv2 with fewer
instructions and the same fp32 bits (z bitwise the old z for every non-NaN g + dt): _exp1p for 1 + exp(x), exp(A_h) once per head row
(_pack / _gate_beta: [heads, D] tiles), libdevice logf without its special-value branches (_logf_pos), div.full -> rcp.approx + FMUL
(_fdiv_in, the in-range path of div.full).  Only x = g + dt = NaN may give another z (no NaN gate in vLLM).  0 = the old kernels."""
import os

import torch
import triton
import triton.language as tl

LB = -5.0
PAD_Z = -1.0e4
FASTB = os.environ.get("KDA_PLUGIN_FASTB", "0") == "1"
ON_FASTB = None      # callable(fb) or None: told the FASTB value of every remapping launch (e2e/vllm_kda.py counts pack_fb0 / pack_fb1)
# KDA_PLUGIN_LEAN=1 (default 0; e2e/vllm_kda.py LEAN, which also sets this flag for its '~ln0' / '~ln1' arm suffix): the packs launch
# through _launch_fast (h2, below); 0 = the plain fn[grid](...) launches.  FAST (on by default) lets a bench switch h2 off inside LEAN.
LEAN = os.environ.get("KDA_PLUGIN_LEAN", "0") == "1" or os.environ.get("KDA_PLUGIN_CPP", "0") == "1"   # KDA_PLUGIN_CPP implies LEAN
FAST = True


# ------------------------------------------------------------------------------------------------------------------- FASTB helpers
# Bitwise argument (gate: tests/fastb_gate.py, all 65 536 bf16 g x an A_log / dt_bias grid, ndiff 0 outside NaN x):
#   _logf_pos  Triton's tl.log on fp32 is libdevice __nv_logf; its PTX (Triton 3.8, sm_100a / sm_120) is: denormal input -> x 2^23 and
#              i = -23 (else i = 0), the range reduction + polynomial below, then two special cases (bits >= 0x7F800000: inf / NaN /
#              negative -> fma(a, inf, inf); a == 0 -> -inf).  For a positive normal finite a only the middle part runs, and with i = 0 its
#              instructions are these, in this order, with these constants -> the same bits.  The remap's two log inputs are
#              1 + 2^t in [1, inf) (inf only where x > 20 takes x instead) and r / (1 - r) in [1e-7, 8.4e6] (r is clamped; max / min
#              drop a NaN), so the dropped branches never decide a kept value; only x = NaN (1 + 2^t = NaN) can change sp.
#   _fdiv_in   Triton's fp32 `/` is div.full.f32.  ptxas lowers it to: |b| > 2^126 -> a, b x 0.25; |b| < 2^-126 -> a, b x 2^24; then
#              MUFU.RCP(b) and FMUL(a, rcp).  For 2^-126 <= |b| <= 2^126 that is rcp.approx.ftz.f32 + mul.rn.f32 exactly.  Divisors:
#              lb (host-checked) and 1 - r in [1.2e-7, 1].
@triton.jit
def _logf_pos(a):
    """libdevice logf (as Triton emits tl.log) on its normal path only: a must be a positive normal finite fp32 (no denormal rescale, no
    inf / NaN / negative / zero cases).  The same instructions, constants and order as __nv_logf's path for such a -> the same bits."""
    return tl.inline_asm_elementwise(
        "{\n"
        ".reg .b32 t, e, m;\n"
        ".reg .f32 fe, i, f, p;\n"
        "add.s32 t, $1, -1059760811;\n"
        "and.b32 e, t, -8388608;\n"
        "sub.s32 m, $1, e;\n"
        "cvt.rn.f32.s32 fe, e;\n"
        "fma.rn.ftz.f32 i, fe, 0f34000000, 0f00000000;\n"
        "add.rn.f32 f, m, 0fBF800000;\n"
        "fma.rn.ftz.f32 p, 0fBE055027, f, 0f3E1039F6;\n"
        "fma.rn.ftz.f32 p, p, f, 0fBDF8CDCC;\n"
        "fma.rn.ftz.f32 p, p, f, 0f3E0F2955;\n"
        "fma.rn.ftz.f32 p, p, f, 0fBE2AD8B9;\n"
        "fma.rn.ftz.f32 p, p, f, 0f3E4CED0B;\n"
        "fma.rn.ftz.f32 p, p, f, 0fBE7FFF22;\n"
        "fma.rn.ftz.f32 p, p, f, 0f3EAAAA78;\n"
        "fma.rn.ftz.f32 p, p, f, 0fBF000000;\n"
        "mul.rn.f32 p, f, p;\n"
        "fma.rn.ftz.f32 p, p, f, f;\n"
        "fma.rn.ftz.f32 $0, i, 0f3F317218, p;\n"
        "}", "=r,r", [a], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rcp(b):
    """MUFU.RCP: the reciprocal inside div.full.f32 (rcp.approx.ftz.f32)"""
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _fdiv_in(a, b):
    """a / b as div.full.f32 computes it when 2^-126 <= |b| <= 2^126: FMUL(a, MUFU.RCP(b)) (mul.rn: never contracted)"""
    return tl.inline_asm_elementwise("{\n.reg .f32 r;\nrcp.approx.ftz.f32 r, $2;\nmul.rn.f32 $0, $1, r;\n}", "=r,r,r", [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _exp1p(t):
    """1 + 2^t with ex2.approx.ftz: bitwise the same as Triton's `1 + exp(x)` (x * log2e, ex2.approx.f32: non-ftz adds a denormal fix-up)
    because a denormal 2^t (t < -126) or a flushed denormal t leaves 1 + 2^t == 1 either way.  t = x * log2e, the same fp32 product
    as Triton's exp lowering (log2e = 0x3FB8AA3B)"""
    e = tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=r,r", [t], dtype=tl.float32, is_pure=True, pack=1)
    return 1 + e


@triton.jit
def _remap_fb(x, nea, lb, rlb):
    """FASTB remap of x = g + dt with nea = -exp(A_h) and rlb = _rcp(lb): z (fp32) bitwise the old
    logit(clamp(max(nea * softplus(x), lb) / lb)) for every non-NaN x"""
    sp = tl.where(x > 20.0, x, _logf_pos(_exp1p(x * 1.4426950216293334961)))
    r = tl.maximum(nea * sp, lb) * rlb
    r = tl.minimum(tl.maximum(r, 1e-7), 1.0 - 1e-7)
    return _logf_pos(_fdiv_in(r, 1.0 - r))


def _fastb(fastb, remap, lb, D=128, BLOCK=None):
    """the FASTB switch of one launch: KDA_PLUGIN_FASTB unless given; only with the remap; div.full's in-range path needs
    2^-126 <= |lb| <= 2^126; the [heads, D] tiles need D a power of 2 dividing BLOCK"""
    fb = FASTB if fastb is None else bool(fastb)
    if fb and remap:
        assert 2.0 ** -126 <= abs(float(lb)) <= 2.0 ** 126, f"FASTB: lb {lb} outside div.full's in-range path"
        fb = BLOCK is None or (D & (D - 1) == 0 and BLOCK % D == 0)
    else:
        fb = False
    if remap and ON_FASTB is not None:
        ON_FASTB(fb)
    return fb


@triton.jit
def _pack(MAP, Q, K, V, G, BT, A, DT, OQ, OK, OV, OZ, OB, sq, sk, sv, sg, sb, HK: tl.constexpr, H: tl.constexpr, HP: tl.constexpr,
          D: tl.constexpr, REMAP: tl.constexpr, lb, padz, BLOCK: tl.constexpr, FASTB: tl.constexpr = False):
    t = tl.program_id(0)
    if FASTB:                                   # [heads, D] tile: exp(A_h) once per head row (FASTB; the same element order)
        hh = tl.program_id(1) * (BLOCK // D) + tl.arange(0, BLOCK // D)
        j = hh[:, None] * D + tl.arange(0, D)[None, :]
    else:
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < HK
    src = tl.load(MAP + t)
    ok = src >= 0
    s = tl.maximum(src, 0).to(tl.int64)
    lm = m & ok
    dst = t.to(tl.int64) * HK + j
    tl.store(OQ + dst, tl.load(Q + s * sq + j, mask=lm, other=0.0), mask=m)
    tl.store(OK + dst, tl.load(K + s * sk + j, mask=lm, other=0.0), mask=m)
    tl.store(OV + dst, tl.load(V + s * sv + j, mask=lm, other=0.0), mask=m)
    x = tl.load(G + s * sg + j, mask=lm, other=0.0).to(tl.float32)
    if FASTB:
        nea = -tl.exp(tl.load(A + hh, mask=hh < H, other=0.0))
        x = _remap_fb(x + tl.load(DT + j, mask=m, other=0.0), nea[:, None], lb, _rcp(lb))
    elif REMAP:
        h = j // D
        x = x + tl.load(DT + j, mask=m, other=0.0)
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        g = -tl.exp(tl.load(A + h, mask=m, other=0.0)) * sp
        r = tl.maximum(g, lb) / lb
        r = tl.minimum(tl.maximum(r, 1e-7), 1.0 - 1e-7)
        x = tl.log(r / (1.0 - r))
    x = tl.where(ok, x, padz)
    tl.store(OZ + dst, x.to(tl.bfloat16), mask=m)
    if tl.program_id(1) == 0:
        hb = tl.arange(0, HP)                                   # HP = next power of 2 of H (tl.arange needs a power of 2)
        b = tl.load(BT + s * sb + hb, mask=ok & (hb < H), other=0.0)
        tl.store(OB + t.to(tl.int64) * H + hb, b, mask=hb < H)


@triton.jit
def _gate_beta(G, BT, A, DT, OZ, OB, sg, sb, HK: tl.constexpr, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, REMAP: tl.constexpr,
               lb, BLOCK: tl.constexpr, FASTB: tl.constexpr = False):
    """_pack without q / k / v and without the pad map (the in-place path, e2e/inplace.py): row t of the gate (remapped as in _pack, the
    same fp32 expression order: z bit-identical to _pack's) and of beta (row-strided source, e.g. vLLM's column slice)"""
    t = tl.program_id(0).to(tl.int64)
    if FASTB:                                   # [heads, D] tile: exp(A_h) once per head row (as _pack)
        hh = tl.program_id(1) * (BLOCK // D) + tl.arange(0, BLOCK // D)
        j = hh[:, None] * D + tl.arange(0, D)[None, :]
    else:
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < HK
    x = tl.load(G + t * sg + j, mask=m, other=0.0).to(tl.float32)
    if FASTB:
        nea = -tl.exp(tl.load(A + hh, mask=hh < H, other=0.0))
        x = _remap_fb(x + tl.load(DT + j, mask=m, other=0.0), nea[:, None], lb, _rcp(lb))
    elif REMAP:
        h = j // D
        x = x + tl.load(DT + j, mask=m, other=0.0)
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        g = -tl.exp(tl.load(A + h, mask=m, other=0.0)) * sp
        r = tl.maximum(g, lb) / lb
        r = tl.minimum(tl.maximum(r, 1e-7), 1.0 - 1e-7)
        x = tl.log(r / (1.0 - r))
    tl.store(OZ + t * HK + j, x.to(tl.bfloat16), mask=m)
    if tl.program_id(1) == 0:
        hb = tl.arange(0, HP)
        b = tl.load(BT + t * sb + hb, mask=hb < H, other=0.0)
        tl.store(OB + t * H + hb, b, mask=hb < H)


def gate_beta(g, beta, A_log, dt_bias, oz, ob, remap=True, lb=LB, fastb=None):
    """g [1, T, H, D] (rows of H * D contiguous, token stride free), beta [1, T, H] (unit head stride, token stride free) -> oz [1, T, H, D]
    bf16 (z = the _pack remap, or a copy of g when remap=False), ob [1, T, H] bf16 contiguous.  One launch; reads 2 tensors, writes 2.
    fastb: FASTB (None = KDA_PLUGIN_FASTB)."""
    T, H, D = g.shape[1], g.shape[2], g.shape[3]
    HK = H * D
    assert g.stride(3) == 1 and g.stride(2) == D, "gate rows of H * D must be contiguous"
    assert beta.stride(2) == 1 and oz.is_contiguous() and ob.is_contiguous()
    assert tuple(oz.shape) == (1, T, H, D) and tuple(ob.shape) == (1, T, H)
    A = A_log.reshape(-1).float().contiguous() if remap else oz       # unused when not remapping
    dt = dt_bias.reshape(-1).float().contiguous() if remap else oz
    BLOCK = 1024
    _gate_beta[(T, triton.cdiv(HK, BLOCK))](g, beta, A, dt, oz, ob, g.stride(1), beta.stride(1), HK=HK, H=H,
                                            HP=triton.next_power_of_2(H), D=D, REMAP=remap, lb=float(lb), BLOCK=BLOCK,
                                            FASTB=_fastb(fastb, remap, lb, D, BLOCK))


# ---------------------------------------------------------------------------------------------------- P: conv + SiLU fused into the pack
# (ksc/plan/e2e/PD_LEVER.md).  vLLM 0.33's prefill runs causal_conv1d_fn (width 4, SiLU, no bias) on the q / k / v column slices of the
# in_proj output, three launches per layer; _pack_conv reads those pre-conv rows instead and does the conv in the pack that already
# reads every row.  Per element the same fp32 expression as vLLM's _causal_conv1d_fwd_kernel (acc = 0; acc += x[t-3] w0; ... acc +=
# x[t] w3; acc / (1 + exp(-acc)); bf16), so the output is bitwise vLLM's.  History of a sequence's first rows: conv_state[slot] rows
# 0..2 when has_initial_state (else 0); the program owning the sequence's first block reads it before it writes the new state
# (vLLM's rule: the last 3 x rows; len < 3: the old state shifted left by len, then x).  Block table: one program per (block of <= BM
# rows of one sequence, BN channels); BLK int32 [nblk, 6] = (dst0, src0, nreal, nrow, sidf, slen):
#   dst0 / src0  first destination / source row;  nreal real rows (the rest of nrow: pad rows -> 0 / padz / 0)
#   sidf         2 * j + first (j = the call's sequence index; SID[j] = vLLM's sequence index when given); -2 = a pad-only block
#   slen         the sequence's real length (first blocks: the new conv state)
# BM >= 4 keeps every look-back of a non-first block inside its own sequence.
BLK_W = 6


@triton.jit
def _nrow(X, sx, src0, kk, c, msk, h1, h2):
    """one row of a sequence's new conv state: x[src0 + kk] if kk >= 0, else the old row 3 + kk (kk in {-2, -1}; h* = 0 when the
    sequence has no initial state) -- vLLM's shift rule for lengths < 3"""
    xr = tl.load(X + (src0 + kk) * sx + c, mask=msk & (kk >= 0), other=0.0)
    return tl.where(kk >= 0, xr, tl.where(kk == -2, h1, h2))


@triton.jit
def _conv_row(c0, c1, c2, x, w0, w1, w2, w3, rr, os_, OSC: tl.constexpr):
    """vLLM's per-token conv + SiLU (the same fp32 expression and order); pad rows (rr False) -> 0; OSC: x os_ after the bf16 rounding
    (the plugin's CHECK scale, a power of 2: exact)"""
    acc = tl.zeros(c0.shape, dtype=tl.float32)
    acc += c0 * w0
    acc += c1 * w1
    acc += c2 * w2
    acc += x * w3
    acc = acc / (1 + tl.exp(-acc))
    if OSC:
        acc = acc.to(tl.bfloat16).to(tl.float32) * os_
    return tl.where(rr, acc, 0.0).to(tl.bfloat16)


@triton.jit
def _pack_conv(BLK, SID, XQ, XK, XV, WQ, WK, WV, CQ, CK, CV, CIDX, HINIT, G, BT, A, DT, OQ, OK, OV, OZ, OB,
               sxq, sxk, sxv, swd, sww, ssq, ssd, sst, sg, sb, os_, lb, padz,
               HK: tl.constexpr, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               HAS_SID: tl.constexpr, GB: tl.constexpr, REMAP: tl.constexpr, WSTATE: tl.constexpr, ROWS: tl.constexpr,
               OSC: tl.constexpr):
    cb = tl.program_id(1)
    c = cb * BN + tl.arange(0, BN)
    m = c < HK
    bp = BLK + tl.program_id(0) * 6
    dst0 = tl.load(bp).to(tl.int64)
    src0 = tl.load(bp + 1).to(tl.int64)
    nreal = tl.load(bp + 2)
    nrow = tl.load(bp + 3)
    sidf = tl.load(bp + 4)
    slen = tl.load(bp + 5)
    real = nreal > 0
    first = real & ((sidf & 1) == 1)
    later = real & ((sidf & 1) == 0)
    j = tl.maximum(sidf >> 1, 0)
    if HAS_SID:
        b = tl.load(SID + j, mask=real, other=0)
    else:
        b = j
    slot = tl.load(CIDX + b, mask=first, other=0).to(tl.int64)
    stv = first & (slot > 0)                    # vLLM skips the null block (0); a prefill sequence never has PAD (-1)
    hin = tl.load(HINIT + b, mask=stv, other=0).to(tl.int1)
    ldst = stv & hin
    sbase = slot * ssq + c * ssd
    mh = m & ldst
    ml = m & later
    hq0 = tl.where(first, tl.load(CQ + sbase, mask=mh, other=0.0), tl.load(XQ + (src0 - 3) * sxq + c, mask=ml, other=0.0))
    hq1 = tl.where(first, tl.load(CQ + sbase + sst, mask=mh, other=0.0), tl.load(XQ + (src0 - 2) * sxq + c, mask=ml, other=0.0))
    hq2 = tl.where(first, tl.load(CQ + sbase + 2 * sst, mask=mh, other=0.0), tl.load(XQ + (src0 - 1) * sxq + c, mask=ml, other=0.0))
    hk0 = tl.where(first, tl.load(CK + sbase, mask=mh, other=0.0), tl.load(XK + (src0 - 3) * sxk + c, mask=ml, other=0.0))
    hk1 = tl.where(first, tl.load(CK + sbase + sst, mask=mh, other=0.0), tl.load(XK + (src0 - 2) * sxk + c, mask=ml, other=0.0))
    hk2 = tl.where(first, tl.load(CK + sbase + 2 * sst, mask=mh, other=0.0), tl.load(XK + (src0 - 1) * sxk + c, mask=ml, other=0.0))
    hv0 = tl.where(first, tl.load(CV + sbase, mask=mh, other=0.0), tl.load(XV + (src0 - 3) * sxv + c, mask=ml, other=0.0))
    hv1 = tl.where(first, tl.load(CV + sbase + sst, mask=mh, other=0.0), tl.load(XV + (src0 - 2) * sxv + c, mask=ml, other=0.0))
    hv2 = tl.where(first, tl.load(CV + sbase + 2 * sst, mask=mh, other=0.0), tl.load(XV + (src0 - 1) * sxv + c, mask=ml, other=0.0))
    if WSTATE:                                  # the new conv state of this block's sequence (first blocks only), after every read of
        ms = m & stv                            # the old one (same thread, + a CTA barrier as vLLM's kernel)
        nq0 = _nrow(XQ, sxq, src0, slen - 3, c, ms, hq1, hq2)
        nq1 = _nrow(XQ, sxq, src0, slen - 2, c, ms, hq1, hq2)
        nq2 = _nrow(XQ, sxq, src0, slen - 1, c, ms, hq1, hq2)
        nk0 = _nrow(XK, sxk, src0, slen - 3, c, ms, hk1, hk2)
        nk1 = _nrow(XK, sxk, src0, slen - 2, c, ms, hk1, hk2)
        nk2 = _nrow(XK, sxk, src0, slen - 1, c, ms, hk1, hk2)
        nv0 = _nrow(XV, sxv, src0, slen - 3, c, ms, hv1, hv2)
        nv1 = _nrow(XV, sxv, src0, slen - 2, c, ms, hv1, hv2)
        nv2 = _nrow(XV, sxv, src0, slen - 1, c, ms, hv1, hv2)
        tl.debug_barrier()
        tl.store(CQ + sbase, nq0, mask=ms)
        tl.store(CQ + sbase + sst, nq1, mask=ms)
        tl.store(CQ + sbase + 2 * sst, nq2, mask=ms)
        tl.store(CK + sbase, nk0, mask=ms)
        tl.store(CK + sbase + sst, nk1, mask=ms)
        tl.store(CK + sbase + 2 * sst, nk2, mask=ms)
        tl.store(CV + sbase, nv0, mask=ms)
        tl.store(CV + sbase + sst, nv1, mask=ms)
        tl.store(CV + sbase + 2 * sst, nv2, mask=ms)
    if ROWS:                                    # ROWS False: the state-only launch (a fresh call's deferred write)
        wq0 = tl.load(WQ + c * swd, mask=m, other=0.0)
        wq1 = tl.load(WQ + c * swd + sww, mask=m, other=0.0)
        wq2 = tl.load(WQ + c * swd + 2 * sww, mask=m, other=0.0)
        wq3 = tl.load(WQ + c * swd + 3 * sww, mask=m, other=0.0)
        wk0 = tl.load(WK + c * swd, mask=m, other=0.0)
        wk1 = tl.load(WK + c * swd + sww, mask=m, other=0.0)
        wk2 = tl.load(WK + c * swd + 2 * sww, mask=m, other=0.0)
        wk3 = tl.load(WK + c * swd + 3 * sww, mask=m, other=0.0)
        wv0 = tl.load(WV + c * swd, mask=m, other=0.0)
        wv1 = tl.load(WV + c * swd + sww, mask=m, other=0.0)
        wv2 = tl.load(WV + c * swd + 2 * sww, mask=m, other=0.0)
        wv3 = tl.load(WV + c * swd + 3 * sww, mask=m, other=0.0)
        if GB:
            if REMAP:                           # the _pack remap's per-column constants (the same values: exp(A) is exact per call)
                dtc = tl.load(DT + c, mask=m, other=0.0)
                nea = -tl.exp(tl.load(A + c // D, mask=m, other=0.0))
            hb = tl.arange(0, HP)
        for i in tl.static_range(BM):
            rr = i < nreal
            wr = m & (i < nrow)
            xq = tl.load(XQ + (src0 + i) * sxq + c, mask=m & rr, other=0.0)
            xk = tl.load(XK + (src0 + i) * sxk + c, mask=m & rr, other=0.0)
            xv = tl.load(XV + (src0 + i) * sxv + c, mask=m & rr, other=0.0)
            orow = (dst0 + i) * HK + c
            tl.store(OQ + orow, _conv_row(hq0, hq1, hq2, xq, wq0, wq1, wq2, wq3, rr, os_, OSC), mask=wr)
            tl.store(OK + orow, _conv_row(hk0, hk1, hk2, xk, wk0, wk1, wk2, wk3, rr, os_, OSC), mask=wr)
            tl.store(OV + orow, _conv_row(hv0, hv1, hv2, xv, wv0, wv1, wv2, wv3, rr, os_, OSC), mask=wr)
            hq0, hq1, hq2 = hq1, hq2, xq
            hk0, hk1, hk2 = hk1, hk2, xk
            hv0, hv1, hv2 = hv1, hv2, xv
            if GB:                              # gate + beta of the row: _pack's expressions (z bitwise _pack's)
                x = tl.load(G + (src0 + i) * sg + c, mask=m & rr, other=0.0).to(tl.float32)
                if REMAP:
                    x = x + dtc
                    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
                    g = nea * sp
                    r = tl.maximum(g, lb) / lb
                    r = tl.minimum(tl.maximum(r, 1e-7), 1.0 - 1e-7)
                    x = tl.log(r / (1.0 - r))
                x = tl.where(rr, x, padz)
                tl.store(OZ + orow, x.to(tl.bfloat16), mask=wr)
                if cb == 0:
                    bv = tl.load(BT + (src0 + i) * sb + hb, mask=rr & (hb < H), other=0.0)
                    tl.store(OB + (dst0 + i) * H + hb, bv, mask=(i < nrow) & (hb < H))


@triton.jit
def _silu_row(c0, c1, c2, x, w0, w1, w2, w3, rr, os_, OSC: tl.constexpr):
    """_conv_row on fp32 history (c0..c2, x already fp32: the same products as bf16 * fp32 in vLLM's kernel) with 1 + exp(-acc) from
    _exp1p (bitwise).  (A fast SiLU, acc * rcp.approx(1 + exp(-acc)), was gated and dropped: no issue slot saved once exp is ftz, and
    it flushes outputs where acc < -87.3 -- PD_LEVER.md section 8.)"""
    acc = tl.zeros(c0.shape, dtype=tl.float32)
    acc += c0 * w0
    acc += c1 * w1
    acc += c2 * w2
    acc += x * w3
    acc = acc / _exp1p(acc * -1.4426950216293334961)
    if OSC:
        acc = acc.to(tl.bfloat16).to(tl.float32) * os_
    return tl.where(rr, acc, 0.0).to(tl.bfloat16)


@triton.jit
def _pack_conv2(BLK, SID, XQ, XK, XV, WQ, WK, WV, CQ, CK, CV, CIDX, HINIT, G, BT, A, DT, OQ, OK, OV, OZ, OB,
                sxq, sxk, sxv, swd, sww, ssq, ssd, sst, sg, sb, os_, lb, padz,
                HK: tl.constexpr, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                U: tl.constexpr, HAS_SID: tl.constexpr, GB: tl.constexpr, REMAP: tl.constexpr, WSTATE: tl.constexpr,
                ROWS: tl.constexpr, OSC: tl.constexpr, FASTB: tl.constexpr = False):
    """_pack_conv split by role (grid axis 2): roles 0 / 1 / 2 = the conv of q / k / v (one tensor's history, weights and conv state per
    program), role 3 = the gate remap + beta (GB).  Rows run in a loop of U-row steps (registers stay low: occupancy), BN channels per
    program (contiguous per thread: vector loads).  Per element the same expressions as _pack_conv / vLLM (bitwise)."""
    cb = tl.program_id(1)
    role = tl.program_id(2)
    c = cb * BN + tl.arange(0, BN)
    m = c < HK
    bp = BLK + tl.program_id(0) * 6
    dst0 = tl.load(bp).to(tl.int64)
    src0 = tl.load(bp + 1).to(tl.int64)
    nreal = tl.load(bp + 2)
    nrow = tl.load(bp + 3)
    sidf = tl.load(bp + 4)
    slen = tl.load(bp + 5)
    if role < 3:
        if role == 0:
            X = XQ
            W = WQ
            C = CQ
            O = OQ
            sx = sxq
        elif role == 1:
            X = XK
            W = WK
            C = CK
            O = OK
            sx = sxk
        else:
            X = XV
            W = WV
            C = CV
            O = OV
            sx = sxv
        real = nreal > 0
        first = real & ((sidf & 1) == 1)
        later = real & ((sidf & 1) == 0)
        j = tl.maximum(sidf >> 1, 0)
        if HAS_SID:
            b = tl.load(SID + j, mask=real, other=0)
        else:
            b = j
        slot = tl.load(CIDX + b, mask=first, other=0).to(tl.int64)
        stv = first & (slot > 0)
        hin = tl.load(HINIT + b, mask=stv, other=0).to(tl.int1)
        sbase = slot * ssq + c * ssd
        mh = m & stv & hin
        ml = m & later
        h0 = tl.where(first, tl.load(C + sbase, mask=mh, other=0.0), tl.load(X + (src0 - 3) * sx + c, mask=ml, other=0.0))
        h1 = tl.where(first, tl.load(C + sbase + sst, mask=mh, other=0.0), tl.load(X + (src0 - 2) * sx + c, mask=ml, other=0.0))
        h2 = tl.where(first, tl.load(C + sbase + 2 * sst, mask=mh, other=0.0), tl.load(X + (src0 - 1) * sx + c, mask=ml, other=0.0))
        if WSTATE:
            ms = m & stv
            n0 = _nrow(X, sx, src0, slen - 3, c, ms, h1, h2)
            n1 = _nrow(X, sx, src0, slen - 2, c, ms, h1, h2)
            n2 = _nrow(X, sx, src0, slen - 1, c, ms, h1, h2)
            tl.debug_barrier()
            tl.store(C + sbase, n0, mask=ms)
            tl.store(C + sbase + sst, n1, mask=ms)
            tl.store(C + sbase + 2 * sst, n2, mask=ms)
        if ROWS:
            w0 = tl.load(W + c * swd, mask=m, other=0.0)
            w1 = tl.load(W + c * swd + sww, mask=m, other=0.0)
            w2 = tl.load(W + c * swd + 2 * sww, mask=m, other=0.0)
            w3 = tl.load(W + c * swd + 3 * sww, mask=m, other=0.0)
            xp = X + src0 * sx + c
            op = O + dst0 * HK + c
            f0 = h0.to(tl.float32)                  # fp32 history (exact): no bf16 unpack per row
            f1 = h1.to(tl.float32)
            f2 = h2.to(tl.float32)
            for r0 in range(0, nrow, U):
                for u in tl.static_range(U):
                    i = r0 + u
                    rr = i < nreal
                    x = tl.load(xp + i * sx, mask=m & rr, other=0.0).to(tl.float32)
                    tl.store(op + i * HK, _silu_row(f0, f1, f2, x, w0, w1, w2, w3, rr, os_, OSC), mask=m & (i < nrow))
                    f0, f1, f2 = f1, f2, x
    else:
        if GB:
            if ROWS:
                if REMAP:
                    dtc = tl.load(DT + c, mask=m, other=0.0)
                    nea = -tl.exp(tl.load(A + c // D, mask=m, other=0.0))
                    if FASTB:
                        rlb = _rcp(lb)
                hb = tl.arange(0, HP)
                gp = G + src0 * sg + c
                zp = OZ + dst0 * HK + c
                for r0 in range(0, nrow, U):
                    for u in tl.static_range(U):
                        i = r0 + u
                        rr = i < nreal
                        x = tl.load(gp + i * sg, mask=m & rr, other=0.0).to(tl.float32)
                        if FASTB:                   # the FASTB remap (bitwise the branch below for every non-NaN x)
                            x = _remap_fb(x + dtc, nea, lb, rlb)
                        elif REMAP:                 # _pack's remap; 1 + exp(x) via _exp1p (bitwise, see there)
                            x = x + dtc
                            sp = tl.where(x > 20.0, x, tl.log(_exp1p(x * 1.4426950216293334961)))
                            g = nea * sp
                            r = tl.maximum(g, lb) / lb
                            r = tl.minimum(tl.maximum(r, 1e-7), 1.0 - 1e-7)
                            x = tl.log(r / (1.0 - r))
                        x = tl.where(rr, x, padz)
                        tl.store(zp + i * HK, x.to(tl.bfloat16), mask=m & (i < nrow))
                        if cb == 0:
                            bv = tl.load(BT + (src0 + i) * sb + hb, mask=rr & (hb < H), other=0.0)
                            tl.store(OB + (dst0 + i) * H + hb, bv, mask=(i < nrow) & (hb < H))


def conv_blocks(lens, plens, BM, src_starts=None, dst_starts=None):
    """the _pack_conv block table (numpy int32 [nblk, 6]) of sequences `lens` laid out at `plens` rows each (plens >= lens; the extra
    rows are pad rows).  Default starts: back to back (cumulative) in the source and in the destination."""
    import numpy as np
    assert BM >= 4, "BM >= 4: a non-first block's 3-row look-back must stay in its sequence"
    rows = []
    so = po = 0
    for j, (n, pn) in enumerate(zip(lens, plens)):
        n, pn = int(n), int(pn)
        assert pn >= n
        s0 = so if src_starts is None else int(src_starts[j])
        d0 = po if dst_starts is None else int(dst_starts[j])
        nb = -(-pn // BM)
        if nb:
            i0 = np.arange(nb, dtype=np.int64) * BM
            nrow = np.minimum(BM, pn - i0)
            nreal = np.clip(n - i0, 0, nrow)
            sidf = np.where(nreal > 0, 2 * j + (i0 == 0), -2)
            rows.append(np.stack([d0 + i0, s0 + i0, nreal, nrow, sidf, np.full(nb, n)], 1))
        so, po = so + n, po + pn
    if not rows:
        return np.zeros((0, BLK_W), dtype=np.int32)
    b = np.concatenate(rows, 0)
    assert b.max() < 2 ** 31
    return b.astype(np.int32)


def to_dev(a, dev):
    """a host array on the device from pinned memory, without a stream sync"""
    t = torch.from_numpy(a)
    return t.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else t.to(dev)


PD_CFG = (16, 512, 4, 2)       # _pack_conv2 (BM, BN, num_warps, U); 3 values = the old _pack_conv (BM, BN, num_warps).  The plugin
#                                passes KDA_PLUGIN_PD_CFG


def pack_conv(blk, q, k, v, g, beta, A_log, dt_bias, out, conv, remap=True, lb=LB, cfg=None, wstate=True, rows=True, fastb=None):
    """P: conv + SiLU of the pre-conv q / k / v rows into out (+ the _pack gate remap / beta when out has 5 tensors), by block table blk
    (conv_blocks, on the device).  q / k / v [1, T, H, D] (rows of H * D contiguous, any token stride: vLLM's in_proj column slices);
    conv = dict(w=(wq, wk, wv) [H*D, 4] fp32, cs=(cq, ck, cv) [slots, H*D, >= 3] bf16 views (vLLM's transposed conv-state views),
    cidx int32 [B] (vLLM's cache indices), hinit bool [B], sid int32 [nseq] or None (block sequence j -> vLLM's sequence SID[j]),
    os None or a power-of-2 scale of the conv outputs).  out = (oq, ok, ov[, oz, ob]) contiguous.  wstate: write the new conv
    states (first blocks); rows False: only that (the state-only launch).  cfg (BM, BN, warps, U): _pack_conv2 (role split, default);
    (BM, BN, warps): the first _pack_conv (no FASTB).  fastb: FASTB of _pack_conv2's gate role (None = KDA_PLUGIN_FASTB)."""
    if LEAN and len(tuple(cfg or PD_CFG)) == 4:
        return _pack_conv_lean(blk, q, k, v, g, beta, A_log, dt_bias, out, conv, remap, lb, tuple(cfg or PD_CFG), wstate, rows, fastb)
    H, D = q.shape[2], q.shape[3]
    HK = H * D
    cfg = tuple(cfg or PD_CFG)
    BM, BN, W = cfg[:3]
    gb = len(out) == 5
    oq, ok_, ov = out[:3]
    oz, ob = (out[3], out[4]) if gb else (oq, oq)
    for x in (q, k, v) + ((g,) if gb else ()):
        assert x.stride(3) == 1 and x.stride(2) == D, "rows of H * D must be contiguous"
    if gb:
        assert beta.stride(2) == 1
    for o in out:
        assert o.is_contiguous()
    wq, wk, wv = conv["w"]
    cq, ck, cv = conv["cs"]
    assert wq.dtype == torch.float32 and tuple(wq.shape) == (HK, 4) and wq.stride() == wk.stride() == wv.stride()
    assert cq.dtype == q.dtype == torch.bfloat16 and cq.shape[1] == HK and cq.shape[2] >= 3 and cq.stride() == ck.stride() == cv.stride()
    cidx, hinit, sid, os_ = conv["cidx"], conv["hinit"], conv.get("sid"), conv.get("os")
    assert cidx.dtype == torch.int32 and hinit.dtype == torch.bool
    A = A_log.reshape(-1).float().contiguous() if (gb and remap) else oq
    dt = dt_bias.reshape(-1).float().contiguous() if (gb and remap) else oq
    nblk = blk.shape[0]
    if nblk == 0:
        return
    if len(cfg) == 4:
        gb_ = gb and rows
        _pack_conv2[(nblk, triton.cdiv(HK, BN), 4 if gb_ else 3)](
            blk, sid if sid is not None else cidx, q, k, v, wq, wk, wv, cq, ck, cv, cidx, hinit, g if gb else oq, beta if gb else oq, A, dt,
            oq, ok_, ov, oz, ob, q.stride(1), k.stride(1), v.stride(1), wq.stride(0), wq.stride(1), cq.stride(0), cq.stride(1), cq.stride(2),
            g.stride(1) if gb else 0, beta.stride(1) if gb else 0, float(os_ or 1.0), float(lb), PAD_Z,
            HK=HK, H=H, HP=triton.next_power_of_2(H), D=D, BM=BM, BN=BN, U=cfg[3], HAS_SID=sid is not None, GB=gb_, REMAP=bool(remap),
            WSTATE=bool(wstate), ROWS=bool(rows), OSC=os_ is not None and float(os_) != 1.0, FASTB=_fastb(fastb, gb_ and remap, lb),
            num_warps=W)
        return
    grid = (nblk, triton.cdiv(HK, BN))
    _pack_conv[grid](blk, sid if sid is not None else cidx, q, k, v, wq, wk, wv, cq, ck, cv, cidx, hinit,
                     g if gb else oq, beta if gb else oq, A, dt, oq, ok_, ov, oz, ob,
                     q.stride(1), k.stride(1), v.stride(1), wq.stride(0), wq.stride(1), cq.stride(0), cq.stride(1), cq.stride(2),
                     g.stride(1) if gb else 0, beta.stride(1) if gb else 0, float(os_ or 1.0), float(lb), PAD_Z,
                     HK=HK, H=H, HP=triton.next_power_of_2(H), D=D, BM=BM, BN=BN, HAS_SID=sid is not None, GB=gb and rows,
                     REMAP=bool(remap), WSTATE=bool(wstate), ROWS=bool(rows), OSC=os_ is not None and float(os_) != 1.0, num_warps=W)


def padded_route(lens, H, pad=64):
    """(padded lens, spec or None): every sequence to a multiple of pad; a single sequence with no measured B = 1 cell at its padded
    length takes the nearest cell's arm and that arm's granule (kda_b200.arms.route_b1_padded); spec None = route_batch decides"""
    plens = [-(-int(n) // pad) * pad for n in lens] if pad else [int(n) for n in lens]
    if pad and len(lens) == 1:
        from kda_b200 import arms as AR
        if AR.route_of(H, plens[0]) is None and AR.old_spec(plens, H, True) is None:
            r = AR.route_b1_padded(H, int(lens[0]))
            if r is not None:
                return [r[1]], r[0]
    return plens, None


def layout(lens, pad=64, device="cuda", plens=None):
    """(padded lens, map int32 [Tp] (-1 = pad), idx int64 [T] = the real tokens' rows in the padded layout, padded?)"""
    if plens is None:
        plens = [-(-int(n) // pad) * pad for n in lens] if pad else [int(n) for n in lens]
    mp, idx, so, po = [], [], 0, 0
    for n, pn in zip(lens, plens):
        mp += list(range(so, so + n)) + [-1] * (pn - n)
        idx += list(range(po, po + n))
        so, po = so + n, po + pn
    return plens, torch.tensor(mp, dtype=torch.int32, device=device), torch.tensor(idx, dtype=torch.int64, device=device), plens != list(lens)


def pack(mp, q, k, v, g, beta, A_log, dt_bias, out, remap=True, lb=LB, fastb=None):
    """q / k / v / g: [1, T, H, D] (rows may be strided), beta [1, T, H]; out = (q, k, v, z, beta) buffers [1, Tp, H, D] / [1, Tp, H];
    fastb: FASTB (None = KDA_PLUGIN_FASTB)"""
    if LEAN:
        return _pack_lean(mp, q, k, v, g, beta, A_log, dt_bias, out, remap, lb, fastb)
    H, D = q.shape[2], q.shape[3]
    HK = H * D
    Hp2 = triton.next_power_of_2(H)
    oq, ok_, ov, oz, ob = out
    Tp = oq.shape[1]
    st = lambda x: x.stride(1)                                   # noqa: E731  token stride; rows contiguous
    for x in (q, k, v, g):
        assert x.stride(3) == 1 and x.stride(2) == D, "rows of H * D must be contiguous"
    assert beta.stride(2) == 1
    A = A_log.reshape(-1).float().contiguous() if remap else oq      # unused when not remapping
    dt = dt_bias.reshape(-1).float().contiguous() if remap else oq
    BLOCK = 1024
    grid = (Tp, triton.cdiv(HK, BLOCK))
    _pack[grid](mp, q, k, v, g, beta, A, dt, oq, ok_, ov, oz, ob, st(q), st(k), st(v), st(g), beta.stride(1), HK=HK, H=H, HP=Hp2,
                D=D, REMAP=remap, lb=float(lb), padz=PAD_Z, BLOCK=BLOCK, FASTB=_fastb(fastb, remap, lb, D, BLOCK))


# ------------------------------------------------------------------------------------------- LEAN (KDA_PLUGIN_LEAN=1, e2e/vllm_kda.py)
# h2: a low-overhead Triton launch.  JITFunction.run per call: knobs reads, the binder (the specialisation of every argument: most of the
# cost, so a memo keyed on the binder's output saves nearly nothing -- launch_bench 952633: 15.0 -> 14.1 us; kernel.run on pre-bound
# arguments 4.9), the cache key, a LazyDict of launch metadata (Triton 3.8's launch hooks are HookChain objects, never None), the hooks,
# the launcher.  _launch_fast skips all of it: the CALLER gives a key that fixes the specialisation of the launch (every argument's
# Triton specialisation is a function of it: dtypes, 16-byte alignment of the pointers, the integer arguments' values, the constexprs),
# the first launch of a key goes through JITFunction.run (compile / cache lookup + launch) and its CompiledKernel is kept; later launches
# of the key call its launcher directly with launch_metadata / enter / exit hooks None -- what the C launcher does with an empty
# HookChain -- while no launch hook is registered and fn has no pre-run hook (else: the plain launch).  Same compiled kernel, same
# arguments (all of them, positionally, in signature order), same grid and stream -> the same launch.
_FL = {}                             # caller key -> (launcher, function, packed metadata)
FL_STATS = dict(fast=0, slow=0, miss=0)
_RT = [None]                         # (knobs.runtime, knobs.compilation, raw current-stream getter)


def _rt():
    r = _RT[0]
    if r is None:
        from triton import knobs
        from torch._C import _cuda_getCurrentRawStream
        r = _RT[0] = (knobs.runtime, knobs.compilation, _cuda_getCurrentRawStream)
    return r


def aligned(*ts):
    """every tensor's data pointer 16-byte aligned (Triton's pointer specialisation 'D' for all of them)"""
    p = 0
    for t in ts:
        p |= t.data_ptr()
    return p & 15 == 0


def _ptrs(ts):
    """(the tensors' data pointers, all 16-byte aligned?)"""
    ps = [t.data_ptr() for t in ts]
    p = 0
    for x in ps:
        p |= x
    return ps, p & 15 == 0


def _ics(*vs):
    """Triton's specialisation class of each integer argument: 1 -> constexpr 1, else i32 / i64 by range and 'D' when % 16 == 0"""
    return tuple(1 if v == 1 else (2 if v % 16 == 0 else 3) + (4 if not -2 ** 31 <= v < 2 ** 31 else 0) for v in vs)


def _launch_fast(fn, grid, key, args, dev=None, opts=None, fargs=None):
    """fn[grid](*args, **opts) (args: every parameter positionally, in signature order; opts: launch options such as num_warps, part of
    the caller's key) through the kernel kept for `key` (h2, above) on device dev (None: the current device; the caller's tensors live
    there).  key None (the caller cannot vouch for the specialisation, e.g. a misaligned pointer), FAST False, launch hooks or pre-run
    hooks: the plain launch.  fargs: args with every tensor replaced by its data pointer (int), used by kept-kernel launches: the C launcher
    takes an int as the device pointer itself (no data_ptr() call, no cuPointerGetAttribute query); the first launch of a key goes through
    JITFunction.run with the tensors (its checks run once per key)."""
    rt, comp, raw = _rt()
    eh, xh = rt.launch_enter_hook, rt.launch_exit_hook
    if (key is None or not FAST or fn.pre_run_hooks or rt.add_stages_inspection_hook is not None
            or (eh is not None and getattr(eh, "calls", True)) or (xh is not None and getattr(xh, "calls", True))):
        FL_STATS["slow"] += 1
        fn[grid](*args, **(opts or {}))
        return
    if dev is None:
        dev = torch.cuda.current_device()
    key = (fn, dev, rt.debug, comp.instrumentation_mode) + key
    hit = _FL.get(key)
    if hit is None:
        kern = fn.run(*args, grid=grid, warmup=False, **(opts or {}))     # compile / cache lookup + launch (Triton's own path)
        FL_STATS["miss"] += 1
        if kern is not None:
            _FL[key] = (kern.run, kern.function, kern.packed_metadata)
        return
    hit[0](grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1, raw(dev), hit[1], hit[2], None, None, None,
           *(fargs if fargs is not None else args))
    FL_STATS["fast"] += 1


@triton.jit
def _pack2(MAP, Q, K, V, G, BT, A, DT, OQ, OK, OV, OZ, OB, SQ, SK, SV, SG, SB, OA, ODT, ST, OST, OLS,
           sq, sk, sv, sg, sb, TP, NS, NE, E, RL0, RL1,
           HK: tl.constexpr, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, REMAP: tl.constexpr, lb, padz, BLOCK: tl.constexpr,
           FASTB: tl.constexpr, CPAD: tl.constexpr, CST: tl.constexpr, PST: tl.constexpr, G1: tl.constexpr):
    """LEAN, one launch for everything a call writes before its graph replays.  Programs (axis 0):
      t < TP            _pack's long rows (the same expressions and order: bitwise _pack's buffers); MAP[t] = source token (-1 = pad)
      TP <= t < TP + NS the split's short sequences: row t - TP of SQ / SK / SV / SG / SB = token MAP[t]'s q / k / v, RAW gate (never
                        remapped: vLLM's decode op takes the model's gate), beta
      t >= TP + NS      (CST) the state tensor ST [B, H, D, D] fp32 (NE = B * E elements, E per row), BLOCK x G1 elements per program:
                        rows RL0 .. RL1 - 1 -> OLS (the routed call's h0 input, from row 0), every row r -> OST row r + 1 (PST: the
                        split's pool rows; vLLM's op reads state index 0 as 'no state')
    CPAD: the t = 0 programs also copy A [H] / DT [H * D] (fp32) into OA / ODT."""
    t = tl.program_id(0)
    if t < TP:
        if FASTB:
            hh = tl.program_id(1) * (BLOCK // D) + tl.arange(0, BLOCK // D)
            j = hh[:, None] * D + tl.arange(0, D)[None, :]
        else:
            j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = j < HK
        src = tl.load(MAP + t)
        ok = src >= 0
        s = tl.maximum(src, 0).to(tl.int64)
        lm = m & ok
        dst = t.to(tl.int64) * HK + j
        tl.store(OQ + dst, tl.load(Q + s * sq + j, mask=lm, other=0.0), mask=m)
        tl.store(OK + dst, tl.load(K + s * sk + j, mask=lm, other=0.0), mask=m)
        tl.store(OV + dst, tl.load(V + s * sv + j, mask=lm, other=0.0), mask=m)
        x = tl.load(G + s * sg + j, mask=lm, other=0.0).to(tl.float32)
        if FASTB:
            nea = -tl.exp(tl.load(A + hh, mask=hh < H, other=0.0))
            x = _remap_fb(x + tl.load(DT + j, mask=m, other=0.0), nea[:, None], lb, _rcp(lb))
        elif REMAP:
            h = j // D
            x = x + tl.load(DT + j, mask=m, other=0.0)
            sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
            g = -tl.exp(tl.load(A + h, mask=m, other=0.0)) * sp
            r = tl.maximum(g, lb) / lb
            r = tl.minimum(tl.maximum(r, 1e-7), 1.0 - 1e-7)
            x = tl.log(r / (1.0 - r))
        x = tl.where(ok, x, padz)
        tl.store(OZ + dst, x.to(tl.bfloat16), mask=m)
        if tl.program_id(1) == 0:
            hb = tl.arange(0, HP)
            b = tl.load(BT + s * sb + hb, mask=ok & (hb < H), other=0.0)
            tl.store(OB + t.to(tl.int64) * H + hb, b, mask=hb < H)
        if CPAD:
            if t == 0:
                tl.store(ODT + j, tl.load(DT + j, mask=m, other=0.0), mask=m)
                if tl.program_id(1) == 0:
                    ha = tl.arange(0, HP)
                    tl.store(OA + ha, tl.load(A + ha, mask=ha < H, other=0.0), mask=ha < H)
    elif t < TP + NS:
        j2 = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m2 = j2 < HK
        s2 = tl.load(MAP + t).to(tl.int64)
        d2 = (t - TP).to(tl.int64) * HK + j2
        tl.store(SQ + d2, tl.load(Q + s2 * sq + j2, mask=m2, other=0.0), mask=m2)
        tl.store(SK + d2, tl.load(K + s2 * sk + j2, mask=m2, other=0.0), mask=m2)
        tl.store(SV + d2, tl.load(V + s2 * sv + j2, mask=m2, other=0.0), mask=m2)
        tl.store(SG + d2, tl.load(G + s2 * sg + j2, mask=m2, other=0.0), mask=m2)
        if tl.program_id(1) == 0:
            hb2 = tl.arange(0, HP)
            tl.store(SB + (t - TP).to(tl.int64) * H + hb2, tl.load(BT + s2 * sb + hb2, mask=hb2 < H, other=0.0), mask=hb2 < H)
    else:
        if CST:
            f = ((t - TP - NS).to(tl.int64) * G1 + tl.program_id(1)) * BLOCK + tl.arange(0, BLOCK)
            mf = f < NE
            xs = tl.load(ST + f, mask=mf, other=0.0)
            row = f // E
            inl = (row >= RL0) & (row < RL1)
            if PST:                             # the long rows' pool rows get their final state in the graph: not written here
                tl.store(OST + E + f, xs, mask=mf & (inl == 0))
            tl.store(OLS + (f - RL0 * E), xs, mask=mf & inl)   # RL0 * E < 2^31


@triton.jit
def _post(SRC, IDX, O, LO, LST, STO, TL0, TS0, NL, NS, NE, E, HK: tl.constexpr, BLOCK: tl.constexpr, G1: tl.constexpr,
          GATHER: tl.constexpr):
    """LEAN, a split call's one launch after its replays.  Programs (axis 0): t < NL: long output row t = SRC row IDX[t] (GATHER: the
    padded layout) or t -> O row TL0 + t; NL <= t < NL + NS: short output row t - NL = LO row -> O row TS0 + t - NL; t >= NL + NS: the
    pool rows 1 .. B (LST + E ...) -> the call's state tensor STO (NE elements), BLOCK x G1 per program"""
    t = tl.program_id(0)
    if t < NL + NS:
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = j < HK
        if t < NL:
            if GATHER:
                s = tl.load(IDX + t).to(tl.int64)
            else:
                s = t.to(tl.int64)
            tl.store(O + (TL0 + t).to(tl.int64) * HK + j, tl.load(SRC + s * HK + j, mask=m, other=0.0), mask=m)
        else:
            i = (t - NL).to(tl.int64)
            tl.store(O + (TS0 + i) * HK + j, tl.load(LO + i * HK + j, mask=m, other=0.0), mask=m)
    else:
        f = ((t - NL - NS).to(tl.int64) * G1 + tl.program_id(1)) * BLOCK + tl.arange(0, BLOCK)
        mf = f < NE
        tl.store(STO + f, tl.load(LST + E + f, mask=mf, other=0.0), mask=mf)


def _f32(x):
    """x as the fp32 contiguous 1-D tensor the packs read (x itself when it already is one: no launch, no new tensor)"""
    if x.dtype == torch.float32 and x.dim() == 1 and x.is_contiguous():
        return x
    return x.reshape(-1).float().contiguous()


def _pack_lean(mp, q, k, v, g, beta, A_log, dt_bias, out, remap, lb, fastb):
    """pack() under LEAN: the same launch (_pack, the same arguments) through _launch_fast, with a lighter preamble (one stride() per
    tensor, no conversion of an fp32 contiguous A / dt)"""
    H, D = q.shape[2], q.shape[3]
    HK = H * D
    oq, ok_, ov, oz, ob = out
    sq, sk, sv, sg, sb = q.stride(), k.stride(), v.stride(), g.stride(), beta.stride()
    assert sq[2:] == sk[2:] == sv[2:] == sg[2:] == (D, 1), "rows of H * D must be contiguous"
    assert sb[2] == 1
    A = _f32(A_log) if remap else oq      # unused when not remapping
    dt = _f32(dt_bias) if remap else oq
    fb = _fastb(fastb, remap, lb, D, 1024)
    ts = (mp, q, k, v, g, beta, A, dt, oq, ok_, ov, oz, ob)
    ps, al = _ptrs(ts)
    key = (("pack", H, D, bool(remap), fb, q.dtype, k.dtype, v.dtype, g.dtype, beta.dtype, mp.dtype, oq.dtype, ok_.dtype, ov.dtype,
            oz.dtype, ob.dtype, A.dtype) + _ics(sq[1], sk[1], sv[1], sg[1], sb[1]) if al else None)
    rest = (sq[1], sk[1], sv[1], sg[1], sb[1], HK, H, triton.next_power_of_2(H), D, remap, float(lb), PAD_Z, 1024, fb)
    _launch_fast(_pack, (oq.shape[1], triton.cdiv(HK, 1024)), key, ts + rest, fargs=tuple(ps) + rest)


def plan2(out, H, D, TP, short=None, ad=None, ols=None, ost=None, rows=None, B=0, remap=True, lb=LB):
    """the static half of a _pack2 launch (built once per lean sub-entry / v3 entry and gate kind): out = the routed call's (q, k, v, z,
    beta) buffers (TP rows); short = the split's (q, k, v, raw gate, beta) rows; ad = (A_dst, dt_dst) for the A / dt copy; ols = the
    routed call's h0 tensor, rows = (r0, r1) the state rows it takes; ost = the split's pool rows (B + 1); B = the call's state rows.
    Its own tensors are fixed: alignment / contiguity checked here once (a misaligned one: every launch of the plan takes the plain
    path)."""
    oq, ok_, ov, oz, ob = out
    NS = short[0].shape[1] if short is not None else 0
    sq_, sk_, sv_, sg_, sb_ = short if short is not None else (oq, ok_, ov, oz, ob)
    oa, odt = ad if ad is not None else (oq, oq)
    cst = ols is not None
    E = H * D * D
    r0, r1 = rows if rows is not None else (0, 0)
    ost_ = ost if ost is not None else (ols if cst else oq)
    ols_ = ols if cst else oq
    HK = H * D
    G1 = triton.cdiv(HK, 1024)
    nst = triton.cdiv(B * E, G1 * 1024) if cst else 0
    own = (oq, ok_, ov, oz, ob, sq_, sk_, sv_, sg_, sb_, oa, odt, ost_, ols_)
    assert all(t.is_contiguous() for t in own), "plan2: the plan's own tensors must be contiguous"
    own_p, ok = _ptrs(own)
    if cst:
        assert tuple(ols.shape[1:]) == (H, D, D) and ols.shape[0] == r1 - r0 and (ost is None or ost.shape[0] >= B + 1)
    st_key = (H, D, bool(remap), ad is not None, cst, ost is not None, G1) + _ics(TP, NS, B * E, E, r0, r1) + tuple(t.dtype for t in own)
    return dict(own=own, H=H, D=D, HK=HK, HP=triton.next_power_of_2(H), TP=TP, NS=NS, NE=B * E, E=E, r0=r0, r1=r1, G1=G1,
                grid=(TP + NS + nst, G1), remap=bool(remap), lb=float(lb), cpad=ad is not None, cst=cst, pst=ost is not None,
                ok=ok, key=("pack2",) + st_key, B=B, own_p=tuple(own_p))


def run2(P, mp, q, k, v, g, beta, A, dt, st=None, fastb=None, dev=None):
    """one _pack2 launch of plan P: mp [TP + NS] int32 source rows; q / k / v / g [1, T, H, D] (rows of H * D contiguous, any token
    stride), beta [1, T, H] (unit head stride); A [H] / dt [H * D] fp32 contiguous; st [B, H, D, D] fp32 contiguous (a plan with ols)"""
    D = P["D"]
    sq, sk, sv, sg, sb = q.stride(), k.stride(), v.stride(), g.stride(), beta.stride()
    assert sq[2:] == sk[2:] == sv[2:] == sg[2:] == (D, 1) and sb[2] == 1, "rows of H * D contiguous, beta unit head stride"
    assert A.dtype == dt.dtype == torch.float32 and A.is_contiguous() and dt.is_contiguous() and mp.shape[0] == P["TP"] + P["NS"]
    if P["cst"]:
        assert st.dtype == torch.float32 and st.is_contiguous() and st.shape[0] == P["B"]
    else:
        st = A
    remap, lb = P["remap"], P["lb"]
    fb = _fastb(fastb, remap, lb, D, 1024)
    ps, al = _ptrs((mp, q, k, v, g, beta, A, dt, st))
    key = None
    if P["ok"] and al:
        key = P["key"] + (fb, mp.dtype, q.dtype, k.dtype, v.dtype, g.dtype, beta.dtype) + _ics(sq[1], sk[1], sv[1], sg[1], sb[1])
    oq, ok_, ov, oz, ob, sq_, sk_, sv_, sg_, sb_, oa, odt, ost, ols = P["own"]
    op = P["own_p"]
    rest = (sq[1], sk[1], sv[1], sg[1], sb[1], P["TP"], P["NS"], P["NE"], P["E"], P["r0"], P["r1"],
            P["HK"], P["H"], P["HP"], D, remap, lb, PAD_Z, 1024, fb, P["cpad"], P["cst"], P["pst"], P["G1"])
    _launch_fast(_pack2, P["grid"], key,
                 (mp, q, k, v, g, beta, A, dt, oq, ok_, ov, oz, ob, sq_, sk_, sv_, sg_, sb_, oa, odt, st, ost, ols) + rest, dev,
                 fargs=tuple(ps[:8]) + op[:12] + (ps[8], op[12], op[13]) + rest)


def _pack_conv_lean(blk, q, k, v, g, beta, A_log, dt_bias, out, conv, remap, lb, cfg, wstate, rows, fastb):
    """pack_conv() under LEAN (_pack_conv2 configs): the same launch -- the same arguments, grid and num_warps -- through _launch_fast"""
    H, D = q.shape[2], q.shape[3]
    HK = H * D
    BM, BN, W, U = cfg
    gb = len(out) == 5
    oq, ok_, ov = out[:3]
    oz, ob = (out[3], out[4]) if gb else (oq, oq)
    sq, sk, sv = q.stride(), k.stride(), v.stride()
    assert sq[2:] == sk[2:] == sv[2:] == (D, 1), "rows of H * D must be contiguous"
    if gb:
        sg, sb = g.stride(), beta.stride()
        assert sg[2:] == (D, 1) and sb[2] == 1
    for o in out:
        assert o.is_contiguous()
    wq, wk, wv = conv["w"]
    cq, ck, cv = conv["cs"]
    swq, scq = wq.stride(), cq.stride()
    assert wq.dtype == torch.float32 and tuple(wq.shape) == (HK, 4) and swq == wk.stride() == wv.stride()
    assert cq.dtype == q.dtype == torch.bfloat16 and cq.shape[1] == HK and cq.shape[2] >= 3 and scq == ck.stride() == cv.stride()
    cidx, hinit, sid, os_ = conv["cidx"], conv["hinit"], conv.get("sid"), conv.get("os")
    assert cidx.dtype == torch.int32 and hinit.dtype == torch.bool
    A = _f32(A_log) if (gb and remap) else oq
    dt = _f32(dt_bias) if (gb and remap) else oq
    nblk = blk.shape[0]
    if nblk == 0:
        return
    gb_ = gb and rows
    osc = os_ is not None and float(os_) != 1.0
    fb = _fastb(fastb, gb_ and remap, lb)
    G = g if gb else oq
    BT = beta if gb else oq
    S0 = sid if sid is not None else cidx
    ints = (sq[1], sk[1], sv[1], swq[0], swq[1], scq[0], scq[1], scq[2], sg[1] if gb else 0, sb[1] if gb else 0)
    ts = (blk, S0, q, k, v, wq, wk, wv, cq, ck, cv, cidx, hinit, G, BT, A, dt, oq, ok_, ov, oz, ob)
    ps, al = _ptrs(ts)
    key = (("pc", H, D, BM, BN, W, U, sid is not None, gb_, bool(remap), bool(wstate), bool(rows), osc, fb) + tuple(t.dtype for t in ts)
           + _ics(*ints) if al else None)
    rest = ints + (float(os_ or 1.0), float(lb), PAD_Z, HK, H, triton.next_power_of_2(H), D, BM, BN, U, sid is not None, gb_, bool(remap),
                   bool(wstate), bool(rows), osc, fb)
    _launch_fast(_pack_conv2, (nblk, triton.cdiv(HK, BN), 4 if gb_ else 3), key, ts + rest, opts=dict(num_warps=W),
                 fargs=tuple(ps) + rest)


@triton.jit
def _stcp(ST, OST, OLS, A, DT, OA, ODT, NST, NE, E, RL0, RL1, HK: tl.constexpr, HP: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
          PST: tl.constexpr, CPAD: tl.constexpr):
    """LEAN (P + D split): what _pack2's state programs and CPAD do, for a call whose rows are packed by _pack_conv2.  Programs t < NST: the
    state tensor ST [B, H, D, D] fp32 (NE elements, E per row), BLOCK per program: rows RL0 .. RL1 - 1 -> OLS (the routed call's h0 input),
    every other row r -> OST row r + 1 (PST: the pool rows); t >= NST (CPAD): DT [HK] -> ODT, BLOCK per program, and A [H] -> OA"""
    t = tl.program_id(0)
    if t < NST:
        f = t.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mf = f < NE
        xs = tl.load(ST + f, mask=mf, other=0.0)
        row = f // E
        inl = (row >= RL0) & (row < RL1)
        if PST:
            tl.store(OST + E + f, xs, mask=mf & (inl == 0))
        tl.store(OLS + (f - RL0 * E), xs, mask=mf & inl)
    else:
        if CPAD:
            j = (t - NST) * BLOCK + tl.arange(0, BLOCK)
            m = j < HK
            tl.store(ODT + j, tl.load(DT + j, mask=m, other=0.0), mask=m)
            if t == NST:
                ha = tl.arange(0, HP)
                tl.store(OA + ha, tl.load(A + ha, mask=ha < H, other=0.0), mask=ha < H)


def plan_stcp(H, D, B, ols, rows, ost=None, ad=None):
    """the static half of a _stcp launch: ols = the routed call's h0 tensor (state rows rows = (r0, r1)), ost = the pool rows (B + 1),
    ad = (A_dst [H], dt_dst [H * D]) fp32"""
    E, HK = H * D * D, H * D
    r0, r1 = rows
    nst = triton.cdiv(B * E, 4096)
    oa, odt = ad if ad is not None else (ols, ols)
    own = (ols, ost if ost is not None else ols, oa, odt)
    assert all(t.is_contiguous() for t in own) and ols.shape[0] == r1 - r0 and (ost is None or ost.shape[0] >= B + 1)
    own_p, ok = _ptrs(own)
    return dict(own=own, ok=ok, own_p=tuple(own_p), B=B, E=E, NE=B * E, HK=HK, H=H, HP=triton.next_power_of_2(H), r0=r0, r1=r1, NST=nst,
                pst=ost is not None, cpad=ad is not None, grid=(nst + (triton.cdiv(HK, 4096) if ad is not None else 0),),
                key=("stcp", HK, H, ost is not None, ad is not None) + _ics(nst, B * E, E, r0, r1) + tuple(t.dtype for t in own))


def run_stcp(P, st, A=None, dt=None, dev=None):
    """one _stcp launch of plan P: st [B, H, D, D] fp32 contiguous; A [H] / dt [H * D] fp32 contiguous (a plan with ad)"""
    assert st.dtype == torch.float32 and st.is_contiguous() and st.shape[0] == P["B"]
    if P["cpad"]:
        assert A.dtype == dt.dtype == torch.float32 and A.is_contiguous() and dt.is_contiguous()
    else:
        A = dt = st
    ols, ost, oa, odt = P["own"]
    pls, pst, poa, podt = P["own_p"]
    ps, al = _ptrs((st, A, dt))
    key = P["key"] + (st.dtype, A.dtype) if P["ok"] and al else None
    rest = (P["NST"], P["NE"], P["E"], P["r0"], P["r1"], P["HK"], P["HP"], P["H"], 4096, P["pst"], P["cpad"])
    _launch_fast(_stcp, P["grid"], key, (st, ost, ols, A, dt, oa, odt) + rest, dev, fargs=(ps[0], pst, pls, ps[1], ps[2], poa, podt) + rest)


def plan_post(src, lo, lst, H, D, NL, NS, B, TL0, TS0, gather):
    """the static half of a _post launch (one per lean sub-entry and long-token layout): src = the routed call's output, lo = the short
    rows' output, lst = the pool rows (B + 1)"""
    HK, E = H * D, H * D * D
    G1 = triton.cdiv(HK, 1024)
    own = (src, lo, lst)
    assert all(t.is_contiguous() for t in own), "plan_post: the routed call output, short output and pool rows must be contiguous"
    own_p, ok = _ptrs(own)
    return dict(own=own, ok=ok, own_p=tuple(own_p), HK=HK, E=E, NE=B * E, G1=G1, NL=NL, NS=NS, TL0=TL0,
                TS0=TS0, gather=bool(gather), B=B, grid=(NL + NS + triton.cdiv(B * E, G1 * 1024), G1),
                key=("post", HK, G1, bool(gather)) + _ics(E, B * E, NL, NS, TL0, TS0) + tuple(t.dtype for t in own))


def run_post(P, idx, o, st, dev=None):
    """one _post launch of plan P into o [1, T, H, D] bf16 contiguous and st [B, H, D, D] fp32 contiguous (a plan of B = 0: no state
    copy, st unused); idx: the gather rows"""
    src, lo, lst = P["own"]
    assert o.is_contiguous() and o.dtype == torch.bfloat16
    if P["NE"]:
        assert st.is_contiguous() and st.dtype == torch.float32 and st.shape[0] == P["B"]
    else:
        st = lst
    ps, al = _ptrs((idx, o, st))
    key = P["key"] + (idx.dtype,) if P["ok"] and al else None
    rest = (P["TL0"], P["TS0"], P["NL"], P["NS"], P["NE"], P["E"], P["HK"], 1024, P["G1"], P["gather"])
    psrc, plo, plst = P["own_p"]
    _launch_fast(_post, P["grid"], key, (src, idx, o, lo, lst, st) + rest, dev, fargs=(psrc, ps[0], ps[1], plo, plst, ps[2]) + rest)


# ------------------------------------------------------------------------------------------- CPP (KDA_PLUGIN_CPP, e2e/vllm_kda.py, e2e/cpp)
# The launch _launch_fast makes for a key, as a descriptor the C++ op (e2e/cpp/kda_cpp.cpp) replays with the per-call pointers / strides
# patched in (results/cpp/CPP.md section 3).  Built from Triton's own binder on the call's actual arguments and the CompiledKernel in
# Triton's own cache, and checked against the kernel _launch_fast keeps for the LEAN key (same CUfunction) and the launcher's signature
# bytes (same parameter list).  Nothing here launches or counts (no ON_FASTB call: the C++ caller counts per call).
CPP_PTR, CPP_STRIDE = 0, 1
_EXT = {"i8": 2, "i16": 3, "i1": 4, "i32": 4, "i64": 5, "u8": 6, "u16": 7, "u1": 8, "u32": 8, "u64": 9, "fp16": 10, "bf16": 11, "fp32": 12,
        "f32": 12, "fp64": 13}           # triton/backends/nvidia/driver.c getExtractorIndex ('*...' = 1)


def _fb_quiet(fastb, remap, lb, D=128, BLOCK=None):
    """_fastb without the ON_FASTB call"""
    fb = FASTB if fastb is None else bool(fastb)
    if fb and remap:
        return BLOCK is None or (D & (D - 1) == 0 and BLOCK % D == 0)
    return False


def cpp_desc(fn, grid, key, args, per, opts=None, dev=None):
    """the launch of fn[grid](*args, **opts) that _launch_fast makes under `key` -> dict(fn, grid, block, smem, nctas, pdl, coop,
    slots, patches) for kda_cpp.prog_launch, or a str (why not).  per: {argument position: (tensor slot, CPP_PTR | CPP_STRIDE, dim)}: the
    arguments the C++ op takes from its tensors per call (patches: param index, kind, slot, dim, Triton class, width; param -1 = an int
    specialised to constexpr 1 that must stay 1)"""
    rt, comp, _ = _rt()
    eh, xh = rt.launch_enter_hook, rt.launch_exit_hook
    if key is None:
        return "no fast key"
    if (fn.pre_run_hooks or rt.add_stages_inspection_hook is not None or (eh is not None and getattr(eh, "calls", True))
            or (xh is not None and getattr(xh, "calls", True))):
        return "launch hooks"
    if dev is None:
        dev = torch.cuda.current_device()
    hit = _FL.get((fn, dev, rt.debug, comp.instrumentation_mode) + key)
    if hit is None:
        return "not launched fast yet"
    from triton.runtime.jit import compute_cache_key
    kc, kkc, _, _, binder = fn.device_caches[dev]
    kw = dict(opts or {})
    kw["debug"] = kw.get("debug", fn.debug) or rt.debug
    kw["instrumentation_mode"] = comp.instrumentation_mode
    bound, spec, options = binder(*args, **kw)
    kern = kc.get(compute_cache_key(kkc, spec, options))
    if kern is None or kern.function != hit[1]:
        return "kernel differs from the fast path's"
    L = kern.run
    if (L.global_scratch_size or L.profile_scratch_size or getattr(L, "gsan_enabled", False) or L.num_ctas != 1
            or kern.metadata.shared > 228 * 1024):
        return "scratch / gsan / clusters / oversized smem"
    vals = list(bound.values())
    types, slots, pidx = [], [], {}
    for i, (val, sp) in enumerate(zip(vals, spec)):
        ty = sp[0]
        if ty == "constexpr":
            continue
        pidx[i] = len(slots)
        if ty[0] == "*":
            types.append(1)
            slots.append(int(val.data_ptr()) if hasattr(val, "data_ptr") else int(val or 0))
        elif ty in ("fp32", "f32"):
            import struct
            types.append(12)
            slots.append(struct.unpack("<I", struct.pack("<f", float(val)))[0])
        elif ty in ("i32", "i64", "i1", "u1", "u32", "u64"):
            types.append(_EXT[ty])
            v = int(val)
            slots.append(v & 0xFFFFFFFF if ty in ("i32", "i1", "u1", "u32") else v & 0xFFFFFFFFFFFFFFFF)
        else:
            return f"param type {ty}"
    if list(L.kernel_signature) != types:
        return "signature bytes differ"
    patches = []
    for pos, pe in sorted(per.items()):
        slot, kind, dim = pe[:3]
        ra, rb = pe[3:5] if len(pe) > 3 else (0, 0)     # pointer = slot tensor's data_ptr + (ra * stride(dim) + rb) elements
        val, (ty, attr) = vals[pos], spec[pos]
        if kind == CPP_PTR:
            if ty[0] != "*":
                return f"arg {pos} is not a pointer"
            patches += [pidx[pos], CPP_PTR, slot, dim, 1 if attr == "D" else 0, 8, int(ra), int(rb)]
        else:
            c = _ics(int(val))[0]
            if ty == "constexpr":
                if c != 1:
                    return f"arg {pos} constexpr"
                patches += [-1, CPP_STRIDE, slot, dim, 1, 4, 0, 0]
            else:
                if ty not in ("i32", "i64") or (c >= 6) != (ty == "i64") or (c in (2, 6)) != (attr == "D"):
                    return f"arg {pos} class"
                patches += [pidx[pos], CPP_STRIDE, slot, dim, c, 4 if ty == "i32" else 8, 0, 0]
    nw, nc, sh = kern.packed_metadata
    g3 = tuple(grid) + (1,) * (3 - len(grid))
    return dict(fn=int(kern.function), grid=[int(x) for x in g3], block=32 * int(nw), smem=int(sh), nctas=int(nc),
                pdl=int(bool(L.launch_pdl)), coop=int(bool(L.launch_cooperative_grid)), slots=slots + [0, 0], patches=patches)


def cpp_run2(P, mp, q, k, v, g, beta, A, dt, st=None, fastb=None, dev=None):
    """run2's launch (the same arguments) as a cpp_desc; per call: q k v g beta A dt (st) pointers (C++ slots 0-7) + the 5 token strides"""
    D = P["D"]
    sq, sk, sv, sg, sb = q.stride(), k.stride(), v.stride(), g.stride(), beta.stride()
    cst = P["cst"]
    st_ = st if cst else A
    remap, lb = P["remap"], P["lb"]
    fb = _fb_quiet(fastb, remap, lb, D, 1024)
    ps, al = _ptrs((mp, q, k, v, g, beta, A, dt, st_))
    if not (P["ok"] and al):
        return "misaligned"
    key = P["key"] + (fb, mp.dtype, q.dtype, k.dtype, v.dtype, g.dtype, beta.dtype) + _ics(sq[1], sk[1], sv[1], sg[1], sb[1])
    oq, ok_, ov, oz, ob, sq_, sk_, sv_, sg_, sb_, oa, odt, ost, ols = P["own"]
    rest = (sq[1], sk[1], sv[1], sg[1], sb[1], P["TP"], P["NS"], P["NE"], P["E"], P["r0"], P["r1"],
            P["HK"], P["H"], P["HP"], D, remap, lb, PAD_Z, 1024, fb, P["cpad"], P["cst"], P["pst"], P["G1"])
    args = (mp, q, k, v, g, beta, A, dt, oq, ok_, ov, oz, ob, sq_, sk_, sv_, sg_, sb_, oa, odt, st_, ost, ols) + rest
    per = {1: (0, CPP_PTR, 0), 2: (1, CPP_PTR, 0), 3: (2, CPP_PTR, 0), 4: (3, CPP_PTR, 0), 5: (4, CPP_PTR, 0), 6: (5, CPP_PTR, 0),
           7: (6, CPP_PTR, 0), 20: (7 if cst else 5, CPP_PTR, 0), 23: (0, CPP_STRIDE, 1), 24: (1, CPP_STRIDE, 1), 25: (2, CPP_STRIDE, 1),
           26: (3, CPP_STRIDE, 1), 27: (4, CPP_STRIDE, 1)}
    return cpp_desc(_pack2, P["grid"], key, args, per, dev=dev)


def cpp_post(P, idx, o, st=None, o_slot=8, dev=None):
    """run_post's launch as a cpp_desc; per call: o (C++ slot o_slot; None: o fixed) and, when the plan copies states, st (slot 7)"""
    src, lo, lst = P["own"]
    if not P["NE"]:
        st = lst
    ps, al = _ptrs((idx, o, st))
    if not (P["ok"] and al):
        return "misaligned"
    key = P["key"] + (idx.dtype,)
    rest = (P["TL0"], P["TS0"], P["NL"], P["NS"], P["NE"], P["E"], P["HK"], 1024, P["G1"], P["gather"])
    per = {}
    if o_slot is not None:
        per[2] = (o_slot, CPP_PTR, 0)
    if P["NE"]:
        per[5] = (7, CPP_PTR, 0)
    return cpp_desc(_post, P["grid"], key, (src, idx, o, lo, lst, st) + rest, per, dev=dev)


# kda_cpp run_pd's tensor slots (vllm_kda._cpp_register_pd): q k v g beta A dt st 0-7, conv weights 8-10, conv-state views 11-13, cache
# indices 14, has-initial-state 15, the output 16
def cpp_pack_conv(blk, q, k, v, g, beta, A_log, dt_bias, out, conv, remap, lb=LB, cfg=None, wstate=True, rows=True, row0=0, fastb=None,
                  dev=None):
    """pack_conv's launch under LEAN (_pack_conv_lean: the same arguments, grid, num_warps) as a cpp_desc.  q / k / v / g / beta are the
    views the LEAN call passed (row0 tokens into the call's tensors: the split's long rows); per call: those pointers (C++ slots 0-4, +
    row0 rows), A / dt (5, 6; remapping gate role only), the conv weights / state views (8-13), cache indices (14), has-initial-state (15),
    and every stride the kernel takes"""
    cfg = tuple(cfg or PD_CFG)
    if len(cfg) != 4:
        return "pack_conv config without the lean launch"
    H, D = q.shape[2], q.shape[3]
    HK = H * D
    BM, BN, W, U = cfg
    gb = len(out) == 5
    oq, ok_, ov = out[:3]
    oz, ob = (out[3], out[4]) if gb else (oq, oq)
    sq, sk, sv = q.stride(), k.stride(), v.stride()
    sg, sb = (g.stride(), beta.stride()) if gb else (None, None)
    wq, wk, wv = conv["w"]
    cq, ck, cv = conv["cs"]
    swq, scq = wq.stride(), cq.stride()
    cidx, hinit, sid, os_ = conv["cidx"], conv["hinit"], conv.get("sid"), conv.get("os")
    A = _f32(A_log) if (gb and remap) else oq
    dt = _f32(dt_bias) if (gb and remap) else oq
    nblk = blk.shape[0]
    if nblk == 0:
        return "empty block table"
    gb_ = gb and rows
    osc = os_ is not None and float(os_) != 1.0
    fb = _fb_quiet(fastb, gb_ and remap, lb)
    G = g if gb else oq
    BT = beta if gb else oq
    S0 = sid if sid is not None else cidx
    ints = (sq[1], sk[1], sv[1], swq[0], swq[1], scq[0], scq[1], scq[2], sg[1] if gb else 0, sb[1] if gb else 0)
    ts = (blk, S0, q, k, v, wq, wk, wv, cq, ck, cv, cidx, hinit, G, BT, A, dt, oq, ok_, ov, oz, ob)
    ps, al = _ptrs(ts)
    if not al:
        return "misaligned"
    key = (("pc", H, D, BM, BN, W, U, sid is not None, gb_, bool(remap), bool(wstate), bool(rows), osc, fb) + tuple(t.dtype for t in ts)
           + _ics(*ints))
    rest = ints + (float(os_ or 1.0), float(lb), PAD_Z, HK, H, triton.next_power_of_2(H), D, BM, BN, U, sid is not None, gb_, bool(remap),
                   bool(wstate), bool(rows), osc, fb)
    per = {2: (0, CPP_PTR, 1, row0, 0), 3: (1, CPP_PTR, 1, row0, 0), 4: (2, CPP_PTR, 1, row0, 0), 5: (8, CPP_PTR, 0), 6: (9, CPP_PTR, 0),
           7: (10, CPP_PTR, 0), 8: (11, CPP_PTR, 0), 9: (12, CPP_PTR, 0), 10: (13, CPP_PTR, 0), 11: (14, CPP_PTR, 0), 12: (15, CPP_PTR, 0),
           22: (0, CPP_STRIDE, 1), 23: (1, CPP_STRIDE, 1), 24: (2, CPP_STRIDE, 1), 25: (8, CPP_STRIDE, 0), 26: (8, CPP_STRIDE, 1),
           27: (11, CPP_STRIDE, 0), 28: (11, CPP_STRIDE, 1), 29: (11, CPP_STRIDE, 2)}
    if sid is None:
        per[1] = (14, CPP_PTR, 0)
    if gb:
        per.update({13: (3, CPP_PTR, 1, row0, 0), 14: (4, CPP_PTR, 1, row0, 0), 30: (3, CPP_STRIDE, 1), 31: (4, CPP_STRIDE, 1)})
        if remap:
            per.update({15: (5, CPP_PTR, 0), 16: (6, CPP_PTR, 0)})
    return cpp_desc(_pack_conv2, (nblk, triton.cdiv(HK, BN), 4 if gb_ else 3), key, ts + rest, per, opts=dict(num_warps=W), dev=dev)


def cpp_stcp(P, st, A=None, dt=None, dev=None):
    """run_stcp's launch as a cpp_desc (run_pd slots: st 7, A 5, dt 6)"""
    if not P["cpad"]:
        A = dt = st
    ols, ost, oa, odt = P["own"]
    ps, al = _ptrs((st, A, dt))
    if not (P["ok"] and al):
        return "misaligned"
    key = P["key"] + (st.dtype, A.dtype)
    rest = (P["NST"], P["NE"], P["E"], P["r0"], P["r1"], P["HK"], P["HP"], P["H"], 4096, P["pst"], P["cpad"])
    per = {0: (7, CPP_PTR, 0), 3: (5 if P["cpad"] else 7, CPP_PTR, 0), 4: (6 if P["cpad"] else 7, CPP_PTR, 0)}
    return cpp_desc(_stcp, P["grid"], key, (st, ost, ols, A, dt, oa, odt) + rest, per, dev=dev)


_ORIG_FNS = (run2, run_post, pack, pack_conv, run_stcp, _launch_fast)   # CPP: the C++ op steps aside while a harness wraps any of them


def reference(lens, q, k, v, g, beta, A_log, dt_bias, remap=True, pad=64):
    from gate_remap import reference as rref
    plens, mp, idx, _ = layout(lens, pad, q.device)
    z = rref(g, A_log, dt_bias) if remap else g
    outs = []
    for x, padv in ((q, 0.0), (k, 0.0), (v, 0.0), (z, PAD_Z)):
        y = torch.full((1, len(mp), *x.shape[2:]), padv, dtype=x.dtype, device=x.device)
        y[:, idx] = x
        outs.append(y)
    b = torch.zeros((1, len(mp), beta.shape[2]), dtype=beta.dtype, device=beta.device)
    b[:, idx] = beta
    outs.append(b)
    return plens, mp, idx, outs


if __name__ == "__main__":                   # self-check on any CUDA GPU
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    torch.manual_seed(0)
    # H 12 / 48 / 96: head counts that are not powers of 2 (GDN models, H48 / H96 cells; _pack's beta tile pads H to HP)
    for lens, H in (([3000, 2048, 1200, 44], 8), ([2048], 32), ([1000, 24], 16), ([700, 33], 12), ([1500, 64], 48), ([512], 96)):
        T, D = sum(lens), 128
        big = torch.randn(1, T, 3 * H * D + H, device="cuda").bfloat16()          # strided sources, like vLLM's packed projection
        q, k, v = (big[..., i * H * D:(i + 1) * H * D].unflatten(-1, (H, D)) for i in range(3))
        beta = big[..., 3 * H * D:]
        g = (torch.randn(1, T, H, D, device="cuda") * 3).bfloat16()
        A = torch.log(torch.empty(H, device="cuda").uniform_(1, 16))
        dt = torch.empty(H * D, device="cuda").uniform_(-4, 1)
        for remap in (True, False):
            plens, mp, idx, ref = reference(lens, q, k, v, g, beta, A, dt, remap)
            out = [torch.empty_like(r) for r in ref]
            pack(mp, q, k, v, g, beta, A, dt, out, remap)
            err = [float((a.float() - b.float()).abs().max()) for a, b in zip(out, ref)]
            zerr = float(((out[3].float() - ref[3].float()).abs() / ref[3].float().abs().clamp_min(1e-3)).max())
            print(lens, H, "remap" if remap else "copy", plens, "max abs err q k v z beta", err, "z rel", round(zerr, 4))
            assert err[0] == err[1] == err[2] == err[4] == 0.0, f"H {H}: q / k / v / beta copies must be exact"
            # gate_beta (the in-place path's pass) on the unpadded layout: z and beta bit-identical to _pack's real rows
            _, mp0, _, _ = layout(lens, 0, q.device)
            full = [torch.empty((1, T) + tuple(x.shape[2:]), dtype=x.dtype, device=x.device) for x in (q, k, v, g, beta)]
            pack(mp0, q, k, v, g, beta, A, dt, full, remap)
            oz, ob = torch.empty_like(full[3]), torch.empty_like(full[4])
            gate_beta(g, beta, A, dt, oz, ob, remap)
            same = bool(torch.equal(oz.view(torch.int16), full[3].view(torch.int16)) and torch.equal(ob, full[4]))
            print(lens, H, "remap" if remap else "copy", "gate_beta vs _pack (unpadded): bit-identical", same)
            assert same
    # _pack_conv (P + D) == _pack on vLLM's own conv outputs, all five buffers bitwise, and the conv-state cache == vLLM's (needs vLLM;
    # the full gate is tests/pd_conv.py kernel)
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    except Exception as ex:  # noqa: BLE001
        causal_conv1d_fn = None
        print("pack_conv self-test skipped (no vLLM):", type(ex).__name__)
    if causal_conv1d_fn is not None:
        for lens, H in (([3000, 2048, 1200, 44], 8), ([1, 2, 3, 7, 300], 16), ([2048], 32), ([700, 33], 12)):
            T, D, B = sum(lens), 128, len(lens)
            P = H * D
            proj = (torch.randn(T, 3 * P + H + 128, device="cuda") * 2).bfloat16()
            W = (torch.randn(3 * P, 4, device="cuda") * 0.5).float()
            cache = (torch.randn(2 * B + 3, 3, 3 * P, device="cuda") * 2).bfloat16()      # vLLM's SD layout; the kernels take [slots, 3P, 3]
            cidx = (torch.randperm(2 * B + 2)[:B] + 1).to(torch.int32).cuda()
            hinit = torch.tensor([i % 2 == 0 for i in range(B)], device="cuda")
            qsl = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(B)], dtype=torch.int32, device="cuda")
            g = (torch.randn(1, T, H, D, device="cuda") * 3).bfloat16()
            beta = proj[:, 3 * P:3 * P + H].unsqueeze(0)
            A = torch.log(torch.empty(H, device="cuda").uniform_(1, 16))
            dt = torch.empty(H * D, device="cuda").uniform_(-4, 1)
            cr, co = cache.clone(), cache.clone()
            ref = [causal_conv1d_fn(proj[:, i * P:(i + 1) * P].transpose(0, 1), W[i * P:(i + 1) * P], None, activation="silu",
                                    conv_states=cr.transpose(-1, -2)[:, i * P:(i + 1) * P], has_initial_state=hinit, cache_indices=cidx,
                                    query_start_loc=qsl).transpose(0, 1).unflatten(-1, (H, D)).unsqueeze(0) for i in range(3)]
            plens, mp, idx, _ = layout(lens, 64, "cuda")
            Tp = sum(plens)
            outs = [[torch.empty(1, Tp, H, D, dtype=torch.bfloat16, device="cuda") for _ in range(4)]
                    + [torch.empty(1, Tp, H, dtype=torch.bfloat16, device="cuda")] for _ in range(2)]
            pack(mp, *ref, g, beta, A, dt, outs[0], True)
            csv = co.transpose(-1, -2)
            conv = dict(w=tuple(W[i * P:(i + 1) * P] for i in range(3)), cs=tuple(csv[:, i * P:(i + 1) * P] for i in range(3)), cidx=cidx,
                        hinit=hinit)
            pre = [proj[:, i * P:(i + 1) * P].unflatten(-1, (H, D)).unsqueeze(0) for i in range(3)]
            pack_conv(to_dev(conv_blocks(lens, plens, PD_CFG[0]), torch.device("cuda")), *pre, g, beta, A, dt, outs[1], conv, True)
            same = all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(*outs))
            same_c = torch.equal(cr.view(torch.int16), co.view(torch.int16))
            print(lens, H, "pack_conv vs pack(vLLM conv): bit-identical", same, "conv state cache bit-identical", same_c)
            assert same and same_c
    if "bench" in sys.argv[1:]:          # bandwidth of the passes vs a plain device copy on this GPU (B200 numbers come from the box)
        def bw(fn, nbytes, reps=20):
            fn()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(reps):
                fn()
            e1.record()
            torch.cuda.synchronize()
            us = e0.elapsed_time(e1) * 1e3 / reps
            return us, nbytes / us / 1e6
        for T in (8192, 16384):
            H, D = 32, 128
            big = torch.randn(1, T, 3 * H * D + H + D, device="cuda").bfloat16()      # vLLM 0.33 Kimi-Linear: [q|k|v|beta|f_a] rows
            q, k, v = (torch.randn(1, T, H, D, device="cuda").bfloat16() for _ in range(3))    # conv outputs: dense
            beta = big[..., 3 * H * D:3 * H * D + H]
            g = torch.randn(1, T, H, D, device="cuda").bfloat16()
            A = torch.log(torch.empty(H, device="cuda").uniform_(1, 16))
            dt = torch.empty(H * D, device="cuda").uniform_(-4, 1)
            _, mp0, _, _ = layout([T], 0, q.device)
            outs = [torch.empty_like(x) for x in (q, k, v, g)] + [torch.empty(1, T, H, dtype=torch.bfloat16, device="cuda")]
            nb_t = T * H * D * 2
            r = dict(pack=bw(lambda: pack(mp0, q, k, v, g, beta, A, dt, outs, True), 8 * nb_t + 2 * T * H * 2),
                     gate_beta=bw(lambda: gate_beta(g, beta, A, dt, outs[3], outs[4], True), 2 * nb_t + 2 * T * H * 2),
                     d2d_copy=bw(lambda: outs[0].copy_(q), 2 * nb_t))
            print(f"BENCH T{T} H{H}: " + "  ".join(f"{k_} {u:.1f} us {b:.0f} GB/s" for k_, (u, b) in r.items())
                  + f"  -> pack at {r['pack'][1] / r['d2d_copy'][1]:.2f} x copy BW, gate_beta at {r['gate_beta'][1] / r['d2d_copy'][1]:.2f} x")
