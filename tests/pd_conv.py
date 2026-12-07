"""P + D of the vLLM plugin (ksc/plan/e2e/PD_LEVER.md): $0 gates on any CUDA GPU with vLLM 0.33 (+ fla), and the B200 unit bench.

  python tests/pd_conv.py kernel        e2e/pack_inputs._pack_conv vs vLLM's causal_conv1d_fn (its 3 launches) + _pack, bitwise: q / k / v,
                                        gate z, beta, pad rows and the whole conv-state cache; lengths 1 / 2 / 3 / 4 / odd / > 64, with and
                                        without initial state, B > 1, padded + bucket layouts, dense ('ref:pd') and split subsets (SID),
                                        the deferred state write, the CHECK scale, a null slot, SD / DS (+ spec rows) layouts, H 16 / 32
                                        (TP1 / TP2 row strides), tile configs
  python tests/pd_conv.py onorm         D: vLLM's gated o-norm kernel from our o into core_attn_out == vLLM's copy + in-place o-norm, bitwise
  python tests/pd_conv.py layer         the patched KimiGatedDeltaNetAttention._forward on a stand-in layer + GDN metadata: MODE 'ref'
                                        (vLLM's _forward: its conv, fla) vs 'ref:pd' (our conv + D) bitwise -- core_attn_out, conv and
                                        recurrent caches -- over fresh, continued (chunked prefill: conv state carried) and mixed (split)
                                        steps; CHECK records; P + D off == vLLM's _forward (outputs and the kernel launch list)
  CUTE_DSL_ARCH=sm_100a python tests/pd_conv.py dry
                                        'ours:pd' through the v3 path on a spoofed B200 (CuTe kernels are no-ops): every pack's output
                                        bitwise == 'ours' on vLLM-conv'd rows, the conv cache bitwise == vLLM's conv, over fresh / reuse /
                                        graph / bucket / B > 1 / split calls; the fresh build's deferred state write; CHECK records
  CUTE_DSL_ARCH=sm_100a python tests/pd_conv.py host
                                        host us per layer call of what P + D replaces (vLLM's conv x 3 + patched + copy + in-place
                                        o-norm) vs the P + D path (views + _PD + patched(_pd) + out-of-place o-norm), spoofed B200
  python tests/pd_conv.py bench [--cfgs BM,BN,W;...]
                                        per-layer GPU times on this GPU: vLLM's conv x 3, _pack, _pack_conv per tile config (+ bitwise
                                        once per config); prints 'PD_BEST_CFG=BM,BN,W' (the B200 phase passes it to the e2e run)
Prints one line per check and 'PDCONV <ok>/<n>'; exit 1 on any failure."""
import argparse
import json
import os
import pathlib
import statistics
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "e2e"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402

D = 128
BF = torch.bfloat16


class Res:
    def __init__(self):
        self.rows, self.bad = [], 0

    def check(self, name, ok, detail=""):
        self.rows.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300]))
        self.bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail != "" else ""), flush=True)


def beq(a, b):
    """bitwise equality (bf16 / fp32 / ints)"""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == BF:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


def ndiff(a, b):
    if a.dtype == BF:
        return int((a.view(torch.int16) != b.view(torch.int16)).sum())
    return int((a != b).sum())


def make(lens, H, seed, init="alt", layout="SD", S=3, slots=None, null0=False, dev="cuda", xs=2.0, gs=3.0):
    """one KDA layer's vLLM 0.33 tensors: in_proj rows [T, 3P + H + 128] (q / k / v pre-conv columns, beta), conv1d weight [3P, 1, 4] fp32,
    the conv-state cache (SD: [slots, S, 3P]; DS: [slots, 3P, S]) and its transposed view cs [slots, 3P, S], cache indices (distinct,
    >= 1; null0: sequence 0 on the null block 0), has_initial_state, query_start_loc, raw gate, A_log / dt_bias"""
    g_ = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g_)    # noqa: E731
    T, B, P = sum(lens), len(lens), H * D
    proj = (rn(T, 3 * P + H + D) * xs).to(BF)
    W = (rn(3 * P, 1, 4) * 0.5).float()
    slots = slots or (3 * B + 5)
    if layout == "SD":
        cache = (rn(slots, S, 3 * P) * 2).to(BF)
        cs = cache.transpose(-1, -2)
    else:
        cache = (rn(slots, 3 * P, S) * 2).to(BF)
        cs = cache
    perm = torch.randperm(slots - 1, generator=torch.Generator().manual_seed(seed))[:B] + 1
    cidx = perm.to(torch.int32).to(dev)
    if null0:
        cidx[0] = 0
    hin = {"all": [True] * B, "none": [False] * B, "alt": [i % 2 == 0 for i in range(B)]}[init]
    hinit = torch.tensor(hin, dtype=torch.bool, device=dev)
    qsl = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(B)], dtype=torch.int32, device=dev)
    graw = (rn(1, T, H, D) * gs).to(BF)
    A = torch.log(torch.empty(H, device=dev).uniform_(1, 16, generator=g_))
    dt = torch.empty(P, device=dev).uniform_(-4, 1, generator=g_)
    return types.SimpleNamespace(lens=list(lens), H=H, P=P, T=T, B=B, proj=proj, W=W, W2=W.view(3 * P, 4), cache=cache, layout=layout,
                                 cs=cs, cidx=cidx, hinit=hinit, qsl=qsl, graw=graw, beta=proj[:, 3 * P:3 * P + H].unsqueeze(0), A=A, dt=dt)


def csv_of(X, cache):
    """the transposed conv-state view [slots, 3P, S] of a cache tensor shaped like X.cache"""
    return cache.transpose(-1, -2) if X.layout == "SD" else cache


def pre(X):
    """vLLM's pre-conv q / k / v: [1, T, H, D] views of the in_proj columns"""
    return tuple(x.unflatten(-1, (X.H, D)).unsqueeze(0) for x in X.proj[:, :3 * X.P].split(X.P, dim=-1))


def conv_meta(lens, dev="cuda"):
    """vLLM's GDN prefill conv metadata (no host sync in causal_conv1d_fn)"""
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
    qcpu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(len(lens))], dtype=torch.int32)
    nd, bp, tco = compute_causal_conv1d_metadata(qcpu, device=torch.device(dev))
    return types.SimpleNamespace(nums_dict=nd, batch_ptr=bp, token_chunk_offset_ptr=tco)


def vllm_conv(X, cache, meta=None):
    """vLLM's prefill conv as KimiGatedDeltaNetAttention._forward runs it (3 causal_conv1d_fn calls) on `cache` (advanced in place)"""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    cs, P = csv_of(X, cache), X.P
    out = []
    for i in range(3):
        y = causal_conv1d_fn(X.proj[:, i * P:(i + 1) * P].transpose(0, 1), X.W2[i * P:(i + 1) * P], None, activation="silu",
                             conv_states=cs[:, i * P:(i + 1) * P], has_initial_state=X.hinit, cache_indices=X.cidx,
                             query_start_loc=X.qsl, metadata=meta).transpose(0, 1)
        out.append(y.unflatten(-1, (X.H, D)).unsqueeze(0))
    return out


def conv_args(X, cache, sid=None, os_=None):
    cs, P = csv_of(X, cache), X.P
    return dict(w=tuple(X.W2[i * P:(i + 1) * P] for i in range(3)), cs=tuple(cs[:, i * P:(i + 1) * P] for i in range(3)), cidx=X.cidx,
                hinit=X.hinit, sid=sid, os=os_)


def seq_rows(X, keep):
    """token mask of the sequences `keep` (bool per sequence)"""
    return torch.tensor([kk for n, kk in zip(X.lens, keep) for _ in range(n)], dtype=torch.bool, device=X.proj.device)


# ------------------------------------------------------------------------------------------------------------------------------- kernel
KCASES = [   # name, lens, H, init, layout, S, bucket extra rows
    ("len1 init", [1], 32, "all", "SD", 3, 0), ("len1 fresh", [1], 32, "none", "SD", 3, 0),
    ("len2 init", [2], 32, "all", "SD", 3, 0), ("len2 fresh", [2], 32, "none", "SD", 3, 0),
    ("len3 init", [3], 16, "all", "SD", 3, 0), ("len3 fresh", [3], 16, "none", "SD", 3, 0),
    ("len4 init", [4], 16, "all", "SD", 3, 0), ("len7 alt", [7], 32, "all", "SD", 3, 0),
    ("len64/65/129 H16", [64, 65, 129], 16, "alt", "SD", 3, 0),
    ("B2 [1000, 24] bucket +64", [1000, 24], 32, "alt", "SD", 3, 64),
    ("short mix DS spec-rows", [1, 2, 3, 7, 300, 1], 16, "alt", "DS", 4, 0),
    ("mixu8k fresh", [3000, 2048, 1200, 900, 600, 300, 100, 44], 32, "none", "SD", 3, 0),
    ("mixu8k init", [3000, 2048, 1200, 900, 600, 300, 100, 44], 32, "all", "SD", 3, 0),
    ("8100 init bucket 8192", [8100], 32, "all", "SD", 3, 64),
    ("TP2 strides H16 [2048, 5]", [2048, 5], 16, "alt", "SD", 3, 0),
    ("extreme x64 / gate x100 [300, 2]", [300, 2], 32, "alt", "SD", 3, 0),
]
KSCALE = {"extreme x64 / gate x100 [300, 2]": (128.0, 300.0)}      # x / gate scales of a case (default 2 / 3)
CFGS = [(64, 512, 4, 2), (16, 256, 4), (64, 1024, 8, 2), (32, 512, 4, 4), (16, 256, 2, 2), (4, 128, 4, 2), (128, 512, 4, 1), (8, 256, 4),
        (64, 256, 8), (16, 1024, 8)]    # 4 values: _pack_conv2 (BM, BN, warps, U), the default first; 3 values: the first _pack_conv


def kernel_case(R, name, lens, H, init, layout, S, extra, cfg, seed, full=True):
    import pack_inputs as PK
    xs, gs = KSCALE.get(name, (2.0, 3.0))
    X = make(lens, H, seed, init=init, layout=layout, S=S, xs=xs, gs=gs)
    dev = X.proj.device
    q, k, v = pre(X)
    cache_r = X.cache.clone()
    qr, kr, vr = vllm_conv(X, cache_r)
    plens = [-(-n // 64) * 64 for n in lens]
    plens[-1] += extra
    _, mp, idx, _ = PK.layout(lens, 64, dev, plens=plens)
    Tp = sum(plens)
    tag = f"{name} H{H} cfg {cfg}"
    # (1) v3 layout: pack_conv(x) == pack(conv(x)) on all five buffers, pad rows included; conv cache == vLLM's
    blk = PK.to_dev(PK.conv_blocks(lens, plens, cfg[0]), dev)
    own = [torch.empty(1, Tp, H, D, dtype=BF, device=dev) for _ in range(4)] + [torch.empty(1, Tp, H, dtype=BF, device=dev)]
    ref = [torch.empty_like(x) for x in own]
    cache_o = X.cache.clone()
    PK.pack_conv(blk, q, k, v, X.graw, X.beta, X.A, X.dt, own, conv_args(X, cache_o), remap=True, cfg=cfg)
    PK.pack(mp, qr, kr, vr, X.graw, X.beta, X.A, X.dt, ref, remap=True)
    torch.cuda.synchronize()
    bad = [nm for nm, a, b in zip("qkvzb", own, ref) if not beq(a, b)]
    R.check(f"{tag}: pack_conv == pack(vLLM conv) (q k v z beta, pad rows)", not bad,
            f"differ: {bad} " + " ".join(f"{nm}:{ndiff(a, b)}" for nm, a, b in zip("qkvzb", own, ref)) if bad else f"Tp {Tp}")
    R.check(f"{tag}: conv cache == vLLM's (whole cache)", beq(cache_o, cache_r), f"{ndiff(cache_o, cache_r)} elements differ")
    if not full:
        return
    # (2) deferred write (a fresh build): rows without the state write leave the cache as it was; the state-only launch completes it
    cache_d = X.cache.clone()
    own_d = [torch.empty_like(x) for x in own]
    PK.pack_conv(blk, q, k, v, X.graw, X.beta, X.A, X.dt, own_d, conv_args(X, cache_d), remap=True, cfg=cfg, wstate=False)
    torch.cuda.synchronize()
    ok1 = beq(cache_d, X.cache) and all(beq(a, b) for a, b in zip(own_d, ref))
    PK.pack_conv(blk, q, k, v, None, None, None, None, own_d[:3], conv_args(X, cache_d), remap=False, cfg=cfg, wstate=True, rows=False)
    torch.cuda.synchronize()
    R.check(f"{tag}: deferred state write (rows first: cache untouched; then state-only == vLLM's)", ok1 and beq(cache_d, cache_r))
    # (3) dense ('ref:pd'): conv-only rows == vLLM's conv outputs; CHECK scale 1024 == vLLM's x 1024
    blkd = PK.to_dev(PK.conv_blocks(lens, lens, cfg[0]), dev)
    for os_ in (None, 1024.0):
        cache_e = X.cache.clone()
        out = [torch.empty(1, X.T, H, D, dtype=BF, device=dev) for _ in range(3)]
        PK.pack_conv(blkd, q, k, v, None, None, None, None, out, conv_args(X, cache_e, os_=os_), remap=False, cfg=cfg)
        torch.cuda.synchronize()
        want = [x * os_ for x in (qr, kr, vr)] if os_ else (qr, kr, vr)
        R.check(f"{tag}: dense conv-only{' x1024' if os_ else ''} == vLLM's conv{' x1024' if os_ else ''}; cache",
                all(beq(a, b.contiguous()) for a, b in zip(out, want)) and beq(cache_e, cache_r))
    # (4) split subsets: short sequences (<= 3 tokens) dense by their source rows + SID; the long ones by a take() + SID in the padded
    #     layout; together the cache == vLLM's
    short = [i for i, n in enumerate(lens) if n <= 3]
    long_ = [i for i, n in enumerate(lens) if n > 3]
    if short and long_:
        offs = [0]
        for n in lens:
            offs.append(offs[-1] + n)
        cache_s = X.cache.clone()
        ls = [lens[i] for i in short]
        blks = PK.to_dev(PK.conv_blocks(ls, ls, cfg[0], src_starts=[offs[i] for i in short]), dev)
        outs = [torch.empty(1, sum(ls), H, D, dtype=BF, device=dev) for _ in range(3)]
        sid_s = torch.tensor(short, dtype=torch.int32, device=dev)
        PK.pack_conv(blks, q, k, v, None, None, None, None, outs, conv_args(X, cache_s, sid=sid_s), remap=False, cfg=cfg)
        tok_s = torch.tensor([t for i in short for t in range(offs[i], offs[i + 1])], dtype=torch.int64, device=dev)
        tok_l = torch.tensor([t for i in long_ for t in range(offs[i], offs[i + 1])], dtype=torch.int64, device=dev)
        ll = [lens[i] for i in long_]
        pl = [-(-n // 64) * 64 for n in ll]
        ql, kl, vl = (x.index_select(1, tok_l) for x in (q, k, v))
        _, mpl, _, _ = PK.layout(ll, 64, dev, plens=pl)
        blkl = PK.to_dev(PK.conv_blocks(ll, pl, cfg[0]), dev)
        own_l = [torch.empty(1, sum(pl), H, D, dtype=BF, device=dev) for _ in range(4)] + [torch.empty(1, sum(pl), H, dtype=BF, device=dev)]
        ref_l = [torch.empty_like(x) for x in own_l]
        sid_l = torch.tensor(long_, dtype=torch.int32, device=dev)
        gl, bl = X.graw.index_select(1, tok_l), X.beta.index_select(1, tok_l)
        PK.pack_conv(blkl, ql, kl, vl, gl, bl, X.A, X.dt, own_l, conv_args(X, cache_s, sid=sid_l), remap=True, cfg=cfg)
        PK.pack(mpl, *(x.index_select(1, tok_l) for x in (qr, kr, vr)), gl, bl, X.A, X.dt, ref_l, remap=True)
        torch.cuda.synchronize()
        ok_s = all(beq(a, b.index_select(1, tok_s)) for a, b in zip(outs, (qr, kr, vr)))
        ok_l = all(beq(a, b) for a, b in zip(own_l, ref_l))
        R.check(f"{tag}: split subsets (short dense + long padded, SID): rows == vLLM's; cache", ok_s and ok_l and beq(cache_s, cache_r),
                f"short {ok_s} long {ok_l} cache {ndiff(cache_s, cache_r)}")


def gate_kernel(a):
    R = Res()
    torch.manual_seed(0)
    for i, (name, lens, H, init, layout, S, extra) in enumerate(KCASES):
        kernel_case(R, name, lens, H, init, layout, S, extra, CFGS[0], seed=10 + i)
    for j, cfg in enumerate(CFGS[1:]):            # tile configs: the per-element math is config-free (bitwise either way)
        for i in (0, 2, 8, 10, 12, 15):
            name, lens, H, init, layout, S, extra = KCASES[i]
            kernel_case(R, name, lens, H, init, layout, S, extra, cfg, seed=100 + 7 * j + i, full=(i == 10))
    # null slot (cache index 0 = vLLM's null block): vLLM skips that sequence (no output, no state); ours: no state read / write; the
    # other sequences bitwise
    import pack_inputs as PK
    X = make([5, 300, 2], 16, 77, init="all", null0=True)
    dev = X.proj.device
    q, k, v = pre(X)
    cache_r = X.cache.clone()
    qr, kr, vr = vllm_conv(X, cache_r)
    cache_o = X.cache.clone()
    out = [torch.empty(1, X.T, 16, D, dtype=BF, device=dev) for _ in range(3)]
    PK.pack_conv(PK.to_dev(PK.conv_blocks(X.lens, X.lens, 16), dev), q, k, v, None, None, None, None, out, conv_args(X, cache_o),
                 remap=False)
    torch.cuda.synchronize()
    keep = seq_rows(X, [False, True, True])
    R.check("null slot: cache (incl. the null row 0) == vLLM's; the other sequences' rows == vLLM's", beq(cache_o, cache_r) and all(
        beq(a[:, keep], b[:, keep].contiguous()) for a, b in zip(out, (qr, kr, vr))))
    return R


# ------------------------------------------------------------------------------------------------------------------------------- onorm
def norm_module(H=None):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
    with set_current_vllm_config(VllmConfig()):     # a CustomOp needs a config at construction
        nm = FusedRMSNormGated(D, activation="sigmoid").cuda()
    nm.weight.data.uniform_(0.5, 1.5)
    nm._forward_method = nm.forward_cuda           # vLLM's eager (enforce_eager) dispatch; outside a vLLM config the default may differ
    return nm


def gate_onorm(a):
    import vllm_kda as VK
    R = Res()
    nm = norm_module()
    g_ = torch.Generator(device="cuda").manual_seed(3)
    for n, H, strided in ((1000, 32, False), (8192, 16, False), (77, 8, True), (1, 32, False)):
        o = torch.randn(1, n, H, D, device="cuda", generator=g_).to(BF)
        gp = torch.randn(n, H * D + (64 if strided else 0), device="cuda", generator=g_).to(BF)[:, :H * D]
        g2 = gp.unflatten(-1, (H, D))
        c1 = torch.empty(1, n, H, D, dtype=BF, device="cuda")
        c1[0, :n] = o[0, :n]
        c1.copy_(nm(c1, g2))
        c2 = torch.empty(1, n, H, D, dtype=BF, device="cuda")
        ok_ = VK._onorm_ok(types.SimpleNamespace(o_norm=nm), o, g2, c2, n)
        VK._onorm_into(nm, o, g2, c2)
        torch.cuda.synchronize()
        R.check(f"o-norm out of place == copy + in place: n {n} H {H}{' strided g' if strided else ''}", ok_ and beq(c1, c2),
                f"eligible {ok_}, {ndiff(c1, c2)} differ")
    return R


# ------------------------------------------------------------------------------------------------------------------------------- layer
def gdn_meta(lens, X, decodes):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    cm = conv_meta(lens)
    nd = sum(decodes)
    return GDNAttentionMetadata(num_prefills=len(lens) - nd, num_prefill_tokens=sum(n for n, d in zip(lens, decodes) if not d),
                                num_decodes=nd, num_decode_tokens=nd, num_spec_decodes=0, num_spec_decode_tokens=0,
                                num_actual_tokens=sum(lens), has_initial_state=X.hinit, non_spec_query_start_loc=X.qsl,
                                non_spec_state_indices_tensor=X.cidx, nums_dict=cm.nums_dict, batch_ptr=cm.batch_ptr,
                                token_chunk_offset_ptr=cm.token_chunk_offset_ptr)


class Layer:
    """the attributes of KimiGatedDeltaNetAttention that its _forward reads (vLLM 0.33)"""

    def __init__(self, X, rec, nm, prefix="model.layers.1.self_attn"):
        self.prefix, self.conv_size, self.head_dim = prefix, 4, D
        self.local_num_heads, self.local_projection_size = X.H, X.P
        self.conv1d = types.SimpleNamespace(weight=X.W, bias=None)
        self.kv_cache = (X.cache, rec)
        self.A_log = X.A
        self.dt_bias = X.dt
        self.gate_lower_bound = None
        self.o_norm = nm


def layer_step(VK, KM, fwd, X, rec, nm, g2, m, mode, check=False):
    """one layer call of `fwd` (vLLM's _forward or the patched one) in MODE `mode` on copies of the caches -> (core_attn_out, caches)"""
    L = Layer(X, rec, nm)
    L.kv_cache = (X.cache.clone(), rec.clone())
    VK.MODE, VK.CHECK = mode, check
    cao = torch.empty(1, X.T, X.H, D, dtype=BF, device="cuda")
    fc = types.SimpleNamespace(attn_metadata={L.prefix: m})
    old = KM.get_forward_context
    KM.get_forward_context = lambda: fc
    try:
        with torch.inference_mode():
            fwd(L, mixed_qkv=X.proj[:, :3 * X.P], g1=X.graw, g2=g2, beta=X.beta, core_attn_out=cao)
    finally:
        KM.get_forward_context = old
        VK.CHECK = False
    torch.cuda.synchronize()
    return cao, L.kv_cache[0], L.kv_cache[1]


def gate_layer(a):
    import vllm_kda as VK
    import vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn as KM
    R = Res()
    VK.install()
    R.check("install: KimiGatedDeltaNetAttention._forward patched", VK._PD_ORIG[0] is not None and getattr(
        KM.KimiGatedDeltaNetAttention._forward, "_kda_pd", False))
    raw = VK._PD_ORIG[0][1].__wrapped__
    pfwd = KM.KimiGatedDeltaNetAttention._forward
    nm = norm_module()
    cases = [   # name, lens, H, init, decode flags (1-token sequences that are running decodes; None: none)
        ("fresh 300 H16", [300], 16, "none", None),
        ("continued 200 H16 (chunked prefill: conv state carried)", [200], 16, "all", None),
        ("B3 [129, 5, 2] H32 alt", [129, 5, 2], 32, "alt", None),
        ("mixed: 8 decodes + 300 H16 (split)", [1] * 8 + [300], 16, "all", [True] * 8 + [False]),
        ("mixed: interleaved [1, 300, 1, 1, 200, 1] H32 (split)", [1, 300, 1, 1, 200, 1], 32, "all", [True, False, True, True, False, True]),
        ("tiny split [2, 1] H16", [2, 1], 16, "all", [False, True]),
        ("all short [1, 1] + a 1-token prompt (vLLM's op on the whole call)", [1, 1], 16, "alt", [True, False]),
        ("pure decode step [1, 1] (vLLM's decode path, P + D not taken)", [1, 1], 16, "all", [True, True]),
    ]
    stats0 = dict(VK.STATS)
    for i, (name, lens, H, init, dec) in enumerate(cases):
        X = make(lens, H, 500 + i, init=init)
        X.graw = (X.graw.float() * 0.15).clamp(-3, 1.5).to(BF)            # weak gates: the clamped ref path sees no clamp
        rec = 0.1 * torch.randn(X.cache.shape[0], H, D, D, device="cuda")
        g2 = torch.randn(X.T, X.P, device="cuda").to(BF).unflatten(-1, (H, D))
        dec = dec or [False] * len(lens)
        m = gdn_meta(lens, X, dec)
        want = 1 if m.num_prefills > 0 else 0
        o1, c1, r1 = layer_step(VK, KM, raw, X, rec, nm, g2, m, "ref")
        n0 = VK.STATS.get("pd_calls", 0)
        o2, c2, r2 = layer_step(VK, KM, pfwd, X, rec, nm, g2, m, "ref:pd")
        took = VK.STATS.get("pd_calls", 0) - n0
        R.check(f"layer {name}: ref:pd == ref (core_attn_out, conv cache, recurrent cache) bitwise", took == want and beq(o1, o2) and beq(
            c1, c2) and beq(r1, r2), f"pd calls {took}/{want}, diffs o {ndiff(o1, o2)} conv {ndiff(c1, c2)} rec {ndiff(r1, r2)}")
        o3, c3, r3 = layer_step(VK, KM, pfwd, X, rec, nm, g2, m, "ref")
        R.check(f"layer {name}: P + D off (MODE ref through the patched _forward) == vLLM's _forward", beq(o1, o3) and beq(c1, c3) and beq(
            r1, r3))
        if want and (len(lens) == 1 or i == 3):  # CHECK records of 'ref:pd' (scale 1 and 1024)
            for s in (1.0, 1024.0):
                VK.CHECK_SCALE = s
                k0 = len(VK.STATS["check"])
                layer_step(VK, KM, pfwd, X, rec, nm, g2, m, "ref:pd", check=True)
                VK.CHECK_SCALE = 1.0
                ch = VK.STATS["check"][k0:]
                pdr = [c for c in ch if "pd_qkv_ndiff" in c]
                R.check(f"layer {name}: CHECK x{s:g} records pd_qkv_ndiff 0, pd_state_ndiff 0, covered", bool(pdr) and all(
                    c["pd_qkv_ndiff"] == 0 and c["pd_state_ndiff"] == 0 and c["pd_cover"] for c in pdr),
                    [{k_: c.get(k_) for k_ in ("pd_qkv_ndiff", "pd_state_ndiff", "pd_cover", "pd_taps", "o_rel")} for c in pdr])
    # vLLM's own prefill (MODE vllm, its Triton chunk op) vs ref:pd: the same conv / norm, the fla vs vLLM op difference only
    X = make([300], 16, 900, init="all")
    X.graw = (X.graw.float() * 0.15).clamp(-3, 1.5).to(BF)
    rec = 0.1 * torch.randn(X.cache.shape[0], 16, D, D, device="cuda")
    g2 = torch.randn(X.T, X.P, device="cuda").to(BF).unflatten(-1, (16, D))
    m = gdn_meta([300], X, [False])
    o1, c1, r1 = layer_step(VK, KM, raw, X, rec, nm, g2, m, "vllm")
    o2, c2, r2 = layer_step(VK, KM, pfwd, X, rec, nm, g2, m, "ref:pd")
    rel = float((o1.float() - o2.float()).norm() / o1.float().norm())
    R.check("layer: vLLM's own prefill vs ref:pd: conv cache bitwise, o rel < 1e-2", beq(c1, c2) and rel < 1e-2, f"o rel {rel:.2e}")
    # kernel launch list: P + D off through the patched _forward == vLLM's _forward
    from torch.profiler import ProfilerActivity, profile

    def kernels(fwd, mode):
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            layer_step(VK, KM, fwd, X, rec, nm, g2, m, mode)
        return [e.name for e in p.events() if e.device_type.name == "CUDA"]
    ka, kb = kernels(raw, "ref"), kernels(pfwd, "ref")
    R.check("launch list: P + D off (patched _forward, MODE ref) == vLLM's _forward", ka == kb, f"{len(ka)} vs {len(kb)} kernels")
    kc = kernels(pfwd, "ref:pd")
    conv_a = sum("causal_conv1d" in x for x in ka)
    conv_c = sum("causal_conv1d" in x for x in kc)
    dtod_a, dtod_c = (sum("Memcpy DtoD" in x for x in kk) for kk in (ka, kc))
    R.check("launch list: ref:pd has no vLLM conv launch (ref has 3), _pack_conv instead, one DtoD fewer (D: the output copy)",
            conv_a == 3 and conv_c == 0 and sum("_pack_conv" in x for x in kc) >= 1 and dtod_c == dtod_a - 1,
            f"conv {conv_a} -> {conv_c}; DtoD {dtod_a} -> {dtod_c}; pd kernels "
            f"{[x for x in kc if 'pack_conv' in x or 'layer_norm' in x][:6]}")
    R.check("no plugin errors", not VK.STATS["errors"], VK.STATS["errors"][:3])
    # preconditions: an unsupported layer (conv width 3 -> not taken) and a layer whose fields raise (no conv_size) run
    # vLLM's own _forward, bitwise == MODE ref through vLLM's function; the second records one 'pd take' error and writes nothing
    for tag, mut in (("conv_size 3 (not taken)", lambda L: setattr(L, "conv_size", 3)),
                     ("missing layer field (raises -> vLLM's _forward)", lambda L: delattr(L, "conv_size"))):
        Xw = make([300], 16, 950, init="all")
        Xw.graw = (Xw.graw.float() * 0.15).clamp(-3, 1.5).to(BF)
        recw = 0.1 * torch.randn(Xw.cache.shape[0], 16, D, D, device="cuda")
        g2w = torch.randn(Xw.T, Xw.P, device="cuda").to(BF).unflatten(-1, (16, D))
        mw = gdn_meta([300], Xw, [False])
        o1, c1, r1 = layer_step(VK, KM, raw, Xw, recw, nm, g2w, mw, "ref")
        L0 = Layer.__init__
        e0, n0 = len(VK.STATS["errors"]), VK.STATS.get("pd_calls", 0)

        def init2(self, *a_, _m=mut, **k_):
            L0(self, *a_, **k_)
            _m(self)
        Layer.__init__ = init2
        try:
            o2, c2, r2 = layer_step(VK, KM, pfwd, Xw, recw, nm, g2w, mw, "ref:pd")
        finally:
            Layer.__init__ = L0
        errs = VK.STATS["errors"][e0:]
        R.check(f"layer precondition: {tag}: vLLM's _forward ran, bitwise == ref, no P + D call", VK.STATS.get("pd_calls", 0) == n0 and beq(
            o1, o2) and beq(c1, c2) and beq(r1, r2) and len(errs) == (1 if "raises" in tag else 0), errs[:2])
        del VK.STATS["errors"][e0:]
    # length gate (KDA_PLUGIN_PD_TMAX): a call above T_max runs vLLM's _forward -- no P + D call, bitwise == ref, the same kernel launch
    # list as vLLM's _forward; the padded-token count from vLLM's CPU conv metadata
    Xt = make([300], 16, 960, init="all")
    Xt.graw = (Xt.graw.float() * 0.15).clamp(-3, 1.5).to(BF)
    rect = 0.1 * torch.randn(Xt.cache.shape[0], 16, D, D, device="cuda")
    g2t = torch.randn(Xt.T, Xt.P, device="cuda").to(BF).unflatten(-1, (16, D))
    mt = gdn_meta([300], Xt, [False])
    tmax0 = VK.PD_TMAX
    try:
        VK.PD_TMAX = 256                     # 300 tokens pad to 320 > 256
        n0, s0 = VK.STATS.get("pd_calls", 0), VK.STATS.get("pd_tmax_skip", 0)
        o1, c1, r1 = layer_step(VK, KM, raw, Xt, rect, nm, g2t, mt, "ref")
        o2, c2, r2 = layer_step(VK, KM, pfwd, Xt, rect, nm, g2t, mt, "ref:pd")
        took, skip = VK.STATS.get("pd_calls", 0) - n0, VK.STATS.get("pd_tmax_skip", 0) - s0
        R.check("length gate: 320 padded tokens > T_max 256 -> vLLM's _forward, bitwise == ref, no P + D call", took == 0 and skip == 1 and beq(
            o1, o2) and beq(c1, c2) and beq(r1, r2), f"pd calls {took}, tmax skips {skip}")

        def klist(fwd, mode):
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as p_:
                layer_step(VK, KM, fwd, Xt, rect, nm, g2t, mt, mode)
            return [e.name for e in p_.events() if e.device_type.name == "CUDA"]
        ka_, kb_ = klist(raw, "ref"), klist(pfwd, "ref:pd")
        R.check("length gate: launch list above T_max == vLLM's _forward (MODE ref)", ka_ == kb_, f"{len(ka_)} vs {len(kb_)} kernels")
        VK.PD_TMAX = 320                     # == the padded tokens: taken
        n0 = VK.STATS.get("pd_calls", 0)
        o3, c3, r3 = layer_step(VK, KM, pfwd, Xt, rect, nm, g2t, mt, "ref:pd")
        R.check("length gate: 320 padded tokens <= T_max 320 -> P + D, bitwise == ref", VK.STATS.get("pd_calls", 0) - n0 == 1 and beq(
            o1, o3) and beq(c1, c3) and beq(r1, r3))
    finally:
        VK.PD_TMAX = tmax0
    lens_m = [1, 1, 65, 300, 7]
    Xm = make(lens_m, 16, 961, init="all")
    tp = VK._pd_padded_tokens(gdn_meta(lens_m, Xm, [True, True, False, False, False]))
    R.check("length gate: padded tokens from vLLM's conv metadata = sum of lens rounded up to 64", tp == sum(-(-n // 64) * 64 for n in lens_m),
            tp)
    print("STATS delta:", {k_: VK.STATS[k_] - stats0.get(k_, 0) for k_ in VK.STATS if isinstance(VK.STATS[k_], int)
                           and VK.STATS[k_] != stats0.get(k_, 0)}, flush=True)
    return R


# ------------------------------------------------------------------------------------------------------------------------------- dry
def spoof_setup():
    from kda_b200 import jit
    jit.install()
    from triton.runtime import driver        # Triton (pack, vLLM's ops) builds for the real GPU; the CuTe stack for the spoofed B200
    cap = tuple(torch.cuda.get_device_capability())
    driver.active.get_device_capability = lambda d=None, _c=cap: _c
    jit.spoof_b200()
    jit.install_hook("check")
    return jit


def gate_dry(a):
    import vllm_kda as VK
    import pack_inputs as PK
    import vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn as KM
    VK.install()
    from vllm.models.kimi_k3.nvidia.ops.third_party import kda as _KO  # noqa: F401  the split's op module
    spoof_setup()
    R = Res()
    rec_ = []                                  # every pack / pack_conv call's outputs (cloned right after it)
    p0, pc0 = PK.pack, PK.pack_conv

    def wpack(mp, *a_, **k_):
        p0(mp, *a_, **k_)
        rec_.append(("pack", [x.clone() for x in a_[7]]))

    def wpc(blk, q, k, v, g, beta, A, dt, out, conv, **k_):
        pc0(blk, q, k, v, g, beta, A, dt, out, conv, **k_)
        if k_.get("rows", True):
            rec_.append(("pc", [x.clone() for x in out]))
    r20 = getattr(PK, "run2", None)

    def wrun2(P, *a_, **k_):                   # KDA_PLUGIN_LEAN=1: the plugin's pack launch (its routed call's 5 buffers = pack's out)
        r20(P, *a_, **k_)
        rec_.append(("pack", [x.clone() for x in P["own"][:5]]))
    PK.pack, PK.pack_conv = wpack, wpc
    if r20 is not None:
        PK.run2 = wrun2
    cases = [("H32 B1 8192", [8192], 32, "all"), ("H32 B1 8100 (bucket)", [8100], 32, "all"), ("H16 B1 2000", [2000], 16, "none"),
             ("H32 mixu8k", [3000, 2048, 1200, 900, 600, 300, 100, 44], 32, "none"),
             ("H32 split 16 decodes + 2040", [1] * 16 + [2040], 32, "all"), ("H16 B2 [13, 8115]", [13, 8115], 16, "alt")]
    for i, (name, lens, H, init) in enumerate(cases):
        X = make(lens, H, 700 + i, init=init)
        q, k, v = pre(X)
        h0 = 0.1 * torch.randn(X.B, H, D, D, device="cuda")
        VK.reset()
        paths = []
        for rep in range(3):                   # fresh -> reuse (+ capture) -> graph; P + D first (its fresh build defers the state)
            del rec_[:]
            cache_o = X.cache.clone()
            ctx = VK._PD(KM, X.proj[:, :3 * X.P], X.P, H, X.W2, csv_of(X, cache_o), X.hinit, X.cidx, X.qsl, None)
            VK.MODE = "ours:pd"
            with torch.inference_mode():
                VK.patched(q, k, v, X.graw, X.beta, X.A, X.dt, initial_state=h0.clone(), output_final_state=True,
                           use_qk_l2norm_in_kernel=True, cu_seqlens=X.qsl, _pd=ctx)
            torch.cuda.synchronize()
            paths.append(VK.STATS.get("path"))
            pcs = [r for r in rec_ if r[0] == "pc"]
            del rec_[:]
            cache_r = X.cache.clone()
            qr, kr, vr = vllm_conv(X, cache_r)
            VK.MODE = "ours"
            with torch.inference_mode():
                VK.patched(qr, kr, vr, X.graw, X.beta, X.A, X.dt, initial_state=h0.clone(), output_final_state=True,
                           use_qk_l2norm_in_kernel=True, cu_seqlens=X.qsl)
            torch.cuda.synchronize()
            ref_packs = [r for r in rec_ if r[0] == "pack"]
            long_ok = len(ref_packs) == 1 and len(pcs) >= 1 and all(beq(x, y) for x, y in zip(pcs[0][1], ref_packs[0][1]))
            short_ok = True
            if len(pcs) == 2:                  # the split's short rows (dense, short-token order) vs vLLM's conv rows
                sp = VK._split_plan(lens, X.T)
                ti = VK._dev(sp, "tok_s", X.proj.device)
                short_ok = all(beq(x, y.index_select(1, ti)) for x, y in zip(pcs[1][1], (qr, kr, vr)))
            R.check(f"dry {name} rep {rep}: ours:pd packs == ours's pack on vLLM's conv; split short rows; conv cache == vLLM's",
                    long_ok and short_ok and ctx.done and beq(cache_o, cache_r),
                    f"packs {len(ref_packs)}/{len(pcs)} long {long_ok} short {short_ok} cache {ndiff(cache_o, cache_r)} "
                    f"path {paths[-1]}")
        R.check(f"dry {name}: paths fresh -> reuse/graph", paths[0] == "fresh" and paths[-1] in ("graph", "eager-reuse")
                or len(lens) > 1, paths)
        # CHECK records (the plugin's own bitwise check of what the call consumed)
        cache_o = X.cache.clone()
        ctx = VK._PD(KM, X.proj[:, :3 * X.P], X.P, H, X.W2, csv_of(X, cache_o), X.hinit, X.cidx, X.qsl, None)
        VK.MODE, VK.CHECK = "ours:pd", True
        k0 = len(VK.STATS["check"])
        with torch.inference_mode():
            VK.patched(q, k, v, X.graw, X.beta, X.A, X.dt, initial_state=h0.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True,
                       cu_seqlens=X.qsl, _pd=ctx)
        VK.CHECK = False
        ch = [c for c in VK.STATS["check"][k0:] if "pd_qkv_ndiff" in c]
        R.check(f"dry {name}: CHECK pd_qkv_ndiff 0, pd_state_ndiff 0, covered", bool(ch) and all(
            c["pd_qkv_ndiff"] == 0 and c["pd_state_ndiff"] == 0 and c["pd_cover"] for c in ch),
            [{k_: c.get(k_) for k_ in ("pd_qkv_ndiff", "pd_state_ndiff", "pd_cover", "pd_taps", "path")} for c in ch])
    # a fresh build defers the state write: the state-only launch ran (pd_state_deferred) and no error left the cache half-written
    R.check("dry: fresh builds deferred their conv-state write", VK.STATS.get("pd_state_deferred", 0) >= 1, VK.STATS.get("pd_state_deferred"))
    R.check("dry: no plugin errors", not VK.STATS["errors"], VK.STATS["errors"][:3])
    PK.pack, PK.pack_conv = p0, pc0
    if r20 is not None:
        PK.run2 = r20
    return R


# ------------------------------------------------------------------------------------------------------------------------------- host
def gate_host(a):
    """host us per layer call (perf_counter around the enqueue, synchronised between calls; spoofed B200 = CuTe no-ops) of what P + D
    replaces: 'ours' = vLLM's conv x 3 + patched (v3, graph path) + the output copy + vLLM's in-place o-norm; 'ours:pd' = _pd_take's
    views / _PD + patched(_pd) (_pack_conv) + D's out-of-place o-norm.  The P + D model's host term (chunk2k / mixed steps)."""
    import time
    import vllm_kda as VK
    import vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn as KM
    VK.install()
    spoof_setup()
    R = Res()
    nm = norm_module()
    for lens, H in (([2048], 32), ([8192], 32), ([1024, 600, 300, 100], 32)):
        X = make(lens, H, 33, init="all")
        meta = conv_meta(lens)
        h0 = 0.1 * torch.randn(X.B, H, D, D, device="cuda")
        g2 = torch.randn(X.T, X.P, device="cuda").to(BF).unflatten(-1, (H, D))
        cao = torch.empty(1, X.T, H, D, dtype=BF, device="cuda")
        P = X.P

        def side_ours():
            qr, kr, vr = vllm_conv(X, X.cache, meta)
            o, f = VK.patched(qr, kr, vr, X.graw, X.beta, X.A, X.dt, initial_state=h0, output_final_state=True,
                              use_qk_l2norm_in_kernel=True, cu_seqlens=X.qsl)
            cao[0, :X.T] = o[0, :X.T]
            cao.copy_(nm(cao, g2))

        def side_pd():
            W = X.W
            cs = csv_of(X, X.cache)
            ctx = VK._PD(KM, X.proj[:, :3 * P], P, H, W.view(W.size(0), W.size(2)), cs, X.hinit, X.cidx, X.qsl, meta)
            q, k, v = (x.unflatten(-1, (H, D)).unsqueeze(0) for x in X.proj[:, :3 * P].split(P, dim=-1))
            o, f = VK.patched(q, k, v, X.graw, X.beta, X.A, X.dt, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True,
                              cu_seqlens=X.qsl, _pd=ctx)
            VK._onorm_into(nm, o, g2, cao)
        res = {}
        lens0, VK._lens = VK._lens, (lambda cu, T, _l=list(lens): _l)   # vLLM: one host read per step (forward-context cache), not per layer
        with torch.inference_mode():
            for name, fn in (("ours", side_ours), ("ours:pd", side_pd)) * 2:
                VK.MODE = name
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(a.reps * 5):
                    t0 = time.perf_counter()
                    fn()
                    ts.append((time.perf_counter() - t0) * 1e6)
                    torch.cuda.synchronize()
                res[name] = round(statistics.median(ts), 1)
        VK._lens = lens0
        row = dict(lens=lens if len(lens) < 5 else len(lens), H=H, host_us=res, pd_minus_ours_us=round(res["ours:pd"] - res["ours"], 1),
                   path=VK.STATS.get("path"))
        print(json.dumps(row), flush=True)
        R.check(f"host {lens} H{H}: both sides ran (graph path)", VK.STATS.get("path") in ("graph", "eager-reuse") and not VK.STATS["errors"],
                VK.STATS["errors"][-2:])
    return R


# ------------------------------------------------------------------------------------------------------------------------------- bench
def gate_bench(a):
    import pack_inputs as PK
    R = Res()
    cfgs = [tuple(int(y) for y in x.split(",")) for x in a.cfgs.split(";") if x]
    cells = [("H32 8192", [8192], 32), ("H32 16384", [16384], 32), ("H32 mixu8k", [3000, 2048, 1200, 900, 600, 300, 100, 44], 32),
             ("H16 8192", [8192], 16), ("H32 2048", [2048], 32)]
    if a.cells:                                  # e.g. 'H32 8192,H32 16384' (the short box U) or 'proxy': L2-resident small cells
        if a.cells == "proxy":                   # (5090: compute-bound like the B200's DRAM-rich regime; compare kernels, not to B200)
            cells = [("H32 512 (L2)", [512], 32), ("H32 1024 (L2)", [1024], 32), ("H32 B4 [256, 200, 40, 24] (L2)", [256, 200, 40, 24], 32)]
        else:
            want = a.cells.split(",")
            cells = [c for c in cells if c[0] in want]
    ev = lambda: torch.cuda.Event(enable_timing=True)   # noqa: E731

    def t_us(fn, reps=a.reps):
        """GPU us per call: `reps` calls captured in one CUDA graph, replayed 5 times (no host launch cost in the number; the plugin
        launches the pack eagerly, but on the box the GPU-bound layer hides that host time); eager timing if capture fails"""
        fn()
        torch.cuda.synchronize()
        gr = None
        try:
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                fn()
            torch.cuda.current_stream().wait_stream(s_)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for _ in range(reps):
                    fn()
        except Exception as ex:  # noqa: BLE001
            print(f"bench: graph capture failed ({type(ex).__name__}), eager timing", flush=True)
            gr = None
        torch.cuda.synchronize()
        res = []
        for _ in range(5):
            e0, e1 = ev(), ev()
            e0.record()
            if gr is not None:
                gr.replay()
            else:
                for _ in range(reps):
                    fn()
            e1.record()
            torch.cuda.synchronize()
            res.append(e0.elapsed_time(e1) * 1e3 / reps)
        if gr is not None:
            gr.reset()
        return statistics.median(res)
    tot = {c: 0.0 for c in cfgs}
    okc = {c: True for c in cfgs}
    out_rows = []
    for name, lens, H in cells:
        X = make(lens, H, 1, init="all")
        dev = X.proj.device
        meta = conv_meta(lens)
        q, k, v = pre(X)
        cache = X.cache.clone()
        cr = X.cache.clone()
        qr, kr, vr = vllm_conv(X, cr, meta)
        plens = [-(-n // 64) * 64 for n in lens]
        _, mp, _, _ = PK.layout(lens, 64, dev, plens=plens)
        Tp = sum(plens)
        own = [torch.empty(1, Tp, H, D, dtype=BF, device=dev) for _ in range(4)] + [torch.empty(1, Tp, H, dtype=BF, device=dev)]
        row = dict(cell=name, gpu=torch.cuda.get_device_name(), T=X.T, H=H)
        row["vllm_conv3_us"] = round(t_us(lambda: vllm_conv(X, cache, meta)), 2)
        row["pack_us"] = round(t_us(lambda: PK.pack(mp, qr, kr, vr, X.graw, X.beta, X.A, X.dt, own, remap=True)), 2)
        ref = [x.clone() for x in own]
        for cfg in cfgs:
            blk = PK.to_dev(PK.conv_blocks(lens, plens, cfg[0]), dev)
            c1 = X.cache.clone()
            PK.pack_conv(blk, q, k, v, X.graw, X.beta, X.A, X.dt, own, conv_args(X, c1), remap=True, cfg=cfg)
            torch.cuda.synchronize()
            ok_ = all(beq(x, y) for x, y in zip(own, ref)) and beq(c1, cr)
            okc[cfg] &= ok_
            us = t_us(lambda: PK.pack_conv(blk, q, k, v, X.graw, X.beta, X.A, X.dt, own, conv_args(X, cache), remap=True, cfg=cfg))
            row[f"pack_conv_us {cfg}"] = round(us, 2)
            row[f"bitwise {cfg}"] = ok_
            if name in ("H32 8192", "H32 16384") or "(L2)" in name:
                tot[cfg] += us
        best = min([c for c in cfgs if len(c) == 4] or cfgs, key=lambda c: row[f"pack_conv_us {c}"])
        row["best_cfg"] = list(best)
        row["d_pack_us"] = round(row[f"pack_conv_us {best}"] - row["pack_us"], 2)
        row["p_gain_us"] = round(row["vllm_conv3_us"] + row["pack_us"] - row[f"pack_conv_us {best}"], 2)
        print(json.dumps(row), flush=True)
        out_rows.append(row)
        R.check(f"bench {name}: _pack_conv bitwise on this GPU (all configs)", all(row[f"bitwise {c}"] for c in cfgs))
    good = [c for c in cfgs if okc[c] and len(c) == 4]      # the plugin runs _pack_conv2; 3-value configs are the old kernel (A / B)
    best = min(good, key=lambda c: tot[c]) if good else cfgs[0]
    print("PD_BEST_CFG=" + ",".join(str(x) for x in best), flush=True)
    if a.out:
        with open(a.out + ".rows.jsonl", "w") as f:
            for r_ in out_rows:
                f.write(json.dumps(r_) + "\n")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("kernel", "onorm", "layer", "dry", "host", "bench"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cfgs", default="64,512,4,2;64,1024,8,2;64,512,4,4;32,512,4,2;128,512,4,2;16,256,4")
    ap.add_argument("--cells", default="", help="bench: comma-separated cell names, or 'proxy' (L2-resident small cells)")
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    R = {"kernel": gate_kernel, "onorm": gate_onorm, "layer": gate_layer, "dry": gate_dry, "host": gate_host, "bench": gate_bench}[a.what](a)
    print(f"PDCONV {len(R.rows) - R.bad}/{len(R.rows)} checks passed", flush=True)
    if a.out:
        json.dump(R.rows, open(a.out, "w"), indent=1)
    sys.exit(1 if R.bad else 0)


if __name__ == "__main__":
    main()
