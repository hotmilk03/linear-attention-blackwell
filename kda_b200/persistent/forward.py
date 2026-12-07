# f1 fork pk84 = pk83 + the f < 1 / lz-frame assert (host unchanged)  Do not edit.
# dd1 fork pk83 = pk82 + CPR on RAH (host unchanged)  Do not edit.
# j0b fork pk82 = pk81 + RA-on J0 > 1 (host unchanged)  Do not edit.
# f0 fork pk81 = pk80 + f < 1 under RAH (host: the RAH mask-31 raise lifted)  Do not edit.
# pu0 fork pk80 = pk79 + PHU (host: header bases, per-piece chain lengths, no k8 fallback)  Do not edit.
# dd0 fork pk79 = pk78 + CPR (host: H_CPN under CPR, plan keys)  Do not edit.
# j0a fork pk78 = pk77 + CP at J0 > 1 on the RA-off path (host unchanged)  Do not edit.
# ra0 fork pk77 = pk76 + RA as a CP knob (host unchanged)  Do not edit.
# U2 fork pk76 = pk75 + PH-map with CPD (host: cp_src_ph pairing)  Do not edit.
# U3d fork pk75 = pk74 + P43_ PHM (host: knob, H_ = 2 N H_in kernel heads, beta_k [L, H_])  Do not edit.
# r5a fork pk74 = pk73c3 + CPN (host: header word H_CPN = N, fwd_cp admits 2N - 1 sequences under CPN)  Do not edit.
# cp3 fork pk73c3 = pk72c2 + CPF (host: the exit-flag words in the v2 plan / layout / header)  Do not edit.
# cp2 fork pk72c2 = pk71cp + CPJ (host: op name, N = 2 check)  Do not edit.
# cp1 fork pk71cp = pk70p1 + P42_ bit 73 CPD (host: the src table + zero ring into the v2 plan / header; fwd_cp)  Do not edit.
# GENERATED (kl: + p42 -> P42_, the KL knock-out bits; 0 == pk59s) from c19s/pk59s/forward.py:
# GENERATED (c16y: pk50f + P40_ C16I / ODL / KO / SA, the R57c probes of c16s1; every pk50f arm unchanged) from the frozen c16f/pk50f fork (c16p/pk49d + C16F) of the installed FlashInfer 0.7.2.post1
# persistent kernel (TRACE_, P2_ ... P37_, r40 P38_ DHK; all 0 == installed).  Do not edit.
# Copyright (c) 2026 KDA Team
# SPDX-License-Identifier: MIT
# Adapted from humanfia/kda-for-kda-release; see licenses/LICENSE.kda-for-kda.

"""Persistent KDA scheduling and compilation, with exact FP32 state handoffs."""

import heapq
import hashlib
from pathlib import Path

import cuda.bindings.driver as cuda_driver
import cutlass
import torch
from cutlass import cute
from cutlass.cute.runtime import from_dlpack, make_fake_tensor

from . import kernel as _k
from . import hyplan as _hp
from . import hyplan32 as _hp32
from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

D = 128
C32 = 32
LOG2E = 1.4426950408889634

# Device compilation controls and caches.
_TPROBE = 0
_COMPILED: dict = {}
_DUMMY_EXP: dict = {}
_DUMMY_MID: dict = {}
_DUMMY_TPR: dict = {}
LAST_TPROBE: list = [None]

_SMS: dict = {}


def _sm_count(dev: torch.device) -> int:
    n = _SMS.get(dev.index)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _SMS[dev.index] = n
    return n


def _get_compiled(
    H: int,
    dev: torch.device,
    gate2: int = 0,
    mid_bf16: bool = False,
    has_split: bool = False,
    do_export: bool = False,
    have_state: bool = True,
    beta_tma: bool = False,
    bf16_dv: bool = False,
    beta_bf16: bool = False,
    qk_rowpair: bool = False,
    rcp_decor: bool = True,
    rf_hoist: bool = True,
    restore_tail: bool = False,
    gram_w9: int = 0,
    reg_mode: int = 0,
    store_final_state: bool = False,
    full_chunks: bool = False,
    lower_bound_m5: bool = False,
    approximate_split: bool = False,
    prep_peel: bool = False,
    gate_roll: bool = False,
    cluster_size: int = 1,
    partial_tma: bool = True,
    trace: int = 0,
    p2: int = 0,
    p3: int = 0,
    p4: int = 0,
    p5: int = 0,
    p6: int = 0,
    p7: int = 0,
    p8: int = 0,
    p9: int = 0,
    p10: int = 0,
    p11: int = 0,
    p12: int = 0,
    p13: int = 0,
    p14: int = 0,
    p15: int = 0,
    p16: int = 0,
    p18: int = 0,
    p19: int = 0,
    p20: int = 0,
    p21: int = 0,
    p23: int = 0,
    p24: int = 0,
    p25: int = 0,
    p26: int = 0,
    p27: int = 0,
    p28: int = 0,
    p29: int = 0,
    p30: int = 0,
    p31: int = 0,
    p32: int = 0,
    p33: int = 0,
    p34: int = 0,
    p35: int = 0,
    p36: int = 0,
    p37: int = 0,
    p38: int = 0,
    p40: int = 0,
    p42: int = 0,
    p43: int = 0,
    p44: int = 0,
    qkv_ts=None,
):
    key = (
        ("tp", int(trace)),
        ("p2", int(p2)),
        ("p3", int(p3)),
        ("p4", int(p4)),
        ("p5", int(p5)),
        ("p6", int(p6)),
        ("p7", int(p7)),
        ("p8", int(p8)),
        ("p9", int(p9)),
        ("p10", int(p10)),
        ("p11", int(p11)),
        ("p12", int(p12)),
        ("p13", int(p13)),
        ("p14", int(p14)),
        ("p15", int(p15)),
        ("p16", int(p16)),
        ("p18", int(p18)),
        ("p19", int(p19)),
        ("p20", int(p20)),
        ("p21", int(p21)),
        ("p23", int(p23)),
        ("p24", int(p24)),
        ("p25", int(p25)),
        ("p26", int(p26)),
        ("p27", int(p27)),
        ("p28", int(p28)),
        ("p29", int(p29)),
        ("p30", int(p30)),
        ("p31", int(p31)),
        ("p32", int(p32)),
        ("p33", int(p33)),
        ("p34", int(p34)),
        ("p35", int(p35)),
        ("p36", int(p36)),
        ("p37", int(p37)),
        ("p38", int(p38)),
        ("p40", int(p40)),
        ("p42", int(p42)),
        ("p43", int(p43)),
        dev.index,
        torch.cuda.get_device_capability(dev),
        H,
        gate2,
        mid_bf16,
        store_final_state,
        has_split,
        do_export,
        have_state,
        beta_tma,
        bf16_dv,
        beta_bf16,
        qk_rowpair,
        rcp_decor,
        rf_hoist,
        restore_tail,
        gram_w9,
        reg_mode,
        full_chunks,
        lower_bound_m5,
        approximate_split,
        prep_peel,
        cluster_size,
        gate_roll,
        partial_tma,
    )
    if int(p44):
        key = key + (("p44", int(p44)),)       # gdn G2a P44_ (0: the key as before)
    if qkv_ts is not None:
        # GDN L2: the stride-specialised variant -- q / k / v token strides (elements) are static in this kernel (None: compact, the
        # key as before)
        qkv_ts = tuple(int(x) for x in qkv_ts)
        key = key + (("ts", qkv_ts),)
    entry = _COMPILED.get(key)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Warm the persistent KDA kernel before CUDA graph capture"
            )
        N = 2
        T = 8 * C32
        bf = torch.bfloat16
        mk = lambda t, a=16: from_dlpack(t, assumed_align=a).mark_compact_shape_dynamic(
            mode=0
        )
        Hin = H // (2 * int(p43)) if int(p43) else H          # U3d PHM: input tensors carry H_in = H / (2 N) heads
        q = torch.empty(T, Hin, D, dtype=bf, device=dev)
        k = torch.empty(T, Hin, D, dtype=bf, device=dev)
        v = torch.empty(T, Hin, D, dtype=bf, device=dev)
        g = torch.empty(T, Hin, D, dtype=bf, device=dev)
        if int(p44) & 1:
            g = torch.empty(T, H, dtype=bf, device=dev)      # gdn G2a SG: the scalar gate z [T, H]
        if (int(p44) >> 4) & 1:
            # G2b GVM (P44_ bit 4, GVR = bits 5-8): q / k carry H_qk = H / GVR heads (the key holds p44, hence GVR)
            q = torch.empty(T, H // ((int(p44) >> 5) & 15), D, dtype=bf, device=dev)
            k = torch.empty(T, H // ((int(p44) >> 5) & 15), D, dtype=bf, device=dev)
        beta = torch.empty(T, H, dtype=bf, device=dev)
        alog = torch.empty(H, dtype=torch.float32, device=dev)
        dtb = torch.empty(H, D, dtype=torch.float32, device=dev)
        st = torch.empty(N * H, D, D, dtype=torch.float32, device=dev)
        ns = torch.empty(N * H, D, D, dtype=torch.float32, device=dev)
        cu_t = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        cu_t[1] = T // 2
        cu_t[2] = T
        G = 2 * H
        soff = torch.arange(G + 1, dtype=torch.int32, device=dev)
        schain = torch.arange(G, dtype=torch.int32, device=dev)
        spt0 = torch.zeros(G, dtype=torch.int32, device=dev)
        sptn = torch.full((G,), T // 2, dtype=torch.int32, device=dev)
        ssrc = torch.full((G,), -1, dtype=torch.int32, device=dev)
        sdst = torch.full((G,), -1, dtype=torch.int32, device=dev)
        mid = torch.empty(
            2, D, D, dtype=torch.bfloat16 if mid_bf16 else torch.float32, device=dev
        )
        mfl = torch.zeros(2, dtype=torch.int32, device=dev)
        tpr = torch.zeros(G * 64, dtype=torch.int64, device=dev)
        out = torch.empty(T, H, D, dtype=bf, device=dev)
        nc2 = (T // 2 + C32 - 1) // C32
        exp_ws = torch.empty(H * nc2 * 64, 1, 256, dtype=bf, device=dev)
        expt = torch.empty(H * nc2, 160, dtype=torch.float32, device=dev)
        stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)

        def mk_qkv():
            if qkv_ts is None:
                return mk(q), mk(k), mk(v)
            # GDN L2: dynamic token count (as mark_compact_shape_dynamic), static token stride qkv_ts[i], heads packed in a row.  A
            # fake tensor: from_dlpack's compact marking would recompute the token stride from the shape.
            return tuple(make_fake_tensor(cutlass.BFloat16, (cute.sym_int32(), int(t.shape[1]), D), (int(ts), D, 1),
                                          memspace=mk(t).memspace, assumed_align=16) for t, ts in zip((q, k, v), qkv_ts))

        def compile_kernel():
            return cute.compile(
                _k._launch_pkd,
                *mk_qkv(),
                mk(g),
                mk(beta, 4),
                from_dlpack(alog, assumed_align=16),
                from_dlpack(dtb, assumed_align=16),
                mk(st),
                mk(ns),
                mk(out),
                mk(cu_t, 4),
                mk(soff, 4),
                mk(schain, 4),
                mk(spt0, 4),
                mk(sptn, 4),
                mk(ssrc, 4),
                mk(sdst, 4),
                mk(mid),
                mk(mfl, 4),
                mk(exp_ws),
                mk(expt),
                mk(tpr, 8),
                cutlass.Int64(0),
                cutlass.Int32(1),
                cutlass.Int32(G),
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int32(nc2),
                cutlass.Int32(1),
                cutlass.Float32(1.0),
                cutlass.Float32(-1.0),
                H_=H,
                stream=stream,
                TPROBE_=_TPROBE,
                GATE2_=gate2,
                FINAL_=1 if store_final_state else 0,
                SPLIT_=1 if has_split and not approximate_split else 0,
                WARM_SPLIT_=1 if approximate_split else 0,
                EXPORT_=1 if do_export else 0,
                STATE_=1 if have_state else 0,
                BETA_TMA_=1 if beta_tma else 0,
                BF16_DV_=1 if bf16_dv else 0,
                BETA_BF16_=1 if beta_bf16 else 0,
                QK_ROWPAIR_=int(qk_rowpair),
                RCP_DECOR_=1 if rcp_decor else 0,
                RF_HOIST_=1 if rf_hoist else 0,
                RESTORE_TAIL_=1 if restore_tail else 0,
                GRAM_W9_=int(gram_w9),
                REG_MODE_=int(reg_mode),
                FULL_CHUNKS_=1 if full_chunks else 0,
                LOWER_BOUND_M5_=1 if lower_bound_m5 else 0,
                CLUSTER_=int(cluster_size),
                PREP_PEEL_=1 if prep_peel else 0,
                PARTIAL_TMA_=1 if partial_tma else 0,
                GATE_ROLL_=1 if gate_roll else 0,
                TRACE_=int(trace),
                P2_=int(p2),
                P3_=int(p3),
                P4_=int(p4),
                P5_=int(p5),
                P6_=int(p6),
                P7_=int(p7),
                P8_=int(p8),
                P9_=int(p9),
                P10_=int(p10),
                P11_=int(p11),
                P12_=int(p12),
                P13_=int(p13),
                P14_=int(p14),
                P15_=int(p15),
                P16_=int(p16),
                P18_=int(p18),
                P19_=int(p19),
                P20_=int(p20),
                P21_=int(p21),
                P23_=int(p23),
                P24_=int(p24),
                P25_=int(p25),
                P26_=int(p26),
                P27_=int(p27),
                P28_=int(p28),
                P29_=int(p29),
                P30_=int(p30),
                P31_=int(p31),
                P32_=int(p32),
                P33_=int(p33),
                P34_=int(p34),
                P35_=int(p35),
                P36_=int(p36),
                P37_=int(p37),
                P38_=int(p38),
                P40_=int(p40),
                P42_=int(p42),
                P43_=int(p43),
                P44_=int(p44),
                options="--enable-tvm-ffi --opt-level 3",
            )

        tfn = build_and_load_cute_dsl_kernel(
            "kda_b200_persistent",
            "kda_" + hashlib.sha256(repr(key).encode()).hexdigest()[:24],
            compile_kernel,
            extra_key_files=[str(Path(__file__)), str(Path(_k.__file__))],
        )
        _COMPILED[key] = tfn
        entry = tfn
    return entry


def _dummy_exp(dev: torch.device):
    key = dev.index
    tensors = _DUMMY_EXP.get(key)
    if tensors is None:
        tensors = (
            torch.empty(64, 1, 256, dtype=torch.bfloat16, device=dev),
            torch.empty(1, 160, dtype=torch.float32, device=dev),
        )
        _DUMMY_EXP[key] = tensors
    return tensors


def _dummy_mid(dev: torch.device):
    key = dev.index
    tensors = _DUMMY_MID.get(key)
    if tensors is None:
        tensors = (
            torch.empty(1, D, D, dtype=torch.float32, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev),
        )
        _DUMMY_MID[key] = tensors
    return tensors


# trace buffer (trace_persist): the kernel's tprobe argument, enlarged.  TRACE["buf"] is reused across calls; every
# traced launch zeroes it and writes the per-piece CTA-local chunk bases; TRACE["meta"] keeps the plan for the parser.
TRACE = {"buf": None, "meta": None}


def _trace_buf(plan, G, dev, hy_hdr=None):
    """d36: with hy_hdr (the v2 hybrid header of THIS launch) the server units' bases are written too: unit u of server CTA s gets the
    server-local record index of its first chunk, so the server's prep stamps and the d36 dumper stamps share a row per record"""
    soff, schain, spt0, sptn, ssrc, sdst = plan
    words = _k.TR_EV0 + _k.TR_NCTA * _k.TR_MAXC * _k.TR_SLOTS
    buf = TRACE["buf"]
    if torch.cuda.is_current_stream_capturing():     # graph timing of the traced build: the eager warm-up filled it
        if buf is None or TRACE["meta"] is None:
            raise RuntimeError("trace: run the traced kernel eagerly before CUDA graph capture")
        return buf
    if buf is None or buf.numel() != words or buf.device != dev:
        buf = torch.zeros(words, dtype=torch.int64, device=dev)
        TRACE["buf"] = buf
    so = soff.to(torch.int64)
    npieces = int(so[-1])
    if npieces > _k.TR_NP:
        raise ValueError(f"trace: {npieces} pieces > TR_NP {_k.TR_NP}")
    ch = (sptn[:npieces].to(torch.int64) + C32 - 1) // C32
    cs = torch.zeros(npieces + 1, dtype=torch.int64, device=dev)
    cs[1:] = torch.cumsum(ch, 0)
    slot_of = torch.searchsorted(so[1:], torch.arange(npieces, device=dev), right=True)
    base = cs[:npieces] - cs[so[slot_of]]
    per_cta = cs[so[1:]] - cs[so[:-1]]
    buf.zero_()
    buf[:npieces] = base
    hy = None
    if hy_hdr is not None:
        hh = hy_hdr.to("cpu", torch.int64)
        nch = int(hh[_hp32.H_NCH])
        poff = hh[_hp32.H_POFF:_hp32.H_POFF + int(G) + 1].tolist()
        un = (sptn.to("cpu", torch.int64) + C32 - 1) // C32
        ub, srv_max = {}, 0
        for s in range(nch, int(G)):
            acc = 0
            for u in range(int(poff[s]), int(poff[s + 1])):
                ub[u] = acc
                acc += int(un[u])
            srv_max = max(srv_max, acc)
        if ub:
            if max(ub) >= _k.TR_NP:
                raise ValueError(f"trace: {max(ub) + 1} plan entries > TR_NP {_k.TR_NP}")
            if srv_max > _k.TR_MAXC:
                raise ValueError(f"trace: {srv_max} records per server > TR_MAXC {_k.TR_MAXC}")
            idx = torch.tensor(sorted(ub), dtype=torch.int64, device=dev)
            buf[idx] = torch.tensor([ub[u] for u in sorted(ub)], dtype=torch.int64, device=dev)
        hy = dict(nch=nch, poff=[int(x) for x in poff], unit_base={int(u): int(b) for u, b in ub.items()}, srv_max=srv_max)
    TRACE["hy"] = hy
    TRACE["meta"] = dict(npieces=npieces, G=int(G), max_chunks=int(per_cta.max()) if per_cta.numel() else 0, hy=hy,
                         plan={n: t.detach().to("cpu", torch.int64).clone() for n, t in zip(
                             ("soff", "schain", "spt0", "sptn", "ssrc", "sdst"), plan)},
                         base=base.to("cpu").clone())
    if TRACE["meta"]["max_chunks"] > _k.TR_MAXC:
        raise ValueError(f"trace: {TRACE['meta']['max_chunks']} chunks per CTA > TR_MAXC {_k.TR_MAXC}")
    return buf

# dsp10 prep replay: workspace = int64 header (WS_NP global record bases, one per piece) + WS_REC-byte records
# (pk10/kernel.py WS_*), passed as the kernel's expt tensor ((rows, 160) float32 = its compiled layout).  One buffer
# per REPLAY['key'] (the DUMP arm and its REPLAY arm share a key); the header is (re)written on every eager call,
# kept as is under CUDA graph capture (run the DUMP arm eagerly first).
REPLAY = {"key": "default", "bufs": {}, "meta": {}}


def _replay_ws(plan, dev):
    key = REPLAY["key"]
    buf = REPLAY["bufs"].get(key)
    if torch.cuda.is_current_stream_capturing():
        if buf is None or key not in REPLAY["meta"]:
            raise RuntimeError("replay: run the DUMP arm eagerly before CUDA graph capture")
        return buf
    soff, schain, spt0, sptn, ssrc, sdst = plan
    so = soff.to(torch.int64)
    npieces = int(so[-1])
    if npieces > _k.WS_NP:
        raise ValueError(f"replay: {npieces} pieces > WS_NP {_k.WS_NP}")
    ch = (sptn[:npieces].to(torch.int64) + C32 - 1) // C32
    cs = torch.zeros(npieces + 1, dtype=torch.int64, device=dev)
    cs[1:] = torch.cumsum(ch, 0)
    total = int(cs[-1])
    nbytes = _k.WS_HDR + total * _k.WS_REC
    rows = (nbytes + 639) // 640 + 1
    if buf is None or buf.shape[0] < rows or buf.device != dev:
        REPLAY["bufs"].pop(key, None)
        buf = torch.empty(rows, 160, dtype=torch.float32, device=dev)
        REPLAY["bufs"][key] = buf
    buf.view(-1).view(torch.int64)[:npieces].copy_(cs[:npieces])
    REPLAY["meta"][key] = dict(npieces=npieces, total_chunks=total, bytes=nbytes, chains=schain[:npieces].tolist(),
                                bases=cs[:npieces].tolist())
    return buf


# d31 hybrid (P31_ HY 1 | COPY 2 | MASK << 2 | JIT 128 | HYT 256 | SPF 512) and the d30 DUMP / REPLAY arms (P30_): one workspace per
# HY["key"] (hyplan.layout: int64 DUMP bases offset by K records | int32 header | counters | ring | DUMP records).  Built on eager calls
# (header rewritten, counters zeroed), reused unchanged under CUDA graph capture (a chain CTA resets its counters at the end of every
# launch).  HY["wr"] ring slots per (chain, instance); HY["dump"] forces the DUMP area (the DUMP arm, COPY, REPLAY need it).
HY = {"key": "default", "wr": _hp.WR_DEFAULT, "min_srv": _hp.MIN_SRV, "bufs": {}, "ptr": {}, "meta": {}, "last": None, "tbuf": None,
      "routed": {}}
HY_HYT = 256


def _hy_tbuf(G, dev, n=0):
    """HYT: per-CTA int64 sums (64 words per CTA), zeroed on every eager call, reused under capture (c18p RLOG: n words)"""
    if torch.cuda.is_current_stream_capturing():
        if HY["tbuf"] is None:
            raise RuntimeError("HYT: run the arm eagerly before CUDA graph capture")
        return HY["tbuf"]
    if HY["tbuf"] is None or HY["tbuf"].numel() < max(G * 64, n) or HY["tbuf"].device != dev:
        HY["tbuf"] = torch.zeros(max(G * 64, n), dtype=torch.int64, device=dev)
    HY["tbuf"].zero_()
    return HY["tbuf"]


def _hy_sched(plan, cu_t, H, dev, p30, p31, full_chunks, G):
    """d31: (plan arrays, G, expt, p31) for a P31_ hybrid or a P30_ DUMP / REPLAY launch.  The DUMP / REPLAY arms keep k8's plan; the
    hybrid replaces it (chain pieces = k8's, then the server units; grid = SM count).  Routing: the hybrid needs one whole chain per
    CTA with full chunks and >= HY['min_srv'] idle SMs; otherwise p31 -> 0 (the launch is k8's; HY['routed'] records why)."""
    soff, schain, spt0, sptn, ssrc, sdst = plan
    mask = (p31 >> 2) & 31
    copy = (p31 >> 1) & 1
    pkey = (HY["key"], p30, p31, int(HY["wr"]), soff.data_ptr(), schain.data_ptr(), sptn.data_ptr(), cu_t.data_ptr())
    if torch.cuda.is_current_stream_capturing():
        ent = HY["bufs"].get(HY["ptr"].get(pkey))
        if ent is None:
            raise RuntimeError("d31: run the arm eagerly before CUDA graph capture")
        return ent["sched"] + (ent["p31"],)
    so, ch = soff.tolist(), schain.tolist()
    t0, tn, sr, ds = spt0.tolist(), sptn.tolist(), ssrc.tolist(), sdst.tolist()
    cu = cu_t.tolist()
    npc = so[-1]
    one_piece = (so == list(range(npc + 1)) and not any(t0[:npc]) and all(x == -1 for x in sr[:npc] + ds[:npc])
                 and all(tn[j] == cu[ch[j] // H + 1] - cu[ch[j] // H] for j in range(npc)) and bool(full_chunks))
    sm = _sm_count(dev)
    use_hy = bool(p31 & 1)
    if use_hy and not _hp.route_ok(npc, sm, mask, one_piece, HY["min_srv"]):
        HY["routed"][HY["key"]] = dict(why="not routable (k8)", nch=npc, sm=sm, one_piece=one_piece)
        use_hy = False
        p31 = 0
        if not (p30 & 3):
            ent = dict(sched=(soff, schain, spt0, sptn, ssrc, sdst, G, _dummy_exp(dev)[1]), p31=0)
            HY["ptr"][pkey] = ("k8", pkey)
            HY["bufs"][("k8", pkey)] = ent
            return ent["sched"] + (0,)
    need_dump = bool(p30 & 3) or bool(use_hy and copy)
    if not one_piece and (p30 & 3):
        raise ValueError("d31 workspace: the DUMP / REPLAY arms need one whole chain per CTA (k8's single-sequence plans)")
    chunks = [(t + _hp.C - 1) // _hp.C for t in tn[:npc]]
    lay = _hp.layout(npc, sum(chunks) if need_dump else 0)
    # one entry per (key, arm, plan content), built once: a captured graph keeps pointing at its plan tensors and buffer, so neither
    # is ever replaced (a later, larger buffer of the same key gets its own entries; the old one stays alive through its entries)
    ckey = ("ent", HY["key"], p30, p31, int(HY["wr"]), tuple(so), tuple(ch), tuple(tn), tuple(cu))
    ent = HY["bufs"].get(ckey)
    if ent is None:
        rows = (lay["total"] + 639) // 640 + 1
        bkey = ("buf", HY["key"], npc, tuple(chunks))
        buf = HY["bufs"].get(bkey)
        if buf is None or buf.shape[0] < rows or buf.device != dev:
            buf = torch.zeros(rows, 160, dtype=torch.float32, device=dev)
            HY["bufs"][bkey] = buf
        i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
        hdr = None
        if use_hy:
            P = _hp.build(ch[:npc], tn[:npc], sm, mask, "copy" if copy else "compute", int(HY["wr"]), dump=need_dump,
                          min_srv=HY["min_srv"])
            sched = (i32(P["soff"]), i32(P["schain"]), i32(P["spt0"]), i32(P["sptn"]), i32(P["ssrc"]), i32(P["sdst"]), sm, buf)
            hdr = i32(P["hdr"])
            meta = dict(nch=P["nch"], nsrv=P["nsrv"], wr=P["wr"], mask=mask, mode=P["mode"], f=P["f"], served=P["served_chunks"],
                        total=P["total_chunks"], srv_min=min(P["srv_chunks"]), srv_max=max(P["srv_chunks"]),
                        units=len(P["schain"]) - P["nch"], ring_bytes_used=P["ring_bytes_used"], layout=lay, grid=sm)
        else:
            sched = (soff, schain, spt0, sptn, ssrc, sdst, G, buf)
            meta = dict(dump_or_replay=p30, nch=npc, layout=lay)
        ent = dict(sched=sched, p31=p31, meta=meta, hdr=hdr, bases=torch.tensor(_hp.dump_bases(chunks, lay["K"]), dtype=torch.int64,
                                                                                    device=dev), lay=lay)
        HY["bufs"][ckey] = ent
    buf = ent["sched"][7]
    w32 = buf.view(-1).view(torch.int32)
    w64 = buf.view(-1).view(torch.int64)
    w64[:npc].copy_(ent["bases"])
    if ent["hdr"] is not None:
        hw = _hp.HDR_OFF // 4
        w32[hw:hw + _hp.HDR_W].copy_(ent["hdr"])
        w32[ent["lay"]["cnt"] // 4:ent["lay"]["ring"] // 4].zero_()
    HY["ptr"][pkey] = ckey
    HY["meta"][HY["key"]] = ent["meta"]
    HY["last"] = ent
    return ent["sched"] + (ent["p31"],)


# d32 hand-off v2 (P32_ V2 1 | EP 2 | EA 4 | MAP 8 | HYT2 16 | DC 32 on the P31_ COMPUTE hybrid): runtime ring options of the next call
# (same compiled kernel): HY["ring"] 'inst' (per (chain, instance)) | 'chain' (one per chain), HY["slots"] = D, HY["groups"] = chain-affine
# server blocks (1 = d31's round-robin).  Plans come from hyplan32 (hyplan.py stays the plan of the P31_-only arms); the workspace buffer
# is d31's (one per HY["key"], same layout, so the DUMP arm k8dp writes the records a DC arm reads).
HY.update(ring="inst", slots=2, groups=1)
HY32_HYT = 16
R64_TBUF = 1320960      # c18p RLOG: HYT buffer words (<= 64 chains)
R65_TBUF = 1341440      # c18s SLOG: + 160 CTAs x 128 start / tail words
CLG_TBUF = 1341440 + 160 * 512 * 16   # hy1 CLG: + [160 CTAs][512 chunks][16 slots] clock64 stamps after SLOG's words
HY.setdefault("srv_cap", 0)    # c18p: serve with the first srv_cap server CTAs only (0: all)
HY.setdefault("si", False)     # c18p SI (timing only, NF arms): launch the chain CTAs alone (no server CTA)
HY32_DC = 32
HY32_PKH = 64           # pkh PKH (P32_ bit 6): packed chain CTAs, m = HY['pkh_m'] (_pkh32_sched; U2a)


def _hy32_sched(plan, cu_t, H, dev, p31, p32, full_chunks, G, p37=0, p40=0, p42=0):
    """d32: (plan arrays, G, expt, p31, p32) of a P32_ v2 hybrid launch, or the k8 launch (p31 = p32 = 0) when routing fails
    (HY['routed'] says why).  Mirrors _hy_sched (entries built once per (key, arm, options, plan); a captured graph keeps pointing at
    its plan tensors and buffer; header and counters rewritten on every eager call, reused unchanged under capture)."""
    soff, schain, spt0, sptn, ssrc, sdst = plan
    if p32 & HY32_PKH:
        return _pkh32_sched(plan, cu_t, H, dev, p31, p32, full_chunks, G, p37, p40, p42)     # pkh PKH: the packed plan (own keys)
    mask = (p31 >> 2) & 31
    dc = bool(p32 & HY32_DC)
    opt = (str(HY["ring"]), int(HY["slots"]), int(HY["groups"]), int(HY.get("srv_cap", 0)), bool(HY.get("si", False)),
           int(HY.get("ramp", 0)))      # c18w RAMP: single-chunk units for the first K served windows (host plan only)
    if opt[4] and not (int(p37) & 32):
        raise ValueError("c18p SI: NF arms only (a chain CTA without servers waits for nothing only under NF)")
    warm = ((int(p37) >> 1) & 7) if (int(p37) & 1) else 0      # r39 T1 WS: the plan skips the chain-local windows
    sds = bool(int(p37) & 16777216)      # c19s SDS (P37_ bit 24): the per-chain side channel (layout + header word 16)
    cpf = bool((int(p42) >> 74) & 1)         # cp3 CPF: exit-flag words (plan + header + layout)
    cpd = bool((int(p42) >> 73) & 1)         # cp1 CPD: DEDUP transfer chains + the zero U ring (plan + header + layout)
    cpr_ = bool((int(p42) >> 76) & 1)        # dd0 CPR: SF DEDUP off (no src table; H_CPN still written)
    phu = bool((int(p42) >> 77) & 1)         # pu0 PHU: PH-map piece bases (HY['ph_base']) + lengths (HY['ph_len'], per kernel head)
    rah = bool(int(p40) & 2147483648)        # c17h RAH (P40_ bit 31; pk49rh's bit 12 is C16W here): records carry w; u goes to the U ring (layout + header word H_U)
    # f0: RAH with any served-instance mask (unserved instances are the chain CTA's own preps)
    pkey = ("v2", HY["key"], p31, p32, int(p37), int(p40) & 2147483648, cpd, cpf, cpr_, opt, soff.data_ptr(), schain.data_ptr(), sptn.data_ptr(), cu_t.data_ptr())
    if torch.cuda.is_current_stream_capturing():
        ent = HY["bufs"].get(HY["ptr"].get(pkey))
        if ent is None:
            raise RuntimeError("d32: run the arm eagerly before CUDA graph capture")
        return ent["sched"] + (ent["p31"], ent["p32"])
    # r39 T2 (eager path): a closure's plan tensors do not change between its calls -> key on their identity + _version and skip the
    # seven .tolist() reads (each a GPU->CPU sync) of the slow path.  The entry holds the tensors, so their ids cannot be reused while it
    # lives; a hit repeats the slow path's per-call device work (DUMP bases + header copy, counter zero: async) and nothing else.
    # HY["fast_eager"] = False restores the old path (A/B of the eager measurement); the kernel and its arguments are identical.
    fz = (soff, schain, spt0, sptn, ssrc, sdst, cu_t)
    fk = ("fast32", HY["key"], p31, p32, int(p37), int(p40) & 2147483648, cpd, cpf, cpr_, opt) + tuple(id(t_) for t_ in fz)
    if HY.get("fast_eager", True):
        fe = HY.setdefault("fast", {}).get(fk)
        if fe is not None and all(a_ is b_ and a_._version == v_ for a_, b_, v_ in zip(fe["t"], fz, fe["v"])):
            ent = fe["ent"]
            HY["ptr"][pkey] = fe["ptr"]
            HY["fast_hits"] = HY.get("fast_hits", 0) + 1
            if ent.get("lay") is None:
                return ent["sched"] + (0, 0)
            buf = ent["sched"][7]
            w32 = buf.view(-1).view(torch.int32)
            w64 = buf.view(-1).view(torch.int64)
            w64[:fe["npc"]].copy_(ent["bases"])
            hw = _hp32.HDR_OFF // 4
            w32[hw:hw + _hp32.HDR_W].copy_(ent["hdr"])
            w32[ent["lay"]["cnt"] // 4:ent["lay"]["ring"] // 4].zero_()
            if ent.get("uz"):
                w32[ent["uz"][0] // 4:(ent["uz"][0] + ent["uz"][1]) // 4].zero_()     # cp1 CPD: the zero U ring (eager calls only)
            if ent.get("cpf"):
                w32[ent["cpf"][0] // 4:ent["cpf"][0] // 4 + ent["cpf"][1]].zero_()     # cp3 CPF: exit flags (eager calls only)
            HY["meta"][HY["key"]] = ent["meta"]
            HY["last"] = ent
            return ent["sched"] + (ent["p31"], ent["p32"])
    so, ch = soff.tolist(), schain.tolist()
    t0, tn, sr, ds = spt0.tolist(), sptn.tolist(), ssrc.tolist(), sdst.tolist()
    cu = cu_t.tolist()
    npc = so[-1]
    one_piece = (so == list(range(npc + 1)) and not any(t0[:npc]) and all(x == -1 for x in sr[:npc] + ds[:npc])
                 and all(tn[j] == ((HY['ph_len'][ch[j] % H]) if phu else (cu[ch[j] // H + 1] - cu[ch[j] // H])) for j in range(npc)) and bool(full_chunks))
    sm = _sm_count(dev)
    ok = bool(p31 & 1) and _hp32.route_ok(npc, sm, mask, one_piece, HY["min_srv"])
    if ok:
        try:
            _hp32.ring_params(opt[0], mask, opt[1])
        except ValueError as ex:
            HY["routed"][HY["key"]] = dict(why=f"ring options invalid ({ex}): k8", nch=npc)
            ok = False
    if not ok and phu:
        raise ValueError(f"pu0 PHU: not routable on the v2 hybrid (one_piece {one_piece}, nch {npc}); PHU has no k8 path")
    if not ok:
        HY["routed"].setdefault(HY["key"], dict(why="not routable (k8)", nch=npc, sm=sm, one_piece=one_piece))
        ent = dict(sched=(soff, schain, spt0, sptn, ssrc, sdst, G, _dummy_exp(dev)[1]), p31=0, p32=0)
        HY["ptr"][pkey] = ("k8v2", pkey)
        HY["bufs"][("k8v2", pkey)] = ent
        HY.setdefault("fast", {})[fk] = dict(t=fz, v=tuple(t_._version for t_ in fz), ent=ent, ptr=("k8v2", pkey), npc=npc)
        return ent["sched"] + (0, 0)
    chunks = [(t + _hp32.C - 1) // _hp32.C for t in tn[:npc]]
    lay = _hp32.layout(npc, sum(chunks) if dc else 0, rah=rah, side=sds, uz=cpd, cpf=cpf)
    ckey = ("ent32", HY["key"], p31, p32, int(p37), int(p40) & 2147483648, cpd, cpf, cpr_, opt, tuple(so), tuple(ch), tuple(tn), tuple(cu),
            int(HY.get("ph_hn", 0)), tuple(HY.get("ph_base") or ()) if phu else ())
    ent = HY["bufs"].get(ckey)
    if ent is None:
        rows = (lay["total"] + 639) // 640 + 1
        bkey = ("buf", HY["key"], npc, tuple(chunks), cpd, cpf)
        buf = HY["bufs"].get(bkey)
        if buf is None or buf.shape[0] < rows or buf.device != dev:
            buf = torch.zeros(rows, 160, dtype=torch.float32, device=dev)
            HY["bufs"][bkey] = buf
        i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
        P = _hp32.build(ch[:npc], tn[:npc], sm, mask, opt[0], opt[1], opt[2], dc=dc, min_srv=HY["min_srv"], warm=warm, rah=rah, side=sds,
                        srv_cap=opt[3], ramp=opt[5], dedup=((_hp32.cp_src_ph(ch[:npc], H, int(HY.get("ph_hn", 0))) if int(HY.get("ph_hn", 0))
                                                           else _hp32.cp_src(ch[:npc], cu, H)) if cpd else None), cpf=cpf)
        if phu:
            for p_, b_ in enumerate(HY["ph_base"]):
                P["hdr"][_hp32.H_PHB + p_] = int(b_)      # pu0 PHU: piece bases
        if cpd or cpr_:
            P["hdr"][_hp32.H_CPN] = len(cu) // 2          # r5a CPN: pieces per head (cu of 2N entries); read by CPN kernels only
        if (int(p37) & 16) and P["nch"] > 64:
            raise ValueError("c18p RLOG: <= 64 chains")
        sched = (i32(P["soff"]), i32(P["schain"]), i32(P["spt0"]), i32(P["sptn"]), i32(P["ssrc"]), i32(P["sdst"]),
                 (P["nch"] if opt[4] else sm), buf)      # c18p SI: grid = the chain CTAs
        meta = dict(nch=P["nch"], nsrv=P["nsrv"], wr=P["D"], ring=P["ring"], groups=P["groups"], dc=dc, mask=mask, mode="v2",
                    f=P["f"], served=P["served_chunks"], total=P["total_chunks"], srv_min=min(P["srv_chunks"]),
                    srv_max=max(P["srv_chunks"]), units=len(P["schain"]) - P["nch"], ring_bytes_used=P["ring_bytes_used"],
                    layout=lay, grid=(P["nch"] if opt[4] else sm), warm=warm, srv_cap=opt[3], srv_used=P.get("srv_used"), si=opt[4],
                    ramp=opt[5], dedup_pairs=P.get("dd_pairs", 0), uz=P.get("uz"))
        ent = dict(sched=sched, p31=p31, p32=p32, meta=meta, hdr=i32(P["hdr"]), uz=P.get("uz"), cpf=P.get("cpf"),
                   bases=torch.tensor(_hp32.dump_bases(chunks, lay["K"]), dtype=torch.int64, device=dev), lay=lay)
        HY["bufs"][ckey] = ent
    buf = ent["sched"][7]
    w32 = buf.view(-1).view(torch.int32)
    w64 = buf.view(-1).view(torch.int64)
    w64[:npc].copy_(ent["bases"])
    hw = _hp32.HDR_OFF // 4
    w32[hw:hw + _hp32.HDR_W].copy_(ent["hdr"])
    w32[ent["lay"]["cnt"] // 4:ent["lay"]["ring"] // 4].zero_()
    if ent.get("uz"):
        w32[ent["uz"][0] // 4:(ent["uz"][0] + ent["uz"][1]) // 4].zero_()     # cp1 CPD: the zero U ring (eager calls only)
    if ent.get("cpf"):
        w32[ent["cpf"][0] // 4:ent["cpf"][0] // 4 + ent["cpf"][1]].zero_()     # cp3 CPF: exit flags (eager calls only)
    HY["ptr"][pkey] = ckey
    HY["meta"][HY["key"]] = ent["meta"]
    HY["last"] = ent
    HY.setdefault("fast", {})[fk] = dict(t=fz, v=tuple(t_._version for t_ in fz), ent=ent, ptr=ckey, npc=npc)
    return ent["sched"] + (ent["p31"], ent["p32"])


def _pkh32_sched(plan, cu_t, H, dev, p31, p32, full_chunks, G, p37=0, p40=0, p42=0):
    """pkh PKH (P32_ bit 6 on the WS v2 hybrid): _hy32_sched's packed form.  The (sequence, head) chains are rebuilt from cu (k8's plan,
    which may cut chains, is not used); persistent/hyplan32.build_packed LPT-packs them as whole chains onto m = HY['pkh_m'] chain CTAs
    and runs the other SMs as servers (ssrc = the unit's CTA position, header H_PKN + j = CTA j's chunks); the plan must pass
    emulate_packed before it is launched.  Entries are built once per (key, arm, m, options, cu) and keyed by m too (pkey / fk / ckey /
    bkey), so a captured graph never aliases another m's plan tensors or buffer; header + counters rewritten on eager calls, reused under
    capture.  Not routable -> the k8 launch (p31 = p32 = 0; HY['routed'] says why), as _hy32_sched.
    U2a: ported from persistent_cph/forward.py (same plan, keys and buffers); stage 1 = the WS k8 x-arm hybrid, so no RA (P40_), no P42_
    word (lz / KL / srv / CP / LK8 / SRG) and none of persistent's host-plan options (HY srv_cap / si / ramp must be 0: the plan uses
    every server SM, ramp 0 as in cph).
    pkh4 PKH-RAH (stage 2): P40_ RA | RAH (2147485696, the rahWTME arm) is allowed too: build_packed(rah=True) adds the U ring (header H_U)
    and the plan passes HY ramp (0..8; rahWTME 3) through.  Routable only with mask 31 and every chain CTA's first piece >= 5 J0 chunks
    (= the m-th largest chain under LPT; the kernel loader's in-SM test is per CTA), else the k8 launch (RA dropped by _launch_forward).
    The RAH bit and ramp are in the keys; stage-1 (P40_ 0) keys, plans, meta and buffers are unchanged."""
    _hpk = _hp32
    soff, schain, spt0, sptn, ssrc, sdst = plan
    mask = (p31 >> 2) & 31
    opt = (str(HY["ring"]), int(HY["slots"]), int(HY["groups"]))
    m = int(HY.get("pkh_m") or 0)
    warm = ((int(p37) >> 1) & 7) if (int(p37) & 1) else 0
    if int(p40) not in (0, 2147485696) or (p32 & HY32_DC) or int(p42):
        raise ValueError("pkh PKH: the WS v2 hybrid on k8 or (pkh4) RA | RAH (P40_ 0 / 2147485696; no C16 / DIET / DST, DC, P42_ lz / CP / "
                         "LK8 / SRG)")
    rah = bool(int(p40))
    ramp = int(HY.get("ramp") or 0)
    if int(HY.get("srv_cap") or 0) or bool(HY.get("si")) or (ramp and not rah) or not 0 <= ramp <= 8:
        raise ValueError(f"pkh PKH: HY srv_cap / si / ramp must be 0 / False / 0 (PKH-RAH: ramp 0..8) (got {HY.get('srv_cap')} / "
                         f"{HY.get('si')} / {HY.get('ramp')}): write them in the arm (a previous arm's values stay in HY)")
    rk = (rah, ramp) if rah else ()          # pkh4: the RAH bit + ramp in the keys (empty for stage 1: its keys unchanged)
    pkey = ("pkh", HY["key"], p31, p32, int(p37), m, opt, soff.data_ptr(), schain.data_ptr(), sptn.data_ptr(), cu_t.data_ptr()) + rk
    if torch.cuda.is_current_stream_capturing():
        ent = HY["bufs"].get(HY["ptr"].get(pkey))
        if ent is None:
            raise RuntimeError("pkh: run the arm eagerly before CUDA graph capture")
        return ent["sched"] + (ent["p31"], ent["p32"])
    fz = (soff, schain, spt0, sptn, ssrc, sdst, cu_t)
    fk = ("fastpkh", HY["key"], p31, p32, int(p37), m, opt) + rk + tuple(id(t_) for t_ in fz)

    def _write(ent):
        buf = ent["sched"][7]
        w32 = buf.view(-1).view(torch.int32)
        w64 = buf.view(-1).view(torch.int64)
        assert ent["npc"] <= _hpk.HDR_OFF // 8, "pkh: the DUMP base table below the header holds <= 2048 chain pieces"
        w64[:ent["npc"]].copy_(ent["bases"])
        hw = _hpk.HDR_OFF // 4
        w32[hw:hw + _hpk.HDR_W].copy_(ent["hdr"])
        w32[ent["lay"]["cnt"] // 4:ent["lay"]["ring"] // 4].zero_()
        HY["meta"][HY["key"]] = ent["meta"]
        HY["last"] = ent

    if HY.get("fast_eager", True):
        fe = HY.setdefault("fast", {}).get(fk)
        if fe is not None and all(a_ is b_ and a_._version == v_ for a_, b_, v_ in zip(fe["t"], fz, fe["v"])):
            ent = fe["ent"]
            HY["ptr"][pkey] = fe["ptr"]
            HY["fast_hits"] = HY.get("fast_hits", 0) + 1
            if ent.get("lay") is None:
                return ent["sched"] + (0, 0)
            _write(ent)
            return ent["sched"] + (ent["p31"], ent["p32"])
    cu = cu_t.tolist()
    lens = [cu[s_ + 1] - cu[s_] for s_ in range(len(cu) - 1)]
    nchain = len(lens) * H
    sm = _sm_count(dev)
    why = None
    if not (p31 & 1) or mask == 0:
        why = "no served instance"
    elif m < 1:
        why = "HY['pkh_m'] unset"
    elif warm < 1:
        why = "needs WS (P37_ J0 >= 1)"
    elif not full_chunks or any(L_ <= 0 or L_ % _hpk.C for L_ in lens):
        why = "a sequence is not whole 32-token chunks"
    elif opt[2] != 1:
        why = "groups != 1"
    elif nchain > _hpk.PKH_MAX_PIECES:
        why = f"{nchain} chains > {_hpk.PKH_MAX_PIECES} (DUMP base table)"
    elif sm - min(m, nchain) < max(1, int(HY["min_srv"])):
        why = f"{sm - min(m, nchain)} server SMs < {HY['min_srv']}"
    elif rah and mask != 31:
        why = f"PKH-RAH needs mask 31 (got {mask})"
    elif rah and _hpk.pkh_first_min([lens[c_ // H] // _hpk.C for c_ in range(nchain)], m) < _hpk.NST * warm:
        why = f"PKH-RAH: a chain CTA's first piece < 5 J0 = {_hpk.NST * warm} chunks (the m-th largest chain)"
    else:
        try:
            _hpk.ring_params(opt[0], mask, opt[1])
        except ValueError as ex:
            why = f"ring options invalid ({ex})"
    if why is not None:
        HY["routed"][HY["key"]] = dict(why=f"PKH not routable ({why}): k8", nch=nchain, sm=sm, pkh_m=m)
        ent = dict(sched=(soff, schain, spt0, sptn, ssrc, sdst, G, _dummy_exp(dev)[1]), p31=0, p32=0)
        HY["ptr"][pkey] = ("k8pkh", pkey)
        HY["bufs"][("k8pkh", pkey)] = ent
        HY.setdefault("fast", {})[fk] = dict(t=fz, v=tuple(t_._version for t_ in fz), ent=ent, ptr=("k8pkh", pkey), npc=0)
        return ent["sched"] + (0, 0)
    ckey = ("entpkh", HY["key"], p31, p32, int(p37), m, opt, H, tuple(cu)) + rk
    ent = HY["bufs"].get(ckey)
    if ent is None:
        chain_ids = list(range(nchain))
        P = _hpk.build_packed(chain_ids, [lens[c_ // H] for c_ in chain_ids], sm, mask, m, opt[0], opt[1], warm, ramp,
                              min_srv=HY["min_srv"], rah=rah)
        e = _hpk.emulate_packed(P)
        if not e["ok"]:
            raise RuntimeError(f"pkh: the packed plan fails emulation: {e['errors'][:3]}")
        lay = P["layout"]
        rows = (lay["total"] + 639) // 640 + 1
        bkey = ("buf", HY["key"], "pkh", P["m"], P["npc"], tuple(P["chunks"])) + rk
        buf = HY["bufs"].get(bkey)
        if buf is None or buf.shape[0] < rows or buf.device != dev:
            buf = torch.zeros(rows, 160, dtype=torch.float32, device=dev)
            HY["bufs"][bkey] = buf
        i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
        sched = (i32(P["soff"]), i32(P["schain"]), i32(P["spt0"]), i32(P["sptn"]), i32(P["ssrc"]), i32(P["sdst"]), sm, buf)
        meta = dict(nch=P["nch"], nsrv=P["nsrv"], wr=P["D"], ring=P["ring"], groups=1, dc=False, mask=mask, mode="pkh", f=P["f"],
                    served=P["served_chunks"], total=P["total_chunks"], srv_min=min(P["srv_chunks"]), srv_max=max(P["srv_chunks"]),
                    units=len(P["schain"]) - P["npc"], ring_bytes_used=P["ring_bytes_used"], layout=lay, grid=sm, warm=warm,
                    pkh_m=P["m"], npc=P["npc"], makespan=P["makespan"], ppc=P["ppc"], first_min=P["first_min"])
        if rah:
            meta.update(rah=True, ramp=ramp)      # pkh4 PKH-RAH (stage-1 meta unchanged)
        ent = dict(sched=sched, p31=p31, p32=p32, meta=meta, hdr=i32(P["hdr"]), npc=P["npc"],
                   bases=torch.tensor(P["bases"], dtype=torch.int64, device=dev), lay=lay)
        HY["bufs"][ckey] = ent
    _write(ent)
    HY["ptr"][pkey] = ckey
    HY.setdefault("fast", {})[fk] = dict(t=fz, v=tuple(t_._version for t_ in fz), ent=ent, ptr=ckey, npc=ent["npc"])
    return ent["sched"] + (ent["p31"], ent["p32"])


# f35 SEP (P35_ 1, the 4th cell): k8 chain + a TIRx-style SEPARATE prep kernel (f = 1, no L2 ring).  Two launches of ONE compiled kernel
# (the DC v2 hybrid + SEP): the PREP launch (grid = SMs - chains, plan = hyplan32's server units, header NCH = 0: every CTA a server, each
# record stored at its DUMP address + a per-chunk ready flag) on a side stream, then the CHAIN launch (grid = chains, plan = k8's chain
# pieces, header NCH = chains, no servers: DC REPLAY loads behind a flag poll) on the caller's stream; the caller's stream then waits for
# the side stream (fork / join per call: graph-capturable).  One buffer per (key, plan): the prep view starts SEP35_DELTA bytes before the
# chain view (DELTA = 5 WS_REC = 277 rows of 640 B), its header's RING is the chain's + DELTA and its DUMP bases are the chain's + 5, so
# both views address the same records and flags.  Eager calls rewrite headers + bases and zero the flags; graph replays reuse them (the
# chain CTAs zero their flags at kernel end).  Routing: one whole chain per CTA, full chunks, >= HY['min_srv'] idle SMs, mask 31,
# <= SEP35_STRIDE chunks per chain; otherwise the launch is k8's (HY['routed'] says why).
SEP35_STRIDE = 4096
SEP35_DELTA = 5 * _hp32.WS_REC
HY.setdefault("side", {})


def _sep35_side(dev):
    s = HY["side"].get(dev.index)
    if s is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("f35 SEP: run the arm eagerly before CUDA graph capture (side stream)")
        s = torch.cuda.Stream(device=dev)
        HY["side"][dev.index] = s
    return s


def _sep35_hdr(nch, nsrv, poff, cnt, ring, nunit):
    hdr = [0] * _hp32.HDR_W
    hdr[_hp32.H_MAGIC], hdr[_hp32.H_NCH], hdr[_hp32.H_WR], hdr[_hp32.H_MODE], hdr[_hp32.H_NSRV] = _hp32.MAGIC, nch, 2, 0, nsrv
    hdr[_hp32.H_CNT], hdr[_hp32.H_RING], hdr[_hp32.H_MASK], hdr[_hp32.H_NUNIT] = cnt, ring, 31, nunit
    hdr[_hp32.H_NG], hdr[_hp32.H_GI], hdr[_hp32.H_RM], hdr[_hp32.H_RI], hdr[_hp32.H_DC] = _hp32.NST, 1, 1, 0, 1
    for i, v in enumerate(poff):
        hdr[_hp32.H_POFF + i] = v
    return hdr


def _sep35_plan(ch, tn, sm, min_srv):
    """pure-python plans of one SEP call: (chain plan, prep plan, layout, meta).  Each plan = (soff, schain, spt0, sptn, ssrc, sdst, grid,
    header, bases); the chain plan's bases address the chain view, the prep plan's the prep view (+ DELTA / WS_REC)."""
    nch = len(ch)
    chunks = [t // _hp32.C for t in tn]
    nsrv = sm - nch
    lay = _hp32.layout(nch, sum(chunks))
    bases = _hp32.dump_bases(chunks, lay["K"])
    dr = SEP35_DELTA // _hp32.WS_REC
    c_plan = (list(range(nch + 1)), list(ch), [0] * nch, list(tn), [-1] * nch, [-1] * nch, nch,
              _sep35_hdr(nch, 0, [nch] * (nch + 1), lay["cnt"], lay["ring"], 0), bases)
    srv = _hp32.assign(chunks, 31, nsrv, 1)
    sch, st0, stn, ssr, sds, poff = [], [], [], [], [], [0] * (nsrv + 1)
    for k in range(nsrv):
        poff[k] = len(sch)
        for j, c0, n in srv[k]:
            sch.append(ch[j]); st0.append(c0 * _hp32.C); stn.append(n * _hp32.C); ssr.append(-1); sds.append(j)
        poff[k + 1] = len(sch)
    p_plan = ([0] * (nsrv + 1), sch, st0, stn, ssr, sds, nsrv,
              _sep35_hdr(0, nsrv, poff, lay["cnt"] + SEP35_DELTA, lay["ring"] + SEP35_DELTA, len(sch)), [b + dr for b in bases])
    srv_chunks = [sum(n for _, _, n in x) for x in srv]
    meta = dict(nch=nch, nsrv=nsrv, mode="sep", f=1.0, served=sum(srv_chunks), total=sum(chunks), srv_min=min(srv_chunks),
                srv_max=max(srv_chunks), units=len(sch), layout=lay, flags_bytes=nch * SEP35_STRIDE * 4,
                dump_bytes=sum(chunks) * _hp32.WS_REC)
    return c_plan, p_plan, lay, meta


def _sep35_sched(plan, cu_t, H, dev, p31, full_chunks):
    """-> ((chain soff, schain, spt0, sptn, ssrc, sdst, G, expt), (prep ... , G, expt)) or None (not routable: k8)."""
    soff, schain, spt0, sptn, ssrc, sdst = plan
    mask = (p31 >> 2) & 31
    pkey = ("sep35", HY["key"], p31, soff.data_ptr(), schain.data_ptr(), sptn.data_ptr(), cu_t.data_ptr())
    if torch.cuda.is_current_stream_capturing():
        ent = HY["bufs"].get(HY["ptr"].get(pkey))
        if ent is None:
            raise RuntimeError("f35 SEP: run the arm eagerly before CUDA graph capture")
        return ent["sched"]
    so, ch = soff.tolist(), schain.tolist()
    t0, tn, sr, ds = spt0.tolist(), sptn.tolist(), ssrc.tolist(), sdst.tolist()
    cu = cu_t.tolist()
    npc = so[-1]
    one_piece = (so == list(range(npc + 1)) and not any(t0[:npc]) and all(x == -1 for x in sr[:npc] + ds[:npc])
                 and all(tn[j] == cu[ch[j] // H + 1] - cu[ch[j] // H] for j in range(npc)) and bool(full_chunks))
    sm = _sm_count(dev)
    ok = (mask == 31 and _hp32.route_ok(npc, sm, mask, one_piece, HY["min_srv"])
          and max(tn[:npc]) // _hp32.C <= SEP35_STRIDE)
    if not ok:
        HY["routed"].setdefault(HY["key"], dict(why="SEP not routable (k8)", nch=npc, sm=sm, one_piece=one_piece))
        return None
    ckey = ("ent35", HY["key"], p31, tuple(so), tuple(ch), tuple(tn), tuple(cu))
    ent = HY["bufs"].get(ckey)
    if ent is None:
        c_plan, p_plan, lay, meta = _sep35_plan(ch[:npc], tn[:npc], sm, HY["min_srv"])
        rows = (SEP35_DELTA + lay["total"] + 639) // 640 + 1
        buf = torch.zeros(rows, 160, dtype=torch.float32, device=dev)
        dr = SEP35_DELTA // 640
        views = (buf[dr:], buf[:rows - dr])                    # chain view, prep view (DELTA bytes earlier)
        i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
        sched, hdrs = [], []
        for P, ex in zip((c_plan, p_plan), views):
            sched.append((i32(P[0]), i32(P[1]), i32(P[2]), i32(P[3]), i32(P[4]), i32(P[5]), P[6], ex))
            hdrs.append((ex, i32(P[7]), torch.tensor(P[8], dtype=torch.int64, device=dev)))
        meta["grid"] = (c_plan[6], p_plan[6])
        ent = dict(sched=tuple(sched), hdrs=hdrs, lay=lay, meta=meta, buf=buf)
        HY["bufs"][ckey] = ent
    for ex, hdr, bs in ent["hdrs"]:
        w32 = ex.reshape(-1).view(torch.int32)
        w64 = ex.reshape(-1).view(torch.int64)
        w64[:bs.numel()].copy_(bs)
        w32[_hp32.HDR_OFF // 4:_hp32.HDR_OFF // 4 + _hp32.HDR_W].copy_(hdr)
    cw = ent["hdrs"][0][0].reshape(-1).view(torch.int32)
    r0 = ent["lay"]["ring"] // 4
    cw[r0:r0 + npc * SEP35_STRIDE].zero_()                    # the flags (chain view)
    HY["ptr"][pkey] = ckey
    HY["meta"][HY["key"]] = ent["meta"]
    HY["last"] = ent
    return ent["sched"]


def _tprobe_buf(G: int, dev: torch.device):
    if _TPROBE:
        tensor = torch.zeros(G * 64, dtype=torch.int64, device=dev)
        LAST_TPROBE[0] = tensor
        return tensor
    key = dev.index
    tensor = _DUMMY_TPR.get(key)
    if tensor is None:
        tensor = torch.zeros(64, dtype=torch.int64, device=dev)
        _DUMMY_TPR[key] = tensor
    return tensor


@torch.no_grad()
def _launch_forward(
    q,
    k,
    v,
    g,
    beta,
    scale,
    out,
    A_log,
    dt_bias,
    lower_bound,
    initial_state=None,
    final_state=None,
    cu_seqlens=None,
    sched=None,
    export=None,
    gate2=0,
    has_split=False,
    beta_tma=False,
    bf16_dv=True,
    beta_bf16=True,
    qk_rowpair=False,
    rcp_decor=True,
    rf_hoist=True,
    restore_tail=False,
    gram_w9=0,
    reg_mode=0,
    full_chunks=False,
    lower_bound_m5=False,
    approximate_split=False,
    prep_peel=False,
    cluster_size=1,
    gate_roll=False,
    partial_tma=True,
    trace=0,
    p2=0,
    p3=0,
    p4=0,
    p5=0,
    p6=0,
    p7=0,
    p8=0,
    p9=0,
    p10=0,
    p11=0,
    p12=0,
    p13=0,
    p14=0,
    p15=0,
    p16=0,
    p18=0,
    p19=0,
    p20=0,
    p21=0,
    p23=0,
    p24=0,
    p25=0,
    p26=0,
    p27=0,
    p28=0,
    p29=0,
    p30=0,
    p31=0,
    p32=0,
    p33=0,
    p34=0,
    p35=0,
    p36=0,
    p37=0,
    p38=0,
    p40=0,
    p42=0,
    p43=0,
    p44=0,
):
    dev = q.device
    B, T, H, K = v.shape         # G2b: H = the v heads (q / k carry H // GVR under P44_ GVM, else H)
    assert K == D
    Hqk = H // ((int(p44) >> 5) & 15) if (int(p44) >> 4) & 1 else H
    qf = q.view(T * B, Hqk, D)
    kf = k.view(T * B, Hqk, D)
    vf = v.view(T * B, H, D)
    qkv_ts = (int(qf.stride(0)), int(kf.stride(0)), int(vf.stride(0)))
    if qkv_ts == (Hqk * D, Hqk * D, H * D) or T * B == 1:
        qkv_ts = None                # compact q / k / v (or one row: no token stride): the kernel and its key as before
    else:
        # GDN L2: row-strided q / k / v (e.g. views of vLLM's conv output [T, (2 H_qk + H_v) 128]) -> the kernel variant compiled for
        # these token strides (part of its key).  TMA: 16 B aligned bases and token strides, heads packed in a row.  The P2_ bit-0 L2
        # prefetch hint computes dense row offsets: dropped (a hint; no numerical effect).
        if not (all(int(x.stride(1)) == D and int(x.stride(2)) == 1 and x.data_ptr() % 16 == 0 for x in (qf, kf, vf))
                and all(ts % 8 == 0 for ts in qkv_ts) and not int(p43)):
            raise ValueError(f"row-strided q / k / v: strides {qf.stride()} {kf.stride()} {vf.stride()} need heads packed in a row, "
                             f"16 B aligned bases and token strides, no P43_ PHM")
        p2 = int(p2) & ~1
    if int(p44) & 1:
        # gdn G2a SG (P44_ bit 0): the scalar gate z [B, T, H] (persistent/kernel.py: beta's TMA box; the scan reads z from it)
        assert not int(p43) and tuple(g.shape) == (B, T, H), f"P44_ SG: g {tuple(g.shape)} must be [B, T, H] = {(B, T, H)}, no PHM"
        gf = g.view(T * B, H)
    else:
        gf = g.view(T * B, H, D)
    if int(p43):
        H = 2 * int(p43) * H     # U3d PHM: kernel heads [mains | transfers]; beta_k / A_log / dt_bias come per kernel head
    HY["ph_hn"] = (H // 2) if int(p43) else 0       # U2: the PH + CPD pairing (hyplan32.cp_src_ph) needs H_in N
    bf_ = beta.view(-1, H)
    of = out.view(-1, H, D)      # cp1: the CP call's output holds T + L1 rows (Phi after the user rows)

    if cu_seqlens is None:
        cu_t = torch.tensor([0, B * T], dtype=torch.int32, device=dev)
        nseqs = 1
    else:
        cu_t = cu_seqlens.to(torch.int32)
        nseqs = int(cu_seqlens.numel()) - 1

    store_final_state = final_state is not None
    if final_state is None:
        final_state = torch.empty(nseqs, H, D, D, dtype=torch.float32, device=dev)
    have_state = 1 if initial_state is not None else 0
    st = initial_state if initial_state is not None else final_state
    if st.dtype != torch.float32:
        st = st.float()

    if sched is None:
        chains = nseqs * H
        soff = torch.arange(chains + 1, dtype=torch.int32, device=dev)
        schain = torch.arange(chains, dtype=torch.int32, device=dev)
        spt0 = torch.zeros(chains, dtype=torch.int32, device=dev)
        sptn = cu_t.diff().to(torch.int32).repeat_interleave(H)
        ssrc = torch.full((chains,), -1, dtype=torch.int32, device=dev)
        sdst = ssrc
        mid, mfl = _dummy_mid(dev)
        fepoch = 1
        G = chains
    else:
        (soff, schain, spt0, sptn, ssrc, sdst, G, mid, mfl, fepoch) = sched
    if export is None:
        exp_ws, expt = _dummy_exp(dev)
        do_export, export_seq, nc2 = 0, 0, 1
    else:
        exp_ws, expt, export_seq, nc2 = export
        do_export = 1
    assert not p12, "P12_ (S4) retired in U4; see old/kda_b200_persistent_retired_u4/"
    sep35 = None
    if int(p35) & 1:
        # f35 SEP: two launches (prep on a side stream, then the chain), or k8 when not routable
        assert export is None and int(p32) & HY32_DC, "f35 SEP: the DC v2 hybrid (expt slot)"
        sep35 = _sep35_sched((soff, schain, spt0, sptn, ssrc, sdst), cu_t, H, dev, int(p31), bool(full_chunks))
        if sep35 is None:
            p31, p32, p35 = 0, 0, 0
        else:
            soff, schain, spt0, sptn, ssrc, sdst, G, expt = sep35[0]
    if int(p35) & 1:
        pass
    elif int(p31) or (int(p30) & 3):
        # d31: the hybrid (P31_) and the d30 DUMP / REPLAY arms (P30_) share one workspace per HY['key'] (hyplan.layout); the hybrid
        # plan replaces k8's (grid = SM count) unless routing sends the launch back to k8 (p31 -> 0)
        assert export is None, "d31 workspace uses the expt slot"
        if int(p33) & 2:
            # d33 MR releases cons(n) only with (or after) the acquire of ready(n + 1): per-instance rings, >= 2 slots
            assert HY["ring"] == "inst" and int(HY["slots"]) >= 2, "d33 MR: per-instance rings of >= 2 slots"
        if int(p32):
            # d32: the v2 hand-off (hyplan32); routing failure drops both P31_ and P32_ (the launch is k8's)
            soff, schain, spt0, sptn, ssrc, sdst, G, expt, p31, p32 = _hy32_sched((soff, schain, spt0, sptn, ssrc, sdst), cu_t,
                                                                                  H, dev, int(p31), int(p32), bool(full_chunks), G,
                                                                                  int(p37), int(p40), int(p42))
            if int(p32) & HY32_PKH:
                has_split = False       # pkh PKH: the packed plan has whole chains only (k8's split hand-offs are not in it)
            if (int(p40) & 2147483648) and not int(p31):
                # rah RAH: routing sent the launch back to k8 -> RA (a REPLAY-only body otherwise) goes too
                p40 = 0
                p42 = 0        # kl: the k8 fallback has no RA chain
                r_ = HY["routed"].get(HY["key"])
                if isinstance(r_, dict):
                    r_["rah_dropped"] = True
            elif ((int(p42) >> 120) & 1) and not int(p31):
                # lk8 (P42_ bit 120): the k8 fallback has no servers, so no lz frame -> the lz bits + LK8 go (CP bits stay: a CP launch
                # that cannot route still fails loudly at the CPD assert, as without LK8)
                p42 = int(p42) & ~((1048575 << 27) | (1 << 120))
        else:
            soff, schain, spt0, sptn, ssrc, sdst, G, expt, p31 = _hy_sched((soff, schain, spt0, sptn, ssrc, sdst), cu_t, H, dev,
                                                                           int(p30), int(p31), bool(full_chunks), G)
            if (int(p40) & 4) and (int(p30) & 3) == 2 and not torch.cuda.is_current_stream_capturing():
                # v45 SHR: chain pair (2j, 2j+1) must be one sequence -> one piece per chain, pieces in chain order, H even
                _so, _ch = soff.tolist(), schain.tolist()
                if H % 2 or _so != list(range(len(_so))) or _ch[:_so[-1]] != list(range(_so[-1])):
                    raise ValueError("v45 SHR: needs one piece per chain in chain order and an even H")

    tfn = _get_compiled(
        H,
        dev,
        gate2,
        mid.dtype == torch.bfloat16,
        has_split=has_split,
        do_export=bool(do_export),
        have_state=bool(have_state),
        beta_tma=beta_tma,
        bf16_dv=bf16_dv,
        beta_bf16=beta_bf16,
        qk_rowpair=qk_rowpair,
        rcp_decor=rcp_decor,
        rf_hoist=rf_hoist,
        restore_tail=restore_tail,
        gram_w9=gram_w9,
        reg_mode=reg_mode,
        store_final_state=store_final_state,
        full_chunks=full_chunks,
        lower_bound_m5=lower_bound_m5,
        approximate_split=approximate_split,
        prep_peel=prep_peel,
        cluster_size=cluster_size,
        gate_roll=gate_roll,
        partial_tma=partial_tma,
        trace=trace,
        p2=p2,
        p3=p3,
        p4=p4,
        p5=p5,
        p6=p6,
        p7=p7,
        p8=p8,
        p9=p9,
        p10=p10,
        p11=p11,
        p12=p12,
        p13=p13,
        p14=p14,
        p15=p15,
        p16=p16,
        p18=p18,
        p19=p19,
        p20=p20,
        p21=p21,
        p23=p23,
        p24=p24,
        p25=p25,
        p26=p26,
        p27=p27,
        p28=p28,
        p29=p29,
        p30=p30,
        p31=p31,
        p32=p32,
        p33=(int(p33) if (int(p30) & 3 or int(p31) or int(p32)) else 0),
        p34=(int(p34) if int(p32) else 0),
        p35=(int(p35) if int(p32) else 0),
        p36=(int(p36) if trace else 0),
        p37=(int(p37) if int(p32) else (int(p37) & 3145984)),      # c18s: SLOG reaches the REPLAY chain; c18g: + RVW / PST
        p38=int(p38),
        p40=int(p40),
        p42=int(p42),
        p43=int(p43),
        p44=int(p44),
        qkv_ts=qkv_ts,
    )
    if sep35 is not None:
        # f35 SEP: fork -- the prep launch first (it never waits on the chain: deadlock-free in any residency order), on the side
        # stream; then the chain launch on the caller's stream; join
        cur = torch.cuda.current_stream(dev)
        side = _sep35_side(dev)
        side.wait_stream(cur)
        ps = sep35[1]
        tfn(qf, kf, vf, gf, bf_, A_log, dt_bias.view(H, D), st.view(nseqs * H, D, D), final_state.view(nseqs * H, D, D), of,
            cu_t, ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], mid, mfl, exp_ws, ps[7], _tprobe_buf(ps[6], dev), 0, have_state,
            ps[6], do_export, export_seq, nc2, fepoch, float(scale), float(lower_bound) * LOG2E,
            cuda_driver.CUstream(side.cuda_stream))
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    tfn(
        qf,
        kf,
        vf,
        gf,
        bf_,
        A_log,
        dt_bias.view(H, D),
        st.view(nseqs * H, D, D),
        final_state.view(nseqs * H, D, D),
        of,
        cu_t,
        soff,
        schain,
        spt0,
        sptn,
        ssrc,
        sdst,
        mid,
        mfl,
        exp_ws,
        expt,
        _trace_buf((soff, schain, spt0, sptn, ssrc, sdst), G, dev,
                   (HY["last"]["hdr"] if (int(p32) and int(p31) and HY.get("last") is not None and "hdr" in HY["last"]) else None))
        if trace else (_hy_tbuf(G, dev, (CLG_TBUF if ((int(p42) >> 67) & 3) else (R65_TBUF if (int(p37) & 256) else (R64_TBUF if (int(p37) & 16) else 0))))
                       if ((int(p31) & HY_HYT) or (int(p32) & HY32_HYT) or (int(p37) & 272) or ((int(p42) >> 67) & 3)) else _tprobe_buf(G, dev)),
        0,
        have_state,
        G,
        do_export,
        export_seq,
        nc2,
        fepoch,
        float(scale),
        float(lower_bound) * LOG2E,
        stream,
    )
    if sep35 is not None:
        torch.cuda.current_stream(dev).wait_stream(_sep35_side(dev))
    return out, final_state


def fwd_cp(q, k, v, g, beta, scale, out_ext, A_log, dt_bias, lower_bound, init3, fin3, cu_cp, plan):
    """cp1 CP-LB launch (srv/DESIGN.md section 17): ONE varlen launch of the 2N - 1 = 3 sequences [main 0 | main 1 | transfer 1] per head
    (cu_cp = [0, L0, T, T + L1] tokens, chunk-aligned) with the FIXED-route kernel settings (gate2, row-paired Q/K prep, full chunks: the
    lz route's asserts; every sequence boundary is a chunk boundary).  q / k / v / g / beta hold the T user rows; out_ext holds T + L1 rows
    (rows >= T: the transfer's Phi); init3 / fin3 are [3, H, 128, 128] fp32 ([h0, 0, I] / [S_start(1), B_1, M_1], vk).  The P42_ CPD bit
    (KNOBS['p42'] bit 73) makes the transfer read main 1's records (DEDUP) and a zero u tile.  The correction is a separate launch
    (kda_b200/corr.py)."""
    (cu32, soff, schain, spt0, sptn, ssrc, sdst, G, mid, mfl, has_split, full_chunks) = plan
    assert full_chunks and not has_split, "cp1: chunk-aligned whole sequences only"
    assert len(cu_cp) == 4 or ((int(KNOBS.get("p42", 0)) >> 75) & 1 and len(cu_cp) % 2 == 0 and len(cu_cp) >= 6), \
        "r5a: N > 2 pieces need P42_ bit 75 CPN (cu of 2N entries); N = 2 without CPN is cp2's rule 'sequence >= 2'"
    p42 = int(KNOBS.get("p42", 0))
    return _launch_forward(
        q, k, v, g, beta, scale, out_ext, A_log, dt_bias, lower_bound,
        initial_state=init3, final_state=fin3, cu_seqlens=cu32,
        sched=(soff, schain, spt0, sptn, ssrc, sdst, G, mid, mfl, 1),
        gate2=1, has_split=False, beta_tma=True, qk_rowpair=4,
        restore_tail=bool(KNOBS.get("restore_tail", False)), reg_mode=2, full_chunks=True,
        lower_bound_m5=lower_bound == -5.0, approximate_split=False, gate_roll=False, partial_tma=False,
        trace=int(KNOBS.get("trace", 0)),
        **{f"p{i}": int(KNOBS.get(f"p{i}", 0)) for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 23, 24, 25,
                                                           26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40)},
        p42=p42,
        p44=int(KNOBS.get("p44", 0)),      # gdn G2a SG: g [1, T, H] (the CP back end never reads g)
    )


# trace arm of the next fwd() call (trace_persist/trace_persist_run.py sets it; 0 = installed behaviour)
KNOBS = {"trace": 0, "p2": 0, "p3": 0, "p4": 0, "p5": 0, "p6": 0, "p7": 0, "p8": 0, "p9": 0, "p10": 0, "p11": 0, "p12": 0, "p13": 0, "p14": 0, "p15": 0, "p16": 0, "p18": 0, "p19": 0, "p20": 0, "p21": 0, "p23": 0, "p24": 0, "p25": 0, "p26": 0, "p27": 0, "p28": 0, "p29": 0, "p30": 0, "p31": 0, "p32": 0, "p33": 0, "p34": 0, "p35": 0, "p36": 0, "p37": 0, "p38": 0, "p40": 0, "p42": 0, "p43": 0, "restore_tail": False, "min_split_gain": None}
KNOBS["p44"] = 0      # gdn G2a P44_ (bit 0 SG: g is the scalar gate [1, T, H]; kda_b200/api.py sets it for SG-capable arms)

C_TOK = 32  # chunk tokens; split points are chunk-aligned
# Modelled per-piece cost (state seed/export and pipeline refill), in chunks;
# measured B300 chain starts cost about three chunks.
PIECE_OVERHEAD = 3
# Smallest producer or consumer piece, in chunks.
MIN_PIECE = 2
# Split only for this modelled gain: the handoff-capable kernel variant costs
# up to 3% on H96 routes.
MIN_SPLIT_GAIN = 0.05


def _lpt(costs, nslots):
    """Longest-processing-time packing of whole chains; returns (slots, loads)."""
    heap = [(0, slot) for slot in range(nslots)]
    heapq.heapify(heap)
    slots: list[list[int]] = [[] for _ in range(nslots)]
    loads = [0] * nslots
    for chain in sorted(range(len(costs)), key=lambda c: (-costs[c], c)):
        load, slot = heapq.heappop(heap)
        slots[slot].append(chain)
        loads[slot] = load + costs[chain]
        heapq.heappush(heap, (loads[slot], slot))
    return slots, loads


def _wrap_around(chunks, full, span, nslots):
    """McNaughton wrap-around packing at makespan ``span`` (chunks).

    Chains fill slots in order. The chain crossing a slot boundary is cut at a
    chunk boundary: its first part (a producer, full chunks only) starts the
    next slot and its remainder (the consumer) ends the current one. Producers
    lead their slots and never wait, so every consumer's producer runs on a
    resident CTA and the handoff graph cannot deadlock. Returns None when the
    chains do not fit in ``nslots`` slots.
    """
    slots = [[]]
    load = 0
    # Alternate long and short chains so every slot gets a similar mix of
    # chain starts; short chains cost more per chunk than the model assumes.
    ranked = sorted(range(len(chunks)), key=lambda c: (-chunks[c], c))
    order = [
        ranked[i // 2] if i % 2 == 0 else ranked[-1 - i // 2]
        for i in range(len(ranked))
    ]
    for chain in order:
        count = chunks[chain]
        if load + count + PIECE_OVERHEAD <= span:
            slots[-1].append((chain, 0, count))
            load += count + PIECE_OVERHEAD
            continue
        tail = span - load - 2 * PIECE_OVERHEAD
        head = count - tail
        if tail >= MIN_PIECE and MIN_PIECE <= head <= full[chain]:
            slots[-1].append((chain, head, count))
            slots.append([(chain, 0, head)])
            load = head + PIECE_OVERHEAD
        else:
            slots.append([(chain, 0, count)])
            load = count + PIECE_OVERHEAD
        if len(slots) > nslots:
            return None
    return slots


def _split_heads(chunks, full, nslots, span_limit):
    """LPT after cutting a short head off the longest chains.

    Each head is a producer placed before every other piece of its slot, so
    producers never wait; the rest of the chain is a consumer that ends its
    slot. Searches a coarse grid of split counts and head lengths with a
    waiting-aware simulation and returns the best (span, slots) below
    ``span_limit``, where slots hold (chain, first chunk, end chunk), or None.
    """
    order = sorted(range(len(chunks)), key=lambda c: (-chunks[c], c))
    best = None
    for n_split in (8, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        if n_split > len(order):
            break
        cut = order[:n_split]
        room = min(full[c] for c in cut)
        for head in (2, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            if head > room or chunks[cut[-1]] - head < MIN_PIECE:
                break
            # (cost, kind, chain, first chunk, end chunk); kind 0 = producer,
            # 1 = whole chain, 2 = consumer.
            jobs = [
                (chunks[c] + PIECE_OVERHEAD, 1, c, 0, chunks[c])
                for c in order[n_split:]
            ]
            for c in cut:
                jobs.append((head + PIECE_OVERHEAD, 0, c, 0, head))
                jobs.append((chunks[c] - head + PIECE_OVERHEAD, 2, c, head, chunks[c]))
            heap = [(0, slot) for slot in range(nslots)]
            slots = [[] for _ in range(nslots)]
            for job in sorted(jobs, key=lambda j: (-j[0], j[1], j[2])):
                load, slot = heapq.heappop(heap)
                slots[slot].append(job)
                heapq.heappush(heap, (load + job[0], slot))
            ready = {}
            for slot in slots:
                slot.sort(key=lambda j: (j[1], -j[0]))
                t = 0
                for cost, kind, c, _, _ in slot:
                    if kind == 0:
                        t += cost
                        ready[c] = t
            span = 0
            for slot in slots:
                t = 0
                for cost, kind, c, _, _ in slot:
                    if kind == 2:
                        t = max(t, ready[c])
                    t += cost
                span = max(span, t)
            if span < span_limit and (best is None or span < best[0]):
                best = (span, [[j[2:] for j in slot] for slot in slots])
    return best


def _piece_schedule(lens, H: int, nslots: int, dev: torch.device):
    """Pack the (sequence, head) chains onto at most ``nslots`` persistent CTAs.

    Whole-chain LPT is used unless cutting chains lowers the modelled
    makespan. Split schedules use wrap-around packing, with exact FP32 state
    handoffs between the pieces of a chain.
    """
    nchains = len(lens) * H
    chunks = [(lens[c // H] + C_TOK - 1) // C_TOK for c in range(nchains)]
    full = [lens[c // H] // C_TOK for c in range(nchains)]
    G = min(nchains, nslots)
    costs = [count + PIECE_OVERHEAD for count in chunks]
    lpt_slots, loads = _lpt(costs, G)
    items = [[(c, 0, lens[c // H], -1, -1) for c in slot] for slot in lpt_slots]
    nbuf = 0
    span = max(max(costs), -(-sum(costs) // G))
    msg = KNOBS.get("min_split_gain")
    limit = max(loads) * (1 - (MIN_SPLIT_GAIN if msg is None else float(msg)))
    if nchains > G and span <= limit:
        packed = None
        while packed is None and span <= limit:
            packed = _wrap_around(chunks, full, span, G)
            span += 1
        heads = _split_heads(chunks, full, G, span if packed else limit + 1)
        if heads is not None:
            packed = heads[1]
        if packed is not None:
            split = sorted({chain for slot in packed for chain, c0, _ in slot if c0})
            buffer_of = {chain: index for index, chain in enumerate(split)}
            items = [
                [
                    (
                        chain,
                        c0 * C_TOK,
                        min(c1 * C_TOK, lens[chain // H]) - c0 * C_TOK,
                        buffer_of[chain] if c0 else -1,
                        buffer_of[chain] if c1 < chunks[chain] else -1,
                    )
                    for chain, c0, c1 in slot
                ]
                for slot in packed
            ]
            nbuf = len(buffer_of)
    fc, ft0, ftn, fsrc, fdst, off = [], [], [], [], [], [0]
    for slot in items:
        for c, t0, tn, src, dst in slot:
            fc.append(c)
            ft0.append(t0)
            ftn.append(tn)
            fsrc.append(src)
            fdst.append(dst)
        off.append(len(fc))
    i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
    return (
        i32(off),
        i32(fc),
        i32(ft0),
        i32(ftn),
        i32(fsrc),
        i32(fdst),
        len(items),
        nbuf,
    )


def make_plan(offsets, H, dev):
    """Build private scheduling and handoff storage from validated host offsets."""
    lens = [end - start for start, end in zip(offsets, offsets[1:], strict=False)]
    cu32 = torch.tensor(offsets, dtype=torch.int32, device=dev)
    soff, schain, spt0, sptn, ssrc, sdst, G, nbuf = _piece_schedule(
        lens, H, _sm_count(dev), dev
    )
    # Every inter-CTA handoff carries FP32 state.
    mid = torch.empty(max(nbuf, 1), D, D, dtype=torch.float32, device=dev)
    flags = torch.zeros(max(nbuf, 1), dtype=torch.int32, device=dev)
    return (
        cu32,
        soff,
        schain,
        spt0,
        sptn,
        ssrc,
        sdst,
        G,
        mid,
        flags,
        nbuf > 0,
        all(length % C_TOK == 0 for length in lens),
    )


@torch.no_grad()
def fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    out,
    A_log,
    dt_bias,
    lower_bound,
    initial_state=None,
    final_state=None,
    cu_seqlens=None,
    plan=None,
):
    fixed = cu_seqlens is None or int(cu_seqlens.numel()) == 2
    (
        cu32,
        soff,
        schain,
        spt0,
        sptn,
        ssrc,
        sdst,
        G,
        mid,
        mfl,
        has_split,
        full_chunks,
    ) = plan
    # Reset before every launch, including captured launches and graph replays.
    if has_split:
        mfl.zero_()
    # The only route decision is a single sequence versus packed sequences.
    # Single sequences use the fused-gate kernel with row-paired Q/K prep and a
    # per-element partial tail; packed sequences roll the gate scan in
    # eight-row batches and TMA-load partial chunks with row masks. Whether
    # every chunk is full is a static property of the lengths, and a -5 lower
    # bound folds into the gate. Measured on H32/64/96/128 fixed and varlen
    # shapes; there are no per-head-count settings.
    return _launch_forward(
        q,
        k,
        v,
        g,
        beta,
        scale,
        out,
        A_log,
        dt_bias,
        lower_bound,
        initial_state=initial_state,
        final_state=final_state,
        cu_seqlens=cu32,
        sched=(soff, schain, spt0, sptn, ssrc, sdst, G, mid, mfl, 1),
        gate2=1 if fixed else 0,
        has_split=has_split,
        beta_tma=True,
        qk_rowpair=4 if fixed else 8,
        restore_tail=bool(KNOBS.get("restore_tail", False)),
        reg_mode=2,
        full_chunks=full_chunks,
        lower_bound_m5=lower_bound == -5.0,
        approximate_split=False,
        gate_roll=not fixed,
        partial_tma=not fixed,
        trace=int(KNOBS.get("trace", 0)),
        p2=int(KNOBS.get("p2", 0)),
        p3=int(KNOBS.get("p3", 0)),
        p4=int(KNOBS.get("p4", 0)),
        p5=int(KNOBS.get("p5", 0)),
        p6=int(KNOBS.get("p6", 0)),
        p7=int(KNOBS.get("p7", 0)),
        p8=int(KNOBS.get("p8", 0)),
        p9=int(KNOBS.get("p9", 0)),
        p10=int(KNOBS.get("p10", 0)),
        p11=int(KNOBS.get("p11", 0)),
        p12=int(KNOBS.get("p12", 0)),
        p13=int(KNOBS.get("p13", 0)),
        p14=int(KNOBS.get("p14", 0)),
        p15=int(KNOBS.get("p15", 0)),
        p16=int(KNOBS.get("p16", 0)),
        p18=int(KNOBS.get("p18", 0)),
        p19=int(KNOBS.get("p19", 0)),
        p20=int(KNOBS.get("p20", 0)),
        p21=int(KNOBS.get("p21", 0)),
        p23=int(KNOBS.get("p23", 0)),
        p24=int(KNOBS.get("p24", 0)),
        p25=int(KNOBS.get("p25", 0)),
        p26=int(KNOBS.get("p26", 0)),
        p27=int(KNOBS.get("p27", 0)),
        p28=int(KNOBS.get("p28", 0)),
        p29=int(KNOBS.get("p29", 0)),
        p30=int(KNOBS.get("p30", 0)),
        p31=int(KNOBS.get("p31", 0)),
        p32=int(KNOBS.get("p32", 0)),
        p33=int(KNOBS.get("p33", 0)),
        p34=int(KNOBS.get("p34", 0)),
        p35=int(KNOBS.get("p35", 0)),
        p36=int(KNOBS.get("p36", 0)),
        p37=int(KNOBS.get("p37", 0)),
        p38=int(KNOBS.get("p38", 0)),
        p40=int(KNOBS.get("p40", 0)),
        p42=int(KNOBS.get("p42", 0)),
        p43=int(KNOBS.get("p43", 0)),
        p44=int(KNOBS.get("p44", 0)),
    )
