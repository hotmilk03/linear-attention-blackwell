"""kda_prefill: KDA (Kimi Delta Attention) chunked prefill on B200 through the routed arm of the call's shape.

Inputs (B sequences packed along T, B = 1 by default):
  q, k, v      [1, T, H, 128] bf16           (q / k are l2-normalised in the kernel)
  g            [1, T, H, 128] bf16           raw gate pre-activation (the gate is computed in the kernel, lower bound -5)
               [1, T, H] bf16                GDN: one scalar gate per (token, head), broadcast over the 128 channels (G2a: B = 1 route /
                                             CP arms of the persistent generator read it as is -- P44_ SG, c.sg True, in place, + SGS on
                                             all such arms but the lz-frame CP ones (_sg_arm: the per-arm default); elsewhere
                                             v-1: expanded on the host at make_call; the call keeps the expansion, so a caller that rewrites
                                             g in place calls c.refresh_gdn() before the next call or replay)
  q, k         [1, T, H_qk, 128] with H % H_qk == 0: GVA (GDN), v-head h reads q / k head h // (H / H_qk).  G2b: with a scalar gate
                                             on an SG arm (contiguous q / k, H / H_qk <= 15) the kernel maps the heads itself (P44_ GVM,
                                             c.gvm True, q / k read in place); elsewhere v-1: repeated on the host (refresh_gdn)
  beta         [1, T, H] bf16                logits (sigmoid in the kernel)
  A_log        [H] fp32, dt_bias [H * 128] fp32
  initial_state [B, H, 128, 128] fp32 ('vk' layout) or None (zeros); rows of zeros give a fresh start for those sequences
  cu_seqlens   None (one sequence of T tokens), a list of the B sequence lengths, or an integer tensor of the B + 1 offsets
  h0           True: the state tensor is read (initial_state or zeros); False: no initial state at all (initial_state must be None;
               the kernel's h0-free path, zero start; routed by the 'absent' rows of routes_old.json)
Returns (o [1, T, H, 128] bf16, final_state [B, H, 128, 128] fp32).

Routing (spec=None): routes_old.json (an exact (lens, H, h0) row), else B = 1: routes.json (h0 absent there runs the cell's h0 route
with a zero state), else B > 1: the batch router (batch.route).  spec= forces any key of arms.json.

make_call() returns the call object instead: its buffers / plans are owned by the object, so call() can be captured in a CUDA graph and
replayed (the inputs are read in place; out / st are the object's tensors; with h0=False the final state is c.fin_box[0]).

Reuse with new inputs (reusable(c)): write the new values INTO the tensors the call was built on (q, k, v, g, beta, A_log, dt_bias and a
contiguous initial_state; same shapes and lengths), call c.refresh() if A_log / dt_bias changed, then c() or a replay of its graph.  The
outputs are those of a fresh make_call on the same values (same launches, same kernel inputs: tests/reuse.py).  refresh() is in place
(no allocation, no host sync: capturable) and not part of c(), so c()'s launches are unchanged.  Per world: route and cp / sf read every
input and h0 in place (refresh is a no-op); ph lays out A_log / dt_bias per kernel head at construction (refresh re-lays them); pad, cph
and cph0 have no refresh() (their constructors copy inputs into their own layouts): rebuild them per call."""
import torch

from . import arms as AR
from . import jit

WORLDS = ("route", "cp", "ph", "cph", "cph0", "pad")


def _call_class(world):
    if world == "route":
        from .route import RouteCall
        return RouteCall
    if world == "cp":
        from .cp import CPCall
        return CPCall
    if world == "ph":
        from .ph import PHCall
        return PHCall
    if world == "pad":
        from .route import PadCall
        return PadCall
    if world == "cph0":
        from .cph import CPH0Call
        return CPH0Call
    from .cph import CPHCall
    return CPHCall


def seq_lens(cu_seqlens, T):
    """the B sequence lengths of a call: None -> [T]; a list / tuple of lengths; an integer tensor of B + 1 offsets"""
    if cu_seqlens is None:
        return [T]
    if isinstance(cu_seqlens, torch.Tensor):
        cu = [int(x) for x in cu_seqlens.tolist()]
        assert cu[0] == 0 and all(b >= a for a, b in zip(cu, cu[1:])), "cu_seqlens: non-decreasing offsets from 0"
        lens = [b - a for a, b in zip(cu, cu[1:])]
    else:
        lens = [int(x) for x in cu_seqlens]
    assert lens and all(x > 0 for x in lens) and sum(lens) == T, f"sequence lengths {lens[:8]} must be > 0 and sum to T = {T}"
    return lens


def _module(a):
    m = a.get("module")
    if m is None:
        m = "persistent_cph" if a["world"] in ("cph", "cph0") else "persistent"
    return jit.generator(m)


def make_call(q, k, v, g, beta, A_log, dt_bias, initial_state=None, spec=None, cu_seqlens=None, h0=True):
    """the call object of the routed arm (or of `spec`, any key of arms.json) for this (lens, H, h0)"""
    jit.install()
    assert q.dim() == 4 and q.shape[0] == 1, "packed sequences: [1, T, H, 128]"
    q_src, k_src, g_src = q, k, g
    # G2a v0 / G2b: a scalar gate stays [1, T, H] and GVA q / k stay [1, T, H_qk, 128] until the arm is known (below)
    q, k, g, gdn = _gdn_expand(q, k, v, g, keep_sg=True, keep_gva=True)
    T, H = int(v.shape[1]), int(v.shape[2])
    rep = H // int(q.shape[2])
    lens = seq_lens(cu_seqlens, T)
    B = len(lens)
    h0 = bool(h0)
    assert h0 or initial_state is None, "h0=False: no initial state (pass initial_state=None)"
    routed = spec is None
    spec = spec or AR.route_batch(lens, H, h0)
    if spec is None:
        raise KeyError(f"no routed arm for lens {lens[:8]} H {H} h0 {h0}; pass spec= (a key of kda_b200/arms.json)")
    a = AR.arm(spec)
    assert B == 1 or a["world"] == "route", f"{spec}: world {a['world']} takes one sequence per call"
    F = _module(a)
    sg = gvm = False
    if g.dim() == 3:
        # G2b GVM: q / k [1, T, H_qk, 128] read in place (the kernel views them as (T, (rep, H_qk), D) with a stride-0 rep mode)
        a_sg = _sg_arm(a, B, rep if (GVM and q.is_contiguous() and k.is_contiguous()) else 1)
        if a_sg is not None:
            a, F, sg = a_sg, _module(a_sg), True        # G2a v0: the kernel reads z [1, T, H] itself (persistent P44_ bit 0)
            gvm = bool((int(a["knobs"]["p44"]) >> 4) & 1)
    if (rep > 1 and not gvm) or (g.dim() == 3 and not sg):
        q, k, g = _gdn_expand(q, k, v, g, keep_sg=sg)[:3]     # v-1: the host expansion (q / k repeated to H_v; g broadcast without SG)
    st0 = initial_state if initial_state is not None else torch.zeros(B, H, 128, 128, dtype=torch.float32, device=q.device)
    assert tuple(st0.shape) == (B, H, 128, 128), f"initial_state {tuple(st0.shape)} != {(B, H, 128, 128)}"
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(B)], dtype=torch.int64, device=q.device)   # int64, as bench/inputs.make
    inp = (q, k, v, g, beta, A_log, dt_bias, cu)
    if routed and B == 1 and not h0 and AR.old_spec(lens, H, h0) is None:
        h0 = True                                        # a routes.json cell without an h0-absent row: its h0 route on a zero state
    c = _call_class(a["world"])(torch, F, a, inp, st0.contiguous(), T, h0)
    c.spec, c.lens, c.h0 = spec, lens, h0
    c.sg, c.gvm = sg, gvm
    if gdn:
        c.gdn_bufs = (q, k, g)                           # the host expansions the kernel reads (they must outlive the call)

        def refresh_gdn():
            """re-expand the GDN inputs (after the caller rewrote q / k / g in place); graph-safe: same buffers.  Inputs the kernel reads in
            place (a scalar gate under SG, H_qk q / k under GVM) need no refresh"""
            _gdn_expand(q_src, k_src, v, g_src, out=c.gdn_bufs)
        c.refresh_gdn = refresh_gdn
    return c


def reusable(c):
    """True when call object c can be reused with new inputs written into its input tensors (the reuse contract above)"""
    return callable(getattr(c, "refresh", None))


GVM = True       # G2b: GVA calls on SG arms map the heads in the kernel (P44_ GVM); False: the v-1 host repeat of q / k everywhere


def _sg_arm(a, B, rep=1):
    """G2a: a copy of arm a with P44_ bit 0 (SG: the persistent kernel loads the scalar gate [1, T, H] itself; own hybrid workspace key
    '_sg'), or None where there is no SG path: another generator (persistent_cph) or world (ph / pad / cph), B > 1 (the varlen route's
    rolled scan), or a knob set that the kernel's SG assert rejects (persistent/kernel.py 'P44_ SG v0').
    P44_ bit 1 SGS (v1: the gate scan once per row, row-scalar decoration) is a per-arm default (e2e23, results/e2e23/PREREG_E2E23.md):
    on (key '_sgs_sg') except on the CP arms with the lz window frame on (P42_ CPD bit 73 + LZS bit 28: cp2SJ, sf:*:on), where SGS was
    neutral (sgs / sg 0.996-1.005; all three are 16K cells): those keep SG only.  Their extra SGS spill (copy 3, the chain-CTA warm
    window) is priced at ~0.05 pt and does not explain it; the likely cause is the 16K CP regime (ksc/plan/gdn/G2A_SGS_SPILL.md, whose
    section 4 test decides whether this rule should key on the cell instead).  An arm whose knobs already set P44_ bit 0 or 1 keeps its
    bits (an explicit mode: e2e/gdn_point.py's ours:sg = 1, SG only; ours:sgs = 2, SG | SGS).
    G2b (ksc/plan/gdn/G2B_DESIGN.md option (a)): rep = H_v / H_qk in 2..15 adds P44_ bit 4 GVM + GVR = rep (bits 5-8; key / name suffix
    '_gvm'): q / k stay [1, T, H_qk, 128] and the kernel's TMA reads k-head h // rep for v-head h.  rep 1 (or > 15): no GVM bits."""
    import copy
    if AR.module_of(a) != "persistent" or a["world"] not in ("route", "cp") or B != 1:
        return None
    if a.get("sg") is False:
        return None          # U3: an arm moved from persistent_cph keeps the v-1 host path until a GDN round gates its SG kernels
    kn = a["knobs"]

    def w(x):
        return int(kn.get(x) or 0)
    if (w("p4") & 5) or (w("p3") & 4) or ((w("p26") >> 5) & 1) or (w("p2") & 1) or ((w("p25") >> 6) & 1) or ((w("p31") >> 9) & 1) \
            or w("p43") or ((w("p7") >> 1) & 1):
        return None          # HALF / R6, SCAN32 (S32), the g L2 prefetch, GPF, SPF, PHM, I6
    sgs = "" if (w("p44") & 3) or (((w("p42") >> 73) & 1) and ((w("p42") >> 28) & 1)) else "_sgs"   # the per-arm SGS default
    assert not (w("p44") >> 4) & 31, f"arm {a.get('name')}: P44_ GVM / GVR come from the call (rep), not the arm"
    gvr = rep if 2 <= rep <= 15 else 0
    gv = "_gvm" if gvr else ""
    a = copy.deepcopy(a)
    a["knobs"]["p44"] = w("p44") | 1 | (2 if sgs else 0) | ((16 | (gvr << 5)) if gvr else 0)
    if a.get("hy", {}).get("key"):
        a["hy"]["key"] = a["hy"]["key"] + sgs + "_sg" + gv
    a["name"] = a.get("name", "arm") + sgs + "_sg" + gv
    return a


def _gdn_expand(q, k, v, g, out=None, keep_sg=False, keep_gva=False):
    """(q, k, g, gdn?): GVA q / k repeated to v's head count (keep_gva: left as is, for the P44_ GVM kernel), a scalar gate [1, T, H]
    broadcast to [1, T, H, 128] (keep_sg: left as is, for the P44_ SG kernel); KDA inputs pass as is.  out: write into these buffers
    (refresh; a scalar gate or H_qk q / k the kernel reads in place is skipped)."""
    H = int(v.shape[2])
    gva = int(q.shape[2]) != H
    sg = g.dim() == 3
    if not (gva or sg):
        return q, k, g, False
    if gva:
        assert H % int(q.shape[2]) == 0 and k.shape[2] == q.shape[2], f"GVA: H_v {H} must be a multiple of H_qk {q.shape[2]}"
    if sg:
        assert tuple(g.shape) == (1, int(v.shape[1]), H), f"scalar gate g {tuple(g.shape)} != (1, T, H_v)"
    rep = H // int(q.shape[2])
    if out is None:
        q2 = q.repeat_interleave(rep, 2).contiguous() if (gva and not keep_gva) else q
        k2 = k.repeat_interleave(rep, 2).contiguous() if (gva and not keep_gva) else k
        g2 = g.unsqueeze(-1).expand(*g.shape, 128).contiguous() if (sg and not keep_sg) else g
        return q2, k2, g2, True
    q2, k2, g2 = out
    if gva and int(q2.shape[2]) == H:                    # (G2b GVM: q2 / k2 are q / k themselves, at H_qk)
        q2.copy_(q.repeat_interleave(rep, 2))
        k2.copy_(k.repeat_interleave(rep, 2))
    if sg and g2.dim() == 4:
        g2.copy_(g.unsqueeze(-1).expand(*g.shape, 128))
    return q2, k2, g2, True


def kda_prefill(q, k, v, g, beta, A_log, dt_bias, initial_state=None, spec=None, cu_seqlens=None, h0=True):
    c = make_call(q, k, v, g, beta, A_log, dt_bias, initial_state, spec, cu_seqlens, h0)
    c()
    return c.out, (c.st if c.st is not None else c.fin_box[0])


def _hy_plans(c):
    """the make_plan tuples call object c launches with (their HY entries are c's): route / pad / cph0 -- flashinfer's workspace c.ws
    (built at the first eager call); cp / sf -- c.plan; ph -- c.mp.plan; cph -- c.lay['plan']"""
    out = []
    e = getattr(getattr(c, "ws", None), "_persistent_kda", None)
    if isinstance(e, dict) and e.get("plan") is not None:
        out.append(e["plan"])
    for p in (getattr(c, "plan", None), getattr(getattr(c, "mp", None), "plan", None)):
        if isinstance(p, tuple):
            out.append(p)
    lay = getattr(c, "lay", None)
    if isinstance(lay, dict) and isinstance(lay.get("plan"), tuple):
        out.append(lay["plan"])
    return out


def release(c):
    """HY lifetime (kda_b200/hylife.py, ksc/plan/unify/HY_LIFETIME.md): the generator's hybrid-workspace cache (forward.HY) forgets call
    object c -- its per-call entries and every shared per-shape entry (hybrid plan + workspace buffer) that no other live, unreleased call
    object uses.  Returns the number of shared entries dropped.  No memory is freed under c: c keeps its workspaces (through its plan)
    until c itself is dropped, so a graph of c stays valid while c lives; drop c and its graphs to free them.  Idempotent; calling c()
    eagerly again afterwards works (its entries are rebuilt / registered again).  A cache that evicts call objects (the vLLM plugin's
    v3 LRU) calls it on eviction, after the side stream is synchronised and the graph reset."""
    from . import hylife
    F = getattr(c, "F", None)
    return sum(hylife.release(F, p) for p in _hy_plans(c)) if F is not None else 0


def hy_stats():
    """per loaded generator: the HY lifetime registry counters (cap, managed / referenced / pinned shared entries, owners, evictions ...)"""
    from . import hylife
    return {F.__name__.rsplit(".", 2)[-2]: hylife.stats(F) for F in jit.loaded_forks()}
