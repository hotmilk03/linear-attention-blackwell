"""kda_prefill: KDA (Kimi Delta Attention) chunked prefill on B200 through the routed arm of the call's shape.

Inputs (B sequences packed along T, B = 1 by default):
  q, k, v      [1, T, H, 128] bf16           (q / k are l2-normalised in the kernel)
  g            [1, T, H, 128] bf16           raw gate pre-activation (the gate is computed in the kernel, lower bound -5)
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
replayed (the inputs are read in place; out / st are the object's tensors; with h0=False the final state is c.fin_box[0])."""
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
    T, H = int(q.shape[1]), int(q.shape[2])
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
    st0 = initial_state if initial_state is not None else torch.zeros(B, H, 128, 128, dtype=torch.float32, device=q.device)
    assert tuple(st0.shape) == (B, H, 128, 128), f"initial_state {tuple(st0.shape)} != {(B, H, 128, 128)}"
    cu = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(B)], dtype=torch.int64, device=q.device)   # int64, as bench/inputs.make
    inp = (q, k, v, g, beta, A_log, dt_bias, cu)
    if routed and B == 1 and not h0 and AR.old_spec(lens, H, h0) is None:
        h0 = True                                        # a routes.json cell without an h0-absent row: its h0 route on a zero state
    c = _call_class(a["world"])(torch, F, a, inp, st0.contiguous(), T, h0)
    c.spec, c.lens, c.h0 = spec, lens, h0
    return c


def kda_prefill(q, k, v, g, beta, A_log, dt_bias, initial_state=None, spec=None, cu_seqlens=None, h0=True):
    c = make_call(q, k, v, g, beta, A_log, dt_bias, initial_state, spec, cu_seqlens, h0)
    c()
    return c.out, (c.st if c.st is not None else c.fin_box[0])
