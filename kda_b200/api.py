"""kda_prefill: KDA (Kimi Delta Attention) chunked prefill on B200 through the routed arm of the (H, T) cell.

Inputs (one sequence, B = 1):
  q, k, v      [1, T, H, 128] bf16           (q / k are l2-normalised in the kernel)
  g            [1, T, H, 128] bf16           raw gate pre-activation (the gate is computed in the kernel, lower bound -5)
  beta         [1, T, H] bf16                logits (sigmoid in the kernel)
  A_log        [H] fp32, dt_bias [H * 128] fp32
  initial_state [1, H, 128, 128] fp32 ('vk' layout) or None (zeros)
Returns (o [1, T, H, 128] bf16, final_state [1, H, 128, 128] fp32).

make_call() returns the call object instead: its buffers / plans are owned by the object, so call() can be captured in a CUDA graph and
replayed (the inputs are read in place; out / st are the object's tensors)."""
import torch

from . import arms as AR
from . import jit

WORLDS = ("route", "cp", "ph", "cph")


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
    from .cph import CPHCall
    return CPHCall


def make_call(q, k, v, g, beta, A_log, dt_bias, initial_state=None, spec=None):
    """the call object of the routed arm (or of `spec`, any key of arms.json) for this (H, T)"""
    jit.install()
    assert q.dim() == 4 and q.shape[0] == 1, "one sequence per call ([1, T, H, 128])"
    T, H = int(q.shape[1]), int(q.shape[2])
    spec = spec or AR.route_of(H, T)
    if spec is None:
        raise KeyError(f"no routed arm for H {H} T {T}; pass spec= (a key of kda_b200/arms.json)")
    a = AR.arm(spec)
    F = jit.forks()[1 if a["world"] == "cph" else 0]
    st0 = initial_state if initial_state is not None else torch.zeros(1, H, 128, 128, dtype=torch.float32, device=q.device)
    cu = torch.tensor([0, T], dtype=torch.int64, device=q.device)          # int64, as bench/inputs.make
    inp = (q, k, v, g, beta, A_log, dt_bias, cu)
    c = _call_class(a["world"])(torch, F, a, inp, st0.contiguous(), T, True)
    c.spec = spec
    return c


def kda_prefill(q, k, v, g, beta, A_log, dt_bias, initial_state=None, spec=None):
    c = make_call(q, k, v, g, beta, A_log, dt_bias, initial_state, spec)
    c()
    return c.out, c.st
