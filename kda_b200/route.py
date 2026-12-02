"""Route world: one persistent launch over the whole call (server SMs + chain CTAs, no sequence split).  The call goes through
flashinfer.recurrent_kda(backend="cute-dsl-persistent") with flashinfer's persistent forward module swapped for ours, so the
argument handling (gates, l2norm, beta logits, plan, workspace) is flashinfer 0.7.2.post1's."""
import contextlib
import sys

from . import arms as AR

LB = -5.0
FI_FWD = "flashinfer.kda_kernels.persistent.forward"


@contextlib.contextmanager
def swapped(F):
    """flashinfer's persistent forward module -> F for the duration of one call"""
    import flashinfer.kda_kernels.persistent as pkg
    import flashinfer.kda_kernels.persistent.forward as inst
    sys.modules[FI_FWD] = F
    pkg.forward = F
    try:
        yield
    finally:
        sys.modules[FI_FWD] = inst
        pkg.forward = inst


class RouteCall:
    """out [1, T, H, 128] bf16; st [1, H, 128, 128] fp32 (h0 in, final state out, in place)"""

    def __init__(self, torch, F, a, inp, st0, T, h0=True):
        from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace
        self.torch, self.F, self.a, self.inp = torch, F, a, inp
        q, k, v, graw, beta, A_log, dt, cu = inp
        self.h0, self.st0 = bool(h0), st0
        self.out = torch.empty_like(v)
        self.st = st0.clone() if h0 else None
        self.fin_box = [None]
        self.ws = RecurrentKDAPrefillWorkspace(q.device)

    def produce(self):
        if self.h0:
            self.st.copy_(self.st0)

    def main(self):
        import flashinfer
        q, k, v, graw, beta, A_log, dt, cu = self.inp
        with AR.knobs(self.F, self.a), swapped(self.F):
            r = flashinfer.recurrent_kda(q, k, v, graw, beta, A_log=A_log, dt_bias=dt, use_qk_l2norm_in_kernel=True,
                                         use_gate_in_kernel=True, lower_bound=LB, initial_state=self.st, output_final_state=not self.h0,
                                         beta_is_logit=True, cu_seqlens=cu, output=self.out, backend="cute-dsl-persistent",
                                         prefill_workspace=self.ws)
        if not self.h0 and isinstance(r, tuple):
            self.fin_box[0] = r[1]
        return r

    def correct(self):
        pass

    def __call__(self):
        self.produce()
        self.main()
