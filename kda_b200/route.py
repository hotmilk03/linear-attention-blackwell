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


class PadCall:
    """Pad world: H not divisible by 8 padded to the next multiple of 8 (zero heads; the fold layout with N = 1) and one persistent launch,
    the H8 kernel instance of the arm (the persistent kernels need H % 8 == 0).  The padded inputs are laid out once at construction (as
    the measured arm did); out / st are views of the real heads.  out [1, T, H, 128] bf16; st [1, H, 128, 128] fp32"""

    def __init__(self, torch, F, a, inp, st0, T, h0=True):
        from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace
        from .cph import fold_inputs
        self.torch, self.F, self.a = torch, F, a
        q = inp[0]
        H, dev = q.shape[2], q.device
        s0 = st0 if (st0 is not None and h0) else torch.zeros(1, H, 128, 128, dtype=torch.float32, device=dev)
        self.lay = lay = fold_inputs(torch, inp, s0, 1)
        self.st_w = lay["st_init"].clone()
        self.out_p = torch.zeros(1, lay["L"], lay["Hp"], 128, dtype=torch.bfloat16, device=dev)
        self.out = self.out_p[:, :, :H]
        self.st = self.st_w[:, :H]
        self.ws = RecurrentKDAPrefillWorkspace(dev)

    def main(self):
        import flashinfer
        lay = self.lay
        self.st_w.copy_(lay["st_init"])
        with AR.knobs(self.F, self.a), swapped(self.F):
            flashinfer.recurrent_kda(lay["q"], lay["k"], lay["v"], lay["g"], lay["b"], A_log=lay["A"], dt_bias=lay["dt"],
                                     use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, lower_bound=LB, initial_state=self.st_w,
                                     output_final_state=False, beta_is_logit=True, cu_seqlens=lay["cu"], output=self.out_p,
                                     backend="cute-dsl-persistent", prefill_workspace=self.ws)

    def correct(self):
        pass

    def __call__(self):
        self.main()
