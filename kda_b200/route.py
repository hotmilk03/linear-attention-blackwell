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
        self.gvm_plan = None
        if (int(a["knobs"].get("p44") or 0) >> 4) & 1:
            # G2b GVM (P44_ bit 4): q / k carry H_qk heads.  flashinfer's persistent launcher keys its plan on q's head count, so this
            # call keeps its own plan of the H_v kernel heads (made here, before any graph capture) and calls the fork's fwd itself
            H = int(v.shape[2])
            offs = [int(x) for x in cu.tolist()]
            self.gvm_plan = F.make_plan(offs, H, q.device)
            self.gvm_fin = None if h0 else torch.empty(len(offs) - 1, H, 128, 128, dtype=torch.float32, device=q.device)

    def refresh(self):
        """reuse with new inputs (kda_b200.api: the reuse contract): nothing to do -- the inputs (self.inp) and h0 (self.st0) are read in
        place on every call"""

    def produce(self):
        if self.h0:
            self.st.copy_(self.st0)

    def main(self):
        import flashinfer
        q, k, v, graw, beta, A_log, dt, cu = self.inp
        if graw.dim() == 3:
            return self._main_sg()
        with AR.knobs(self.F, self.a), swapped(self.F):
            r = flashinfer.recurrent_kda(q, k, v, graw, beta, A_log=A_log, dt_bias=dt, use_qk_l2norm_in_kernel=True,
                                         use_gate_in_kernel=True, lower_bound=LB, initial_state=self.st, output_final_state=not self.h0,
                                         beta_is_logit=True, cu_seqlens=cu, output=self.out, backend="cute-dsl-persistent",
                                         prefill_workspace=self.ws)
        if not self.h0 and isinstance(r, tuple):
            self.fin_box[0] = r[1]
        return r

    def _main_sg(self):
        """gdn G2a SG: g is the scalar gate [1, T, H] (P44_ bit 0, set by api.make_call on an SG-capable persistent arm).  flashinfer's front
        end validates g as [B, T, H, 128], so the call goes to its persistent launcher directly with the arguments recurrent_kda passes
        (scale 128^-0.5, fp32 state in place, the same workspace / plan / output)"""
        import torch
        from flashinfer.kda_prefill_persistent import _launch_persistent_kda
        q, k, v, graw, beta, A_log, dt, cu = self.inp
        B, T, H, D = v.shape          # G2b: H = the v heads (q / k carry H_qk under P44_ GVM)
        assert int(self.a["knobs"].get("p44") or 0) & 1, "route: g [1, T, H] needs a P44_ SG arm (api.make_call sets it)"
        assert tuple(graw.shape) == (B, T, H) and graw.dtype == torch.bfloat16 and graw.is_contiguous(), \
            f"route SG: g {tuple(graw.shape)} {graw.dtype} must be contiguous bf16 {(B, T, H)}"
        if self.gvm_plan is not None:
            # G2b GVM: what _launch_persistent_kda does for this call (plan, state in place / scratch final state), with the H_v plan
            st = self.st if self.st is not None else self.gvm_fin
            with AR.knobs(self.F, self.a), torch.cuda.device(q.device):
                self.F.fwd(q, k, v, graw, beta, D ** -0.5, self.out, A_log, dt, LB, initial_state=self.st, final_state=st,
                           cu_seqlens=self.gvm_plan[0], plan=self.gvm_plan)
            if not self.h0:
                self.fin_box[0] = st
            return self.out, (st if not self.h0 else None)
        with AR.knobs(self.F, self.a), swapped(self.F), torch.cuda.device(q.device):
            r = _launch_persistent_kda(q, k, v, graw, beta, A_log, dt, D ** -0.5, self.st, not self.h0, LB, cu, self.out, self.ws)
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
    the measured arm did); out / st are views of the real heads.  out [1, T, H, 128] bf16; st [1, H, 128, 128] fp32.
    Not reusable with new inputs (no refresh(): the fold layout, h0 included, is a construction-time copy; no routed cell uses pad)"""

    def __init__(self, torch, F, a, inp, st0, T, h0=True):
        from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace
        from .cph import fold_inputs
        self.torch, self.F, self.a = torch, F, a
        q = inp[0]
        H, dev = inp[2].shape[2], q.device          # G2b: the v heads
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
