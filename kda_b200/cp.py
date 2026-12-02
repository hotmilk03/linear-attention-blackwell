"""CP world: one sequence split into N pieces per head (context parallel inside one call).  The persistent kernel runs main piece 0
plus 2 (N - 1) transfer sequences (fwd_cp); a back end composes the piece states and corrects the rows of pieces >= 1.
  cu 'cp2' + corr 'cp2'  N = 2, back end Corr2 (cp2_correct)   (cp2SJ arms)
  cu 'cpm' + corr 'r5a'  N pieces (CPN), back end R5Corr (r5a_fused2 / fused3)   (sf arms)
"""
from . import arms as AR
from . import corr as R5

D = 128
LB = -5.0
MIN_PIECE = 20                 # chunks: a piece covers at least LZ0 (15 at J0 0 + RAMP 3) + one window


def cut(a, T):
    """piece-0 chunks of a T-token call"""
    nc = T // 32
    if a["cu"] == "cpm":
        return 5 * round(nc / a["N"] / 5)
    c = 5 * int(round(nc / 10.0))
    if c % 5 or c < MIN_PIECE or nc - c < MIN_PIECE:
        raise ValueError(f"cp2: cut {c} of {nc} chunks")
    return c


class CPCall:
    """the buffers + plan of one CP arm on one (T, H) call.  out [1, T, H, 128] bf16; st [1, H, 128, 128] fp32 (h0 in, final out)"""

    def __init__(self, torch, F, a, inp, st0, T, h0=True):
        self.F, self.torch, self.a = F, torch, a
        q, k, v, graw, beta, A_log, dt, cu = inp
        assert q.shape[0] == 1, "CP: one sequence per call"
        dev = q.device
        H = int(q.shape[2])
        self.T, self.H, self.h0 = T, H, bool(h0)
        self.N = a["N"]
        assert H % 8 == 0, f"SF CP needs a kernel head count H % 8 == 0 (got H {H}); H1 / H2 / H4 go through PH"
        self.L0 = cut(a, T)
        self.L1 = T // 32 - self.L0
        self.r0, self.n1 = self.L0 * 32, self.L1 * 32
        self.inp = (q, k, v, graw, beta, A_log, dt)
        # cu = [0, c1 .. c_{N-1}, T, T + L1, ..] (2N entries); N = 2 is [0, L0, T, T + L1]
        self.cu_cp = R5.cu_of(T, self.N, self.L0) if a["cu"] == "cpm" else [0, self.r0, T, T + self.n1]
        rows = self.cu_cp[-1]
        S = 2 * self.N - 1
        self.out_ext = torch.empty(1, rows, H, D, dtype=q.dtype, device=dev)
        self.out = self.out_ext[:, :T]
        self.init3 = torch.zeros(S, H, D, D, dtype=torch.float32, device=dev)        # [h0, 0 x (N - 1), I x (N - 1)]
        self.init3[self.N:].copy_(torch.eye(D, dtype=torch.float32, device=dev).expand(self.N - 1, H, D, D))
        self.st = self.init3[0:1]                                # [1, H, 128, 128]: h0 in / S_end out (in place)
        self.fin3 = torch.zeros(S, H, D, D, dtype=torch.float32, device=dev)         # [X_1, B_1 .. B_{N-1}, M_1 .. M_{N-1}]
        self.sbuf = torch.zeros(max(1, self.N - 2), H, D, D, dtype=torch.float32, device=dev)   # X_2 .. X_{N-1}
        self.plan = F.make_plan(self.cu_cp, H, dev)
        self.st0 = st0
        if a["corr"] == "r5a":
            self.corr = R5.R5Corr(dev, compose=2, fused=True, il=True, **a["back"])
        else:
            self.corr = R5.Corr2(dev)
        self.dev = dev

    def produce(self):
        if self.h0:
            self.st.copy_(self.st0.view(self.st.shape))
        else:
            self.st.zero_()

    def main(self):
        q, k, v, graw, beta, A_log, dt = self.inp
        with AR.knobs(self.F, self.a, replay_key=False):
            self.F.fwd_cp(q, k, v, graw, beta, D ** -0.5, self.out_ext, A_log, dt, LB, self.init3, self.fin3, self.cu_cp, self.plan)

    def correct(self):
        st_ = self.torch.cuda.current_stream(self.dev).cuda_stream
        if self.a["corr"] == "r5a":
            self.corr.launch(self.out_ext, self.fin3, self.sbuf, self.st, self.H, self.cu_cp, self.T, st_)
        else:
            self.corr.launch(self.out_ext, self.fin3, self.st, self.H, self.r0, self.T, self.n1, True, st_)

    def __call__(self):
        self.produce()
        self.main()
        self.correct()
