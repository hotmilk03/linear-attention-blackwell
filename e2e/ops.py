"""One KDA prefill call through any backend, on the inputs a model layer produces.

Contract (what a Kimi-style KDA layer has in hand right before the recurrence):
  q, k, v      [1, T, H, 128] bf16, packed sequences (q / k not yet l2-normalised)
  g            [1, T, H, 128] bf16 raw gate pre-activation (the gate function is applied by the backend)
  beta         [1, T, H] bf16 logits
  A_log [H] fp32, dt_bias [H * 128] fp32
  state        [B, H, 128, 128] fp32, v-first ('vk'): the initial state (zeros = fresh start)
  lens         the B sequence lengths
  gate         'softplus': g_t = -exp(A_log) * softplus(g + dt_bias)            (Kimi-Linear-48B, AFM-KDA: unbounded)
               'lb':       g_t = LB * sigmoid(exp(A_log) * (g + dt_bias)), LB = -5 (KDA-sigmoid-1.3B; every bounded kernel)
               'softplus>lb': a softplus model on a bounded kernel: each call first remaps the raw gate (e2e/gate_remap.py, one
                           elementwise pass, part of the call's time) to z with lb * sigmoid(z) = max(g_t, LB), then runs the
                           bounded kernel with A_log = dt_bias = 0

make(name, ...) returns a call object bound to these buffers: .out [1, T, H, 128] bf16; call() runs (it can be captured in a CUDA
graph); every call starts from the same initial state.
  ours         kda_b200.make_call (the routed arm of the shape). Bounded gate only. H not a multiple of 8 and not a routed small-H
               cell (H 1 / 2 / 4, B = 1): zero heads are padded to the next multiple of 8 (.padded; the extra heads cost time and are
               part of the number).
  ours:<spec>  a fixed arm of kda_b200/arms.json
  fla          fla.ops.kda.chunk_kda (Triton; the kernel family vLLM / SGLang ship for Kimi-Linear), gate in kernel; both gates
  fi:<b>[/pool] flashinfer.recurrent_kda(backend=<b>), b in auto / cudnn / cute-dsl-persistent / cake / tirx; lower_bound=None
               selects FlashInfer's unbounded-softplus path; /pool passes the state as an indexed pool (needed by Cake), /pool16 as a bf16 one
  sota:<arm>   an arm of the 12-02 scoreboard adapter (sota/__init__.py: frost, frost_k32, cake_cp, cake_cp_k32, smallbh_fp32, tirx,
               inst, auto), the same calls and FP32 state contract the B = 1 table used; bounded gate only (softplus models: '@lb').
               The *_k32 arms need sota.install_k32() first, in a process that runs no other FROST / Cake arm.
A backend that cannot run a (gate, shape) raises Unsupported; callers record it and go on."""
import torch

LB = -5.0
DK = 128


class Unsupported(Exception):
    pass


def offsets(lens, device, dtype=torch.int32):
    cu = [0]
    for x in lens:
        cu.append(cu[-1] + int(x))
    return torch.tensor(cu, dtype=dtype, device=device)


def _pad_heads(x, Hp):
    H = x.shape[2]
    p = torch.zeros((*x.shape[:2], Hp - H, *x.shape[3:]), dtype=x.dtype, device=x.device)
    return torch.cat([x, p], 2).contiguous()


def resolve_spec(lens, H):
    """the arm 'ours' runs for (lens, H) (H a multiple of 8): the routed arm (old table / unaligned guard / B = 1 table / batch router).
    A cell no table covers (B = 1 at H 24 / 40 / 48 / 64 / 96 and some T) borrows, in order: the batch router's arm if it is an arm;
    the same H's B = 1 old-table row nearest in T; the B = 1 route of H 32 (H >= 24) or of the nearest table H at the same T; k8dhs.
    The borrowed arm is untuned for the cell (its time is an upper bound on ours there)."""
    from kda_b200 import arms as AR, batch
    s = AR.route_batch(list(lens), H, True)
    if s is not None:
        return s
    b = "route:" + batch.route(list(lens), H, True)["arm"]
    if b in AR.ARMS:
        return b
    T = sum(lens)
    if len(lens) == 1:
        rows = [c for c in AR.ROUTES_OLD if c["H"] == H and len(c["lens"]) == 1]
        if rows:
            return min(rows, key=lambda c: abs(c["lens"][0] - T))["spec"]
        for h in ([32] if H >= 24 else []) + sorted((8, 16, 32), key=lambda h: abs(h - H)):
            s = AR.route_of(h, int(T))
            if s is not None:
                return s
    return "route:k8dhs"


class _Ours:
    def __init__(self, spec, q, k, v, g, beta, A_log, dt, state, lens, gate):
        if gate != "lb":
            raise Unsupported("ours: bounded gate only (lb -5); the unbounded softplus gate is not implemented")
        import kda_b200
        from kda_b200 import arms as AR
        H = q.shape[2]
        Hp = -(-H // 8) * 8
        if spec is None and H % 8 and len(lens) == 1 and AR.route_batch(list(lens), H, True) is not None:
            Hp, spec = H, AR.route_batch(list(lens), H, True)   # small-H worlds (H 1 / 2 / 4, B = 1) take H as is
        self.padded, self.H = Hp != H, H
        if self.padded:                       # zero heads: q = k = v = 0 -> their state and output stay 0
            q, k, v, g = (_pad_heads(x, Hp) for x in (q, k, v, g))
            beta = _pad_heads(beta.unsqueeze(-1), Hp).squeeze(-1).contiguous()
            A_log = torch.cat([A_log, A_log.new_zeros(Hp - H)])
            dt = torch.cat([dt, dt.new_zeros((Hp - H) * DK)])
            st = torch.zeros(state.shape[0], Hp, DK, DK, dtype=state.dtype, device=state.device)
            st[:, :H] = state
            state = st
            self.keep = (q, k, v, g, beta, A_log, dt, st)       # the padded copies live as long as the call
        self.spec = spec or resolve_spec(lens, Hp)
        self.c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, initial_state=state, spec=self.spec, cu_seqlens=list(lens))

    @property
    def out(self):
        return self.c.out[:, :, :self.H] if self.padded else self.c.out

    def __call__(self):
        self.c()


class _OursPad64:
    """L1 lever without a kernel change: every sequence padded to a multiple of 64 tokens at its tail with identity tokens (q = k = v = 0,
    beta 0, gate input -1e4 -> gate lb * sigmoid(-inf) = 0, decay 1: the state passes through unchanged, the pad outputs are dropped), so
    an unaligned batch reaches the chunk-64 arms (the batch router's hybrids at H <= 8) instead of k8bet.  H not a multiple of 8 is
    padded with zero heads in the same buffers.  The call does the layout (index_copy of q / k / v / g / beta into the padded buffers),
    ours, and the gather of the real tokens' output: the op time includes the padding."""

    def __init__(self, q, k, v, g, beta, A_log, dt, state, lens, gate, layout_in_op=True):
        self.layout_in_op = layout_in_op    # False ('ours:pad64k'): the kernel alone on laid-out buffers (a serving plugin that copies
        if gate != "lb":                    # into its own buffers anyway gets the layout for free); out = the first call's gather
            raise Unsupported("ours:pad64: bounded gate only")
        if all(int(x) % 64 == 0 for x in lens):
            raise Unsupported("ours:pad64: the call is already aligned (same as ours)")
        import kda_b200
        from kda_b200 import arms as AR
        dev = q.device
        T, H = q.shape[1], q.shape[2]
        Hp = -(-H // 8) * 8
        import pack_inputs as PK
        plens, spec0 = PK.padded_route(lens, Hp)     # B = 1 off the table: the nearest cell's arm, padded to its granule
        po, so = offsets(plens, "cpu").tolist(), offsets(lens, "cpu").tolist()
        self.idx = torch.cat([torch.arange(po[i], po[i] + int(n)) for i, n in enumerate(lens)]).to(dev)
        self.Hp, self.lens, self.mp, self.plens = Hp, [int(x) for x in lens], None, list(plens)
        Tp = po[-1]
        self.src = (q, k, v, g, beta)
        self.bufs = [torch.zeros(1, Tp, Hp, DK, dtype=x.dtype, device=dev) for x in (q, k, v)]
        self.bufs.append(torch.full((1, Tp, Hp, DK), -1e4, dtype=g.dtype, device=dev))
        self.bufs.append(torch.zeros(1, Tp, Hp, dtype=beta.dtype, device=dev))
        self.H = H
        A_p = torch.cat([A_log.reshape(-1).float(), A_log.new_zeros(Hp - H).float()])
        dt_p = torch.cat([dt.reshape(-1).float(), dt.new_zeros((Hp - H) * DK).float()])
        st = torch.zeros(state.shape[0], Hp, DK, DK, dtype=state.dtype, device=dev)
        st[:, :H] = state
        self.layout()
        spec = spec0 or AR.route_batch(plens, Hp, True)
        if spec is None:
            from_ops = resolve_spec(plens, Hp)
            spec = from_ops
        self.spec = spec
        self.c = kda_b200.make_call(*self.bufs[:3], self.bufs[3], self.bufs[4], A_p, dt_p, initial_state=st, spec=spec,
                                    cu_seqlens=plens)
        self.keep = (A_p, dt_p, st)
        self.out_buf = torch.empty_like(v)
        if not layout_in_op:
            self.c()
            torch.index_select(self.c.out[:, :, :self.H], 1, self.idx, out=self.out_buf)

    def layout(self):
        if self.Hp == self.H:                # one fused pass (e2e/pack_inputs.py, the serving plugin's pack); e2e14's index_copy_
            import pack_inputs as PK         # scatter cost 200-370 us at 8K-16K x H32
            if self.mp is None:
                self.mp = PK.layout(self.lens, 64, self.idx.device, plens=self.plens)[1]
            q, k, v, g, beta = self.src
            PK.pack(self.mp, q, k, v, g, beta, None, None, self.bufs, remap=False)
            return
        for b, s_ in zip(self.bufs, self.src):
            b[:, :, :self.H].index_copy_(1, self.idx, s_.reshape(*s_.shape[:2], self.H, *s_.shape[3:]) if s_.dim() == 4 else s_)

    @property
    def out(self):
        return self.out_buf

    def __call__(self):
        if self.layout_in_op:
            self.layout()
        self.c()
        if self.layout_in_op:
            torch.index_select(self.c.out[:, :, :self.H], 1, self.idx, out=self.out_buf)


class _Fla:
    def __init__(self, q, k, v, g, beta, A_log, dt, state, lens, gate):
        from fla.ops.kda import chunk_kda
        self.f = chunk_kda
        self.args = (q, k, v, g, beta)
        self.st0 = state
        self.kw = dict(A_log=A_log, dt_bias=dt, output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                       use_beta_sigmoid_in_kernel=True, state_v_first=True,
                       cu_seqlens=offsets(lens, q.device, torch.long) if len(lens) > 1 else None)
        if gate == "lb":
            self.kw.update(safe_gate=True, lower_bound=LB)
        self.out = torch.empty_like(v)
        self.st = state.clone()
        self()

    def __call__(self):
        o, st = self.f(*self.args, initial_state=self.st0, **self.kw)
        self.out.copy_(o)
        self.st.copy_(st)


class _FI:
    """backend 'b', 'b/pool' or 'b/pool16'. /pool: the state is passed as an indexed fp32 pool (ssm_state_indices = 0..B-1), the vLLM
    contract; FlashInfer's Cake prefill takes an fp32 state only that way. /pool16: the same pool in bf16 — with the unbounded gate
    (lower_bound=None) 0.7.2.post1 selects a bf16-state Cake module even for an fp32 pool ("initial_state has wrong dtype", e2e6).
    /pool16fx: also no cu_seqlens for a single sequence (fixed layout), which Cake's unbounded affine CP requires (H <= 16, T >= 8K)."""

    def __init__(self, backend, q, k, v, g, beta, A_log, dt, state, lens, gate):
        import flashinfer
        from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace
        backend, _, pool = backend.partition("/")
        self.out = torch.empty_like(v)
        if pool.startswith("pool16"):       # e2e6: FlashInfer 0.7.2.post1 routes the unbounded gate to bf16-state Cake modules only
            state = state.to(torch.bfloat16)
        fixed = pool.endswith("fx") and len(lens) == 1   # one sequence without cu_seqlens: Cake's affine CP needs the fixed layout
        self.st0, self.st = state, state.clone()
        # always pass cu_seqlens (without it a [1, T] call is taken for decode); int64 except cuDNN, because the packed cute-dsl
        # prefill refuses int32 cu_seqlens under CUDA graph capture
        cu = offsets(lens, q.device, torch.int32 if backend == "cudnn" else torch.int64)
        kw = dict(A_log=A_log, dt_bias=dt, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                  lower_bound=LB if gate == "lb" else None, initial_state=self.st, output_final_state=False, beta_is_logit=True,
                  cu_seqlens=None if fixed else cu, output=self.out, backend=backend)
        if pool:
            kw["ssm_state_indices"] = torch.arange(len(lens), dtype=torch.int32, device=q.device)
        ws = [RecurrentKDAPrefillWorkspace(q.device) if backend != "cudnn" else None]   # Cake under a graph needs a warmed workspace

        def call():
            self.st.copy_(self.st0)
            k2 = dict(kw)
            if ws[0] is not None:
                k2["prefill_workspace"] = ws[0]
            flashinfer.recurrent_kda(q, k, v, g, beta, **k2)
        self._call = call
        try:
            call()
        except ValueError as ex:
            if "prefill_workspace" not in str(ex):
                raise Unsupported(f"fi:{backend}: {str(ex)[:300]}")
            ws[0] = None
            call()
        except (NotImplementedError, RuntimeError, AssertionError, TypeError) as ex:
            raise Unsupported(f"fi:{backend}: {type(ex).__name__}: {str(ex)[:300]}")

    def __call__(self):
        self._call()


class _Sota:
    def __init__(self, arm, q, k, v, g, beta, A_log, dt, state, lens, gate):
        import sota
        if gate != "lb":
            raise Unsupported(f"sota:{arm}: the scoreboard arms run the bounded gate (lb -5)")
        if arm.startswith("cake_cp") and len(lens) > 1:
            raise Unsupported(f"sota:{arm}: one sequence per call (affine CP, fixed layout)")
        cu = offsets(lens, q.device, torch.int64)
        try:
            self.a = sota.Arm(torch, arm, (q, k, v, g, beta, A_log, dt, cu), state)
        except (ValueError, NotImplementedError, AssertionError, TypeError) as ex:
            raise Unsupported(f"sota:{arm}: {type(ex).__name__}: {str(ex)[:300]}")

    @property
    def out(self):
        return self.a.out

    def __call__(self):
        self.a()


class _FlashKDA:
    """vLLM 0.33.0's KDA prefill for bounded gates (torch.ops._flashkda_C.fwd, MoonshotAI FlashKDA; vLLM's default when the model has a
    gate lower bound): the vLLM call contract (dense q/k/v/g, beta logits, fp32 [N, H, V, K] compact state in, final state out, workspace
    of get_workspace_size).  Needs vLLM's extension (the vLLM venv)."""

    def __init__(self, q, k, v, g, beta, A_log, dt, state, lens, gate):
        if gate != "lb":
            raise Unsupported("vk:flashkda: bounded gate only (softplus models: '@lb')")
        try:
            import vllm._flashkda_C  # noqa: F401
        except Exception as ex:  # noqa: BLE001
            raise Unsupported(f"vk:flashkda: no vLLM FlashKDA extension ({type(ex).__name__}: {str(ex)[:200]})")
        T, H, D = q.shape[1], q.shape[2], q.shape[3]
        self.args = (q, k, v, g, beta)
        self.A, self.dt = A_log.reshape(H).float().contiguous(), dt.reshape(H, D).float().contiguous()
        self.cu = offsets(lens, q.device, torch.int32)
        self.st0 = state
        self.fin = torch.empty_like(state)
        self.out = torch.empty_like(v)
        self.ws = torch.empty(torch.ops._flashkda_C.get_workspace_size(T, H, len(lens)), dtype=torch.uint8, device=q.device)

    def __call__(self):
        q, k, v, g, beta = self.args
        torch.ops._flashkda_C.fwd(q, k, v, g, beta, q.shape[-1] ** -0.5, self.out, self.ws, self.A, self.dt, LB, self.st0, self.fin,
                                  self.cu, None, None)


class _VKTriton:
    """vLLM 0.33.0's Triton KDA prefill (vllm.models.kimi_k3.nvidia.ops.third_party.kda.chunk_kda_with_fused_gate), the path vLLM runs for
    Kimi-Linear-48B (unbounded gate, lower_bound None) and for bounded models where FlashKDA is not chosen.  Either gate, exactly."""

    def __init__(self, q, k, v, g, beta, A_log, dt, state, lens, gate):
        try:
            from vllm.models.kimi_k3.nvidia.ops.third_party.kda import chunk_kda_with_fused_gate as f
        except Exception as ex:  # noqa: BLE001
            raise Unsupported(f"vk:triton: no vLLM ({type(ex).__name__}: {str(ex)[:200]})")
        H = q.shape[2]
        self.f, self.args = f, (q, k, v, g, beta)
        self.kw = dict(A_log=A_log.reshape(H).float(), g_bias=dt.reshape(-1).float(), lower_bound=LB if gate == "lb" else None,
                       output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens=offsets(lens, q.device, torch.int32))
        self.st0 = state
        self.out = torch.empty_like(v)

    def __call__(self):
        self.f(*self.args, initial_state=self.st0, out=self.out, **self.kw)


class _Remapped:
    """gate 'softplus>lb': remap the raw gate into a z buffer, then the bounded call on (z, A_log = 0, dt_bias = 0)"""

    def __init__(self, name, q, k, v, g, beta, A_log, dt, state, lens):
        from gate_remap import remap
        self.remap, self.g, self.A, self.dt = remap, g, A_log, dt
        self.z = torch.empty_like(g)
        remap(g, A_log, dt, out=self.z)
        self.inner = make(name, q, k, v, self.z, beta, torch.zeros_like(A_log), torch.zeros_like(dt), state, lens, "lb")
        self.padded, self.spec = getattr(self.inner, "padded", False), getattr(self.inner, "spec", None)

    @property
    def out(self):
        return self.inner.out

    def __call__(self):
        self.remap(self.g, self.A, self.dt, out=self.z)
        self.inner()


def make(name, q, k, v, g, beta, A_log, dt, state, lens, gate):
    """a call object for backend `name` bound to these buffers"""
    if gate == "softplus>lb":
        return _Remapped(name, q, k, v, g, beta, A_log, dt, state, lens)
    if name in ("ours:pad64", "ours:pad64k"):
        return _OursPad64(q, k, v, g, beta, A_log, dt, state, lens, gate, layout_in_op=name == "ours:pad64")
    if name == "ours" or name.startswith("ours:"):
        return _Ours(name[5:] or None, q, k, v, g, beta, A_log, dt, state, lens, gate)
    if name == "fla":
        return _Fla(q, k, v, g, beta, A_log, dt, state, lens, gate)
    if name.startswith("fi:"):
        return _FI(name[3:], q, k, v, g, beta, A_log, dt, state, lens, gate)
    if name == "vk:triton":
        return _VKTriton(q, k, v, g, beta, A_log, dt, state, lens, gate)
    if name == "vk:flashkda":
        return _FlashKDA(q, k, v, g, beta, A_log, dt, state, lens, gate)
    if name.startswith("sota:"):
        return _Sota(name[5:], q, k, v, g, beta, A_log, dt, state, lens, gate)
    raise ValueError(name)
