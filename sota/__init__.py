"""The state-of-the-art KDA prefill kernels the scoreboard compares against, all called through FlashInfer 0.7.2.post1 on the same
inputs and the same FP32 state contract as kda_b200 (initial state read in place, final state written back).

  frost          flashinfer.recurrent_kda(backend="cudnn")    cuDNN FROST (nvidia-cudnn-frontend 1.32.0), default piece cap 16
  frost_k32      the same with the piece cap raised to 32       (cudnn ... piece_chain.CHAIN_MAX_PIECES = 32)
  cake_cp        backend="cake", one sequence, affine CP          (CAKE's own plan)
  cake_cp_k32    the same with 32 CP parts                        (FlashInfer's affine-plan selectors re-cut into 32 parts)
  smallbh_fp32   the small-bh kernel called below the wrapper's bf16-state check, FP32 state in place
  tirx           backend="tirx" (needs tirx-kernels + apache-tvm: sota/install_tirx.sh); B = 1 -> the split variant
  inst           backend="cute-dsl-persistent" (FlashInfer's shipped persistent kernel)
  auto           backend="auto"
  ptx            backend="ptx" (NVlabs kda-for-kda static PTX; FlashInfer ships it for SM103a only): on a B200 sota/ptx_b200.py retargets
                 it to sm_100a at run time (install() patches the CC guards and the cubin build); H in {64, 96}, sequences <= 16384

The *_k32 arms patch module globals: call install_k32() once, in a process that runs only k32 arms (bench/sota_run.py --k32).
Nothing installed is edited on disk."""
import dataclasses

LB = -5.0
NAMES = ("frost", "frost_k32", "cake_cp", "cake_cp_k32", "smallbh_fp32", "tirx", "inst", "auto", "ptx")
BACKEND = {"frost": "cudnn", "cake_cp": "cake", "tirx": "tirx", "inst": "cute-dsl-persistent", "auto": "auto", "ptx": "ptx"}
K = 1024
SMS, CHUNK_CAKE = 148, 32


def candidates(T, H, k32=False):
    """the scoreboard's same-box SOTA set of a B = 1 cell"""
    if k32:
        return ["frost_k32", "cake_cp_k32"] if (H <= 8 or (H <= 16 and T >= 32 * K)) else []
    s = ["frost"] + (["cake_cp"] if (H <= 8 or T >= 32 * K) else [])
    if H == 32 or T == 2 * K:
        s.append("tirx")
    if T <= 8 * K or (H == 32 and T == 32 * K):
        s.append("smallbh_fp32")
    if H % 8 == 0 and (T <= 16 * K or (H, T) == (32, 32 * K) or (H in (16, 8) and T >= 32 * K)):
        s.append("inst")
    return s


def _cut_k(total_tokens, k):
    chunks = total_tokens // CHUNK_CAKE
    cpp = -(-chunks // k)
    return tuple(o * CHUNK_CAKE for o in sorted({min(i * cpp, chunks) for i in range(k + 1)}))


def install_k32(k=32):
    """raise FROST's piece cap to k and re-cut CAKE's affine CP plan into k parts (process-wide)"""
    import cudnn.linear_attention.frost.common.piece_chain as PC
    import flashinfer.kda_prefill as KP
    PC.CHAIN_MAX_PIECES = int(k)
    o_flash, o_cake = KP._flash_kda_affine_token_offsets, KP._select_cake_kda_affine_plan

    def flash_offsets(**kw):
        return None if o_flash(**kw) is None else _cut_k(kw["total_tokens"], int(k))

    def cake_plan(**kw):
        base = o_cake(**kw)
        if base is None:
            return None
        new = _cut_k(kw["total_tokens"], int(k))
        return dataclasses.replace(base, token_offsets=new) if dataclasses.is_dataclass(base) else type(base)(target=base.target, token_offsets=new)
    KP._flash_kda_affine_token_offsets = flash_offsets
    KP._select_cake_kda_affine_plan = cake_plan


class Arm:
    """one SOTA call on fixed buffers: arm() resets the state to st0 and runs; arm.out, arm.st hold the results"""

    def __init__(self, torch, name, inp, st0):
        import flashinfer
        from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace
        assert name in NAMES, name
        base = name[:-4] if name.endswith("_k32") else name
        q, k, v, graw, beta, A_log, dt, cu = inp
        dev = q.device
        self.name, self.st0 = name, st0
        self.out = torch.empty_like(v)
        self.st = st0.clone()
        args, o_arg, cu_arg = [q, k, v, graw, beta], self.out, cu
        if base == "tirx":                                   # B = 1 fixed layout -> the split variant
            T = q.shape[1]
            args = [x.view(1, T, *x.shape[2:]) for x in args]
            o_arg, cu_arg = self.out.view(1, T, *self.out.shape[2:]), None
        kw = {}
        if base == "ptx":                                    # SM103a-only in FlashInfer: retarget to sm_100a on a B200 (sota/ptx_b200.py)
            from . import ptx_b200
            self.ptx = ptx_b200.install()
        if base == "cake_cp":                                # CAKE takes an FP32 state only as an indexed pool; affine CP = no cu
            kw["ssm_state_indices"] = torch.arange(1, dtype=torch.int32, device=dev)
            cu_arg = None
        use_ws = [base != "frost"]

        def make():
            ws = RecurrentKDAPrefillWorkspace(dev) if use_ws[0] else None
            if base == "smallbh_fp32":
                import flashinfer.kda_prefill_cute_small_bh as SB

                def call():
                    SB._run_kda_prefill_cute_small_bh(q=q, k=k, v=v, g=graw, beta=beta, A_log=A_log, dt_bias=dt, scale=None,
                                                      initial_state=self.st, output_final_state=False, lower_bound=LB,
                                                      cu_seqlens=cu, output=self.out, prefill_workspace=ws)
                return call
            kk = dict(kw)
            if ws is not None:
                kk["prefill_workspace"] = ws

            def call():
                flashinfer.recurrent_kda(*args, A_log=A_log, dt_bias=dt, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                                         lower_bound=LB, initial_state=self.st, output_final_state=False, beta_is_logit=True,
                                         cu_seqlens=cu_arg, output=o_arg, backend=BACKEND[base], **kk)
            return call
        self._call = make()
        try:
            self._call()
            torch.cuda.synchronize()
        except ValueError as ex:                             # auto may route to a backend that refuses a caller workspace
            if "prefill_workspace" not in str(ex):
                raise
            use_ws[0] = False
            self._call = make()

    def __call__(self):
        self.st.copy_(self.st0)
        self._call()
