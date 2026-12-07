"""B200 repro of the 0c crash (fair0c / fair0c3): FlashInfer 0.7.2.post1 recurrent_kda(backend='cudnn') hit `CUDA error: an illegal memory
access` in Kimi H32 rows chunk2k_h0_d32 / agent2k_ctx128k_d32 under 'fi:cudnn@lb~sp' -- the split's long part = ONE 2048-token sequence
with h0, its q / k / v / g / beta handed over as token slices [32:2080] of the step's tensors (offset pointers; e2e/vllm_kda._split_call
take()), its state as a fresh clone (ops._FI).  The same path ran clean at 8K / 15360, multi-piece, GLM H16 2K, and whole-call
(B = 33).  Each variant runs in its OWN subprocess (an illegal access poisons the context) under CUDA_LAUNCH_BLOCKING=1:

  python tests/fi_cudnn_repro.py            all variants; prints 'FIREPRO <variant> OK|CRASH|ERR ...' and a summary line
  python tests/fi_cudnn_repro.py --one V    one variant (the child)

Variants (H, T, h0, inputs as offset slices or fresh contiguous, cu dtype): the crash shape, its controls, and neighbours."""
import argparse
import os
import subprocess
import sys

VARIANTS = {
    # name: (H, T, offset_tokens, h0, slice_inputs) or a list of such calls run in ONE process (in-process history)
    "h32_t2048_h0_slice": (32, 2048, 32, True, True),        # the 0c crash shape (split long part)
    "h32_seq_15360_then_2048": [(32, 15360, 0, True, True), (32, 2048, 32, True, True)],   # agent2k: long-context chunks, then the 2K split
    "h32_t2048_h0_fresh": (32, 2048, 32, True, False),       # same values, fresh contiguous inputs (the proposed guard)
    "h32_t2048_noh0_slice": (32, 2048, 32, False, True),
    "h32_t2048_h0_slice0": (32, 2048, 0, True, True),        # slice at offset 0 (pointer = base)
    "h16_t2048_h0_slice": (16, 2048, 32, True, True),        # GLM H16 2K (ran clean on the box)
    "h32_t8192_h0_slice": (32, 8192, 32, True, True),        # Kimi 8K split (ran clean)
    "h32_t4096_h0_slice": (32, 4096, 32, True, True),
    "h32_t1024_h0_slice": (32, 1024, 32, True, True),
}


def child(name):
    calls = VARIANTS[name]
    for i, c in enumerate(calls if isinstance(calls, list) else [calls]):
        one_call(name + (f"[{i}]" if isinstance(calls, list) else ""), *c)
    print(f"FIREPRO {name} OK", flush=True)


def one_call(name, H, T, off, h0, sl):
    import torch
    import flashinfer
    D, dev, bf = 128, "cuda", torch.bfloat16
    torch.manual_seed(0)
    Tt = T + off
    q, k, v = (torch.randn(1, Tt, H, D, device=dev).to(bf) * 0.5 for _ in range(3))
    g = (torch.randn(1, Tt, H, D, device=dev) * 2).to(bf)
    beta = torch.randn(1, Tt, H, device=dev).to(bf)
    if sl:
        q, k, v, g, beta = (x[:, off:off + T] for x in (q, k, v, g, beta))
    else:
        q, k, v, g, beta = (x[:, off:off + T].contiguous().clone() for x in (q, k, v, g, beta))
    st = (0.1 * torch.randn(1, H, D, D, device=dev)) if h0 else torch.zeros(1, H, D, D, device=dev)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    out = torch.empty_like(v)
    A, dt = torch.zeros(H, device=dev), torch.zeros(H * D, device=dev)
    ptrs = {n: (x.data_ptr() % 1024) for n, x in zip("qkvgb", (q, k, v, g, beta))}
    flashinfer.recurrent_kda(q, k, v, g, beta, A_log=A, dt_bias=dt, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, lower_bound=-5.0,
                             initial_state=st, output_final_state=False, beta_is_logit=True, cu_seqlens=cu, output=out, backend="cudnn")
    torch.cuda.synchronize()
    print(f"FIREPRO-CALL {name} finite={bool(torch.isfinite(out).all())} ptr%1024={ptrs}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None)
    ap.add_argument("--timeout", type=int, default=120)
    a = ap.parse_args()
    if a.one:
        child(a.one)
        return
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1")
    res = {}
    for name in VARIANTS:
        try:
            p = subprocess.run([sys.executable, "-u", __file__, "--one", name], env=env, capture_output=True, text=True, timeout=a.timeout)
            ok = p.returncode == 0 and f"FIREPRO {name} OK" in p.stdout
            if ok:
                for x in p.stdout.strip().splitlines():
                    if x.startswith("FIREPRO"):
                        print(x, flush=True)
                res[name] = "OK"
            else:
                tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
                crash = any("illegal memory access" in x or "CUDA error" in x for x in tail)
                res[name] = "CRASH" if crash else "ERR"
                print(f"FIREPRO {name} {res[name]} rc {p.returncode}", flush=True)
                for x in tail:
                    print("    " + x[:300], flush=True)
        except subprocess.TimeoutExpired:
            res[name] = "TIMEOUT"
            print(f"FIREPRO {name} TIMEOUT", flush=True)
    print("FIREPRO_SUMMARY " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
