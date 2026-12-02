"""Benchmark / test inputs: packed [1, T, H, 128] tensors with the gate parameters of Kimi-Linear-48B layer 5 (32 heads, tiled for
H > 32), seeded.  The scoreboard's inputs."""
import pathlib

import numpy as np
import torch

DATA = pathlib.Path(__file__).resolve().parent / "data"


def make(lens, H, seed=0):
    p = np.load(DATA / "kimi48_gate_L5_L17.npz")
    A32 = np.asarray(p["A_log_5"]).ravel()[:32]
    D32 = np.asarray(p["dt_bias_5"]).reshape(32, 128)
    idx = np.arange(H) % 32
    A_log = torch.tensor(A32[idx], dtype=torch.float32, device="cuda")
    dt = torch.tensor(D32[idx].ravel(), dtype=torch.float32, device="cuda")
    T = sum(lens)
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(1, T, H, 128, device="cuda", generator=g).bfloat16()
    k = torch.randn(1, T, H, 128, device="cuda", generator=g).bfloat16()
    v = torch.randn(1, T, H, 128, device="cuda", generator=g).bfloat16()
    graw = torch.randn(1, T, H, 128, device="cuda", generator=g).bfloat16()
    beta = torch.randn(1, T, H, device="cuda", generator=g).bfloat16()
    cu = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int64, device="cuda")
    return q, k, v, graw, beta, A_log, dt, cu


def make_state(n, H, mode="fp32", seed=1):
    """'fp32': 0.1 randn (continuation prefill), 'fp32z': zeros (fresh prefill)"""
    if mode == "fp32z":
        return torch.zeros(n, H, 128, 128, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed)
    return 0.1 * torch.randn(n, H, 128, 128, device="cuda", generator=g)


def make_inputs(T, H, h0=True):
    """one T-token sequence: (q, k, v, g, beta, A_log, dt_bias, cu), initial state [1, H, 128, 128]"""
    return make([T], H), make_state(1, H, "fp32" if h0 else "fp32z").contiguous()
