"""Localize the hybrid route's small-input error (e2e13: o rel 0.71 on vLLM dummy-weight magnitudes, right at real scale).

Synthetic inputs shaped like the e2e13 dump (B 1, H 32, T 2048): q, k, v ~ N(0, s^2) with s = 2.9e-6 (dummy-weight scale), z = 1.828125
(constant gate, lb -5), beta logits ~ N(0, 0.005^2), h0 = 0.  Reference: fla chunk_kda on the same bounded gate (fla vs vLLM Triton 4e-4).
Per case: o / final-state rel of a lever ladder of route arms (SRQH -> lz -> rah WTME -> rah -> x5rn -> k8dhs), so the first arm that is
right names the lever; and magnitude sweeps (v alone, q / k alone, both) to find the threshold.

  python e2e/hybrid_diag.py [--T 2048] [--H 32] [--cache a.tgz,b.tgz] [--arms a,b,...]"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
LB = -5.0
LADDER = ["route:SRQH_lzf5dx_rahWTME_x5rnq1_w4", "route:lzf5dx_rahWTME_x5rnq1_w4", "route:rahWTME_x5rnq1_w3", "route:rah_x5rnq1_w3",
          "route:x5rnq1_w3", "route:x5rn_w3", "route:k8dhs"]


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def inputs(T, H, s_qk, s_v, z, seed=0, dev="cuda"):
    g_ = torch.Generator(device=dev).manual_seed(seed)
    r = lambda *sh: torch.randn(*sh, device=dev, generator=g_)            # noqa: E731
    q = (r(1, T, H, 128) * s_qk).bfloat16()
    k = (r(1, T, H, 128) * s_qk).bfloat16()
    v = (r(1, T, H, 128) * s_v).bfloat16()
    g = (torch.full((1, T, H, 128), z, device=dev) if isinstance(z, float) else r(1, T, H, 128) * 2).bfloat16()
    beta = (r(1, T, H) * 0.005).bfloat16()
    return q, k, v, g, beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--cache", default="")
    ap.add_argument("--arms", default=",".join(LADDER))
    ap.add_argument("--ref-only", action="store_true", help="5090 dry run: the reference and the cases only")
    ap.add_argument("--cases", default="", help="comma list of case names (default: all)")
    a = ap.parse_args()
    if not a.ref_only:
        from kda_b200 import jit
        jit.install()
        for c in a.cache.split(","):
            if c:
                print(json.dumps(dict(kind="cache", r=str(jit.cache_install(c))[:160])), flush=True)
        jit.install_hook("run")
        import kda_b200
    from fla.ops.kda import chunk_kda
    T, H = a.T, a.H
    dev = "cuda"
    A0, dt0 = torch.zeros(H, device=dev), torch.zeros(H * 128, device=dev)
    st0 = torch.zeros(1, H, 128, 128, device=dev)
    D = 2.9e-6
    cases = [("dummy", D, D, 1.828125), ("v_x1e3", D, D * 1e3, 1.828125), ("qk_x1e3", D * 1e3, D, 1.828125),
             ("both_x1e3", D * 1e3, D * 1e3, 1.828125), ("dummy_mildgate", D, D, -2.0), ("dummy_randgate", D, D, None)]
    cases += [(f"v_sweep_{e}", 1.0, 10.0 ** e, 1.828125) for e in (-6, -5, -4, -3, -2, 0)]
    cases += [(f"qk_sweep_{e}", 10.0 ** e, 1.0, 1.828125) for e in (-6, -5, -4, -3, -2)]
    if a.cases:
        keep = set(a.cases.split(","))
        cases = [c for c in cases if c[0] in keep]
    arms = [x for x in a.arms.split(",") if x]
    for name, sqk, sv, z in cases:
        q, k, v, g, beta = inputs(T, H, sqk, sv, z)
        o0, f0 = chunk_kda(q, k, v, g, beta, A_log=A0, dt_bias=dt0, initial_state=st0.clone(), output_final_state=True,
                           use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, state_v_first=True,
                           safe_gate=True, lower_bound=LB)
        row = dict(kind="case", case=name, H=H, T=T, s_qk=sqk, s_v=sv, z=z, o_ref_norm=float(o0.float().norm()), res={})
        for arm in ([] if a.ref_only else arms):
            try:
                c = kda_b200.make_call(q, k, v, g, beta, A0, dt0, initial_state=st0.clone(), spec=arm, cu_seqlens=[T])
                c()
                torch.cuda.synchronize()
                o, f = c.out, (c.st if c.st is not None else c.fin_box[0])
                row["res"][arm] = dict(o=round(rel(o, o0), 5), st=round(rel(f, f0), 5), nr=round(float(o.float().norm() / o0.float().norm()), 4),
                                       nan=bool(torch.isnan(o).any()))
            except Exception as ex:  # noqa: BLE001
                row["res"][arm] = dict(error=f"{type(ex).__name__}: {str(ex)[:200]}")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
