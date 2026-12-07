"""Diagnose ours vs vLLM's Triton KDA on tensors dumped from a vLLM run (e2e/vllm_kda.py KDA_DUMP), outside vLLM.

  python e2e/vllm_diag.py <dump_B1.pt> [<dump_B8.pt> ...] --cache a.tgz,b.tgz

Per dump: input magnitudes; then o / final-state relative error vs vLLM's Triton (clamped gate: z, A 0, dt 0, lower_bound -5) of
  ours (routed arm), ours forced to route:k8dhs, fla chunk_kda -- on (a) the dumped tensors, (b) the same with q, k x 1000 (l2norm-invariant
  unless eps matters) and v x 1000 (output x 1000), (c) randn q / k / v / beta of the same shape with the dumped gate;
per-head and per-d_v-half errors of the worst arm."""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
LB = -5.0


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--cache", default="")
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    for c in a.cache.split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:200], flush=True)
    jit.install_hook("run")
    import kda_b200
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda import chunk_kda_with_fused_gate as vtri
    from fla.ops.kda import chunk_kda
    dev = "cuda"
    for path in a.dumps:
        d = torch.load(path)
        lens, H = d["lens"], d["H"]
        T = sum(lens)
        cu32 = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=dev)
        base = {k_: d[k_].to(dev) for k_ in ("q", "k", "v", "g", "beta", "A", "dt", "st")}
        braw = d["beta_raw"].to(dev)
        stats = {k_: dict(absmean=float(base[k_].float().abs().mean()), absmax=float(base[k_].float().abs().max()))
                 for k_ in ("q", "k", "v", "g", "beta", "st")}
        stats["q_rownorm_mean"] = float(base["q"].float().norm(dim=-1).mean())
        stats["k_rownorm_mean"] = float(base["k"].float().norm(dim=-1).mean())
        print(json.dumps(dict(dump=path, lens=lens[:16], H=H, T=T, stats=stats)), flush=True)

        def variants():
            yield "dumped", dict(base), braw
            x = dict(base)
            x["q"], x["k"], x["v"] = base["q"] * 1000, base["k"] * 1000, base["v"] * 1000
            yield "qkv_x1000", x, braw
            g_ = torch.Generator(device=dev).manual_seed(0)
            y = dict(base)
            for k_ in ("q", "k", "v"):
                y[k_] = torch.randn(base[k_].shape, device=dev, generator=g_).to(torch.bfloat16)
            y["beta"] = torch.randn(base["beta"].shape, device=dev, generator=g_).to(torch.bfloat16)
            yield "randn_qkvb", y, y["beta"].reshape(braw.shape).to(braw.dtype)

        for name, x, br in variants():
            for _ in range(2):          # the first call autotunes (repeated launches on in-place buffers): use the second, on fresh copies
                o0, f0 = vtri(x["q"].clone(), x["k"].clone(), x["v"].clone(), x["g"].clone(), br.clone(), x["A"], x["dt"], lower_bound=LB,
                              initial_state=x["st"].clone(), output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens=cu32)
            res = {}
            for arm in ("routed", "route:k8dhs", "fla"):
                try:
                    if arm == "fla":
                        cu = cu32.long() if len(lens) > 1 else None
                        for _ in range(2):
                            o, f = chunk_kda(x["q"].clone(), x["k"].clone(), x["v"].clone(), x["g"].clone(), x["beta"].clone(), A_log=x["A"],
                                             dt_bias=x["dt"], initial_state=x["st"].clone(), output_final_state=True,
                                             use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                                             state_v_first=True, safe_gate=True, lower_bound=LB, cu_seqlens=cu)
                        sp = "fla"
                    else:
                        c = kda_b200.make_call(x["q"], x["k"], x["v"], x["g"], x["beta"], x["A"], x["dt"], initial_state=x["st"].clone(),
                                               spec=None if arm == "routed" else arm, cu_seqlens=list(lens))
                        c()
                        torch.cuda.synchronize()
                        o, f, sp = c.out, (c.st if c.st is not None else c.fin_box[0]), c.spec
                    r = dict(spec=sp, o=rel(o, o0), st=rel(f, f0))
                    eh = ((o.float() - o0.float()).pow(2).sum(dim=(0, 1, 3)) / o0.float().pow(2).sum(dim=(0, 1, 3)).clamp_min(1e-30)).sqrt()
                    r["o_head_rel"] = [round(float(e), 3) for e in eh]
                    ev = [rel(o[..., :64], o0[..., :64]), rel(o[..., 64:], o0[..., 64:])]
                    r["o_dv_halves"] = [round(e, 4) for e in ev]
                    r["o_norm_ratio"] = float(o.float().norm() / o0.float().norm().clamp_min(1e-30))
                    nz = (o.float().abs().amax(dim=(0, 1, 3)) == 0)
                    r["zero_heads"] = int(nz.sum())
                except Exception as ex:  # noqa: BLE001
                    r = dict(error=f"{type(ex).__name__}: {str(ex)[:300]}")
                res[arm] = r
            print(json.dumps(dict(dump=os.path.basename(path), variant=name, res=res)), flush=True)


if __name__ == "__main__":
    main()
