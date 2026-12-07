"""G0-prec: FP64 accuracy of the G0 GDN points (GDN_PORT_PLAN.md section 2/3; ksc/plan/gdn/G1_MODEL.md section 5).

On gdn_point.py's inputs (same seed), every backend's output o and final state against a token-sequential FP64 GDN recurrence:
  S' = alpha_t S,  u = beta_t (v_t - S' k_t),  S = S' + u k_t^T,  o_t = scale * S q_t      (S: [V, K] per head, V-major)
  q / k l2-normalised (FP64, from the bf16 inputs), scale = 1/sqrt(128), alpha_t = exp(lb * sigmoid(z)) from fp32 z, beta = sigmoid(logits).
Errors are relative Frobenius norms; the ratio to FlashInfer native (backend 'flashinfer', use_cp off: what vLLM / TRT-LLM run below 8K)
is the gate: O <= 1.5x, S <= 4x (GDN_PORT_PLAN.md section 2).  ours = our KDA kernel with the gate broadcast (bf16 z and bf16 beta logits
are its inputs: that rounding is part of its error).  The state is compared as given and transposed ([V, K] vs [K, V]); st_layout
records which one matches.
'ours:sg' (G2a v0 / v1a) = the same arm fed the scalar gate z [1, T, H_v] (P44_ SG), 'ours:sgs' (G2a v1) = + P44_ SGS; with 'ours'
in the same run their records carry bitwise_vs_ours (torch.equal of o and of the final state; the gate is both True); so does 'ours:gdn'
(the scalar gate with make_call's per-arm P44_ default).  G2b: 'ours:gva' (q / k at H_qk, make_call's P44_ GVM) with 'ours:gdn' in the
same run carries bitwise_vs_gdn (torch.equal of o and of the final state, + sg / gvm flags).
'ours=<spec>' / 'ours:sg=<spec>' / 'ours:sgs=<spec>' force an arm.
  python e2e/gdn_prec.py --shapes 16/32:8192,... --backends ours,fi:flashinfer,fi:cudnn,fi:auto --out prec.jsonl [--cache a.tgz]
  python e2e/gdn_prec.py --ref-check            # 5090 / any GPU: the FP64 reference vs fla's chunk_gated_delta_rule (no B200 kernels)"""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "e2e"))
import torch  # noqa: E402

DK, LB = 128, -5.0


def reference(q, k, v, z, bl, hq, hv, lens):
    """token-sequential FP64 GDN; q / k [T, hq, DK] (GVA: k-head h // (hv // hq)), v [T, hv, DK], z / bl [T, hv]; equal-length sequences
    batched.  Returns o [T, hv, DK] fp64, final states [B, hv, V, K] fp64."""
    dev, rep = q.device, hv // hq
    B, L = len(lens), lens[0]
    assert all(x == L for x in lens), "equal-length sequences only"
    f64 = torch.float64
    qn = torch.nn.functional.normalize(q.to(f64), dim=-1).repeat_interleave(rep, 1) * DK ** -0.5
    kn = torch.nn.functional.normalize(k.to(f64), dim=-1).repeat_interleave(rep, 1)
    vv = v.to(f64)
    al = torch.exp(LB * torch.sigmoid(z.to(f64)))
    be = torch.sigmoid(bl.to(f64))
    rs = lambda x: x.reshape(B, L, *x.shape[1:])            # noqa: E731
    qn, kn, vv, al, be = rs(qn), rs(kn), rs(vv), rs(al), rs(be)
    S = torch.zeros(B, hv, DK, DK, dtype=f64, device=dev)  # [V, K]
    o = torch.empty(B, L, hv, DK, dtype=f64, device=dev)
    for t in range(L):
        kt, qt = kn[:, t], qn[:, t]                          # [B, hv, K]
        S = S * al[:, t, :, None, None]
        u = be[:, t, :, None] * (vv[:, t] - torch.einsum("bhvk,bhk->bhv", S, kt))
        S = S + u[..., :, None] * kt[..., None, :]
        o[:, t] = torch.einsum("bhvk,bhk->bhv", S, qt)
    return o.reshape(B * L, hv, DK), S


def rel(a, b):
    a, b = a.to(torch.float64), b.to(torch.float64)
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def st_err(st, ref):
    """(rel error, layout): the state as given ([V, K]) or transposed"""
    st = st.reshape(ref.shape)
    e0, e1 = rel(st, ref), rel(st.transpose(-1, -2), ref)
    return (e0, "VK") if e0 <= e1 else (e1, "KV")


def ref_check():
    """the FP64 reference vs fla's Triton GDN (fp32 state) on small shapes: they must agree to bf16-output noise (~1e-2)"""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    import gdn_point as GP
    dev = torch.device("cuda")
    for hq, hv, lens in ((2, 4, [2048]), (4, 8, [512, 512])):
        q, k, v, z, bl = GP.inputs(hq, hv, lens, dev)
        o_ref, s_ref = reference(q, k, v, z, bl, hq, hv, lens)
        rep = hv // hq
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), device=dev, dtype=torch.long)
        g = (LB * torch.sigmoid(z)).float()
        o, s = chunk_gated_delta_rule(q.repeat_interleave(rep, 1).unsqueeze(0), k.repeat_interleave(rep, 1).unsqueeze(0), v.unsqueeze(0),
                                      g=g.unsqueeze(0), beta=torch.sigmoid(bl).to(torch.bfloat16).unsqueeze(0), scale=DK ** -0.5,
                                      output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
        e, lay = st_err(s, s_ref)
        print(json.dumps(dict(check="ref_vs_fla", hq=hq, hv=hv, lens=lens, o_rel=round(rel(o[0], o_ref), 6), st_rel=round(e, 6),
                              st_layout=lay)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="16/32:8192")
    ap.add_argument("--backends", default="ours,fi:flashinfer,fi:cudnn,fi:auto")
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--ref-check", action="store_true")
    a = ap.parse_args()
    if a.ref_check:
        return ref_check()
    from kda_b200 import jit
    jit.install()
    for c in a.cache.split(","):
        if c:
            jit.cache_install(c)
    jit.install_hook("run")
    import flashinfer
    import gdn_point as GP
    import ops as OPS
    dev = torch.device("cuda")
    fo = open(a.out, "a") if a.out else None
    for sh in a.shapes.split(","):
        hq, hv, lens = GP.parse(sh)
        T, B = sum(lens), len(lens)
        q, k, v, z, bl = GP.inputs(hq, hv, lens, dev)
        t0 = time.time()
        o_ref, s_ref = reference(q, k, v, z, bl, hq, hv, lens)
        torch.cuda.synchronize()
        t_ref = time.time() - t0
        alpha = (LB * torch.sigmoid(z)).exp().float().contiguous()
        beta = torch.sigmoid(bl).float().contiguous()
        cu = OPS.offsets(lens, dev)
        res, keep = {}, {}
        for be in a.backends.split(","):
            st0 = torch.zeros(B, hv, DK, DK, device=dev, dtype=torch.float32)
            try:
                b0, _, force = be.partition("=")      # 'ours=<spec>' / 'ours:sg=<spec>': a forced arm (gdn_point.py)
                if b0 == "ours" or b0 in GP.SG_MODE:
                    op = GP.ours_call(b0, q, k, v, z, bl, hq, hv, lens, st0, force or None)
                    op()
                    torch.cuda.synchronize()
                    o, st = op.out[0], (op.c.st if op.c.st is not None else op.c.fin_box[0])
                    spec = op.spec if isinstance(op.spec, str) else op.spec.get("name")
                    keep[b0] = (o.clone(), st.clone(), bool(getattr(op.c, "sg", False)), bool(getattr(op.c, "gvm", False)))
                    del op
                else:
                    o = torch.empty(T, hv, DK, device=dev, dtype=torch.bfloat16)
                    st = torch.empty_like(st0)
                    flashinfer.chunk_gated_delta_rule(q, k, v, g=alpha, beta=beta, initial_state=st0, output_final_state=True,
                                                      output_state=st, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, output=o,
                                                      backend=be[3:])
                    torch.cuda.synchronize()
                    spec = None
                e_st, lay = st_err(st, s_ref)
                res[be] = dict(o_rel=round(rel(o, o_ref), 6), st_rel=round(e_st, 6), st_layout=lay, nan=bool(torch.isnan(o).any()), spec=spec)
            except Exception as ex:  # noqa: BLE001
                res[be] = dict(error=f"{type(ex).__name__}: {str(ex)[:240]}")
        for bs in GP.SG_MODE:
            if "ours" in keep and bs in keep and "o_rel" in res.get(bs, {}):
                # G2a gate: the scalar-gate kernels (P44_ SG v0 / v1a, SG | SGS v1) must be bitwise the broadcast form's (same arm, inputs)
                (o0, s0, _, _), (o1, s1, sg1, _) = keep["ours"], keep[bs]
                res[bs]["bitwise_vs_ours"] = dict(
                    sg=sg1, o=bool(torch.equal(o1, o0)), st=bool(torch.equal(s1, s0)),
                    o_maxabs=float((o1.float() - o0.float()).abs().max()), st_maxabs=float((s1 - s0).abs().max()),
                    o_ndiff=int((o1 != o0).sum()), st_ndiff=int((s1 != s0).sum()))
        for bs in GP.GVA:
            if "ours:gdn" in keep and bs in keep and "o_rel" in res.get(bs, {}):
                # G2b gate: the GVM kernel (q / k at H_qk, stride-0 head map in the TMA) must be bitwise ours:gdn's (host-repeated q / k,
                # same arm, same per-arm P44_ default) -- only the q / k addresses change
                (o0, s0, _, _), (o1, s1, sg1, gvm1) = keep["ours:gdn"], keep[bs]
                res[bs]["bitwise_vs_gdn"] = dict(
                    sg=sg1, gvm=gvm1, o=bool(torch.equal(o1, o0)), st=bool(torch.equal(s1, s0)),
                    o_maxabs=float((o1.float() - o0.float()).abs().max()), st_maxabs=float((s1 - s0).abs().max()),
                    o_ndiff=int((o1 != o0).sum()), st_ndiff=int((s1 != s0).sum()))
        keep.clear()
        den = res.get("fi:flashinfer", {})
        for be, r in res.items():
            if "o_rel" in r and "o_rel" in den:
                r["o_ratio_native"] = round(r["o_rel"] / max(den["o_rel"], 1e-30), 3)
                r["st_ratio_native"] = round(r["st_rel"] / max(den["st_rel"], 1e-30), 3)
        rec = dict(g0="gdn_prec", shape=sh, Hqk=hq, Hv=hv, T=T, B=B, ref_s=round(t_ref, 1), res=res)
        print(json.dumps(rec), flush=True)
        if fo:
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
        del o_ref, s_ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.no_grad():
        main()
