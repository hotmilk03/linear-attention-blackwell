"""G0: one timing point for the GDN port before any GDN code exists.  At Qwen GDN per-GPU shapes, time
  ours          our KDA kernel (routed arm) on the same q / k / v / beta, gate broadcast over the 128 channels: it computes a GDN
                recurrence (a scalar decay per token and head is a per-channel decay with equal channels) and does strictly more work
                than a GDN-specialised kernel (per-channel decorations).  GVA (more V heads than QK heads): q / k are repeated to the V
                heads (the copy is outside the timed call; L2 serves the repeated reads).
  ours=<spec>, ours:ko=<spec>, ours:koL=<spec>
                the same with a forced arm (e.g. e2e20: 2/8 8K on sf:4:on:p3x, the frame-on sibling of the routed sf:4:onF:p3x, whose
                knock-outs assert)
  ours:ko, ours:koL
                G1b (12-05): the same routed arm with the server-prep knock-outs a scalar gate would remove (P42_ SVS gate scan | SVD
                decoration | SVR lz post pass + K^r restore; koL also SVL raw loads).  Timing only (outputs are garbage): the knock-out
                pair ratio bounds the GDN prep diet at the KDA router's (f, lambda, N) point (ksc/plan/gdn/G1_MODEL.md).  The bits exist
                on the persistent module only (route / CP / SF / PH arms); persistent_cph arms (k8dhs, x4m, x5rnq1) record an error.
  ours:sg, ours:sg=<spec>
                G2a v0 / v1a (12-05): the same arm fed the scalar gate z [1, T, H_v] with P44_ SG only (explicit P44_ = 1 in the arm, so
                make_call's per-arm SGS default stays off: the kernel loads z with beta's TMA box; v1a's scan reads it there, v0 broadcast
                it in smem first); bitwise == ours (e2e/gdn_prec.py checks).  Arms without an SG path record Unsupported (persistent_cph,
                B > 1, ...)
  ours:sgs, ours:sgs=<spec>
                G2a v1 (12-05): ours:sg + P44_ SGS (the gate scan once per row, the decoration's exp2 / rcp and rf / gt's gcs as row
                scalars); bitwise == ours too
  ours:gdn, ours:gdn=<spec>
                the scalar gate z [1, T, H_v] on the arm as given: make_call's per-arm default (api._sg_arm: SG | SGS, SG only on the
                lz-frame CP arms cp2SJ / sf:*:on) -- what a GDN caller of kda_b200 gets
  ours:gva, ours:gva=<spec>
                G2b (12-06, ksc/plan/gdn/G2B_DESIGN.md option (a)): ours:gdn with q / k passed at H_qk, unrepeated -- make_call adds P44_
                GVM + GVR = H_v / H_qk on the SG arm and the kernel's TMA reads k-head h // rep for v-head h (bitwise == ours:gdn;
                e2e/gdn_prec.py checks); Unsupported where make_call falls back to the host repeat
  ours:gva:qkf  G2b, timing only (outputs garbage): ours:gva + P44_ bit 9 QKF -- follower v-heads (h % rep != 0) skip their raw q / k
                TMA: the load-sharing option (b)'s ideal bound
  ours:sgkoQ    G2b, timing only: ours:gdn (make_call's per-arm SG / SGS) + the G1c q / k knock-out (P42_ bit 79): the shipped state's
                q / k load cost Q_now (lz-frame RAH arms only)
  fi:auto, fi:flashinfer, fi:cudnn, fi:cake_gdn
                flashinfer.chunk_gated_delta_rule (q / k at their own head count; GVA in kernel)
Inputs: log-decay g_t = lb * sigmoid(z) with z ~ N(-3, 1) (a mild decay; ours reads z, FlashInfer reads alpha = exp(g_t)), beta =
sigmoid(N(0, 1)), q / k l2-normalised in kernel by both, fp32 state h0 = 0 (read).  Timing: CUDA graph, rounds x reps b2b, rotated.
  python e2e/gdn_point.py --shapes 16/32:16384,8/16:8192,4/16:1024x16 --backends ours,fi:auto,fi:flashinfer,fi:cudnn --out g0.jsonl
A shape is Hqk/Hv:T or Hqk/Hv:LENxB (B sequences of LEN)."""
import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "e2e"))
import torch  # noqa: E402
from sublayer import graph, time_b2b, dry_spoof  # noqa: E402
import ops as OPS  # noqa: E402

DK, LB = 128, -5.0


KO = {"ours:ko": (1 << 47) | (1 << 48) | (1 << 51), "ours:koL": (1 << 47) | (1 << 48) | (1 << 51) | (1 << 54),
      # G1c (12-05): one raw load each (persistent/kernel.py P42_ 78-81; gdn-port only): g, q + k, V (server RAH), beta
      "ours:koG": 1 << 78, "ours:koQ": 1 << 79, "ours:koV": 1 << 80, "ours:koB": 1 << 81,
      # G1c combinations: koDG = the G2a scalar-gate diet's bound (ko + the g tile); koDGQ = + every q / k load (the GVA bound is
      # (1 - H_qk / H_v) of the q / k part)
      "ours:koDG": (1 << 47) | (1 << 48) | (1 << 51) | (1 << 78), "ours:koDGQ": (1 << 47) | (1 << 48) | (1 << 51) | (1 << 78) | (1 << 79)}


def ko_arm(spec, be):
    """the routed arm `spec` with G1b's knock-out bits (its own hybrid workspace key); persistent module only"""
    import copy
    from kda_b200 import arms as AR
    a = copy.deepcopy(AR.arm(spec))
    if AR.module_of(a) != "persistent":
        raise OPS.Unsupported(f"{be}: the knock-out bits exist on the persistent module only ({spec} is {AR.module_of(a)})")
    if a.get("sg") is False:           # U3: an arm moved from persistent_cph keeps its GDN paths as on persistent_cph (arms.json sg false)
        raise OPS.Unsupported(f"{be}: the knock-out bits exist on the persistent module only ({spec} moved from persistent_cph: sg false)")
    p40, p42 = int(a["knobs"].get("p40") or 0), int(a["knobs"].get("p42") or 0)
    if not ((p40 >> 31) & 1 and (p42 >> 28) & 1):        # kernel.py srv assert: the knock-outs need RAH40 + LZS (the lz window frame)
        raise OPS.Unsupported(f"{be}: the srv knock-outs need RAH + the lz frame (LZS); {spec} has none (frame-off arm: use ours:ko=<spec>)")
    a["knobs"]["p42"] = p42 | KO[be]
    tag = be.split(":")[1]
    if a.get("hy", {}).get("key"):
        a["hy"]["key"] = a["hy"]["key"] + "_" + tag
    a["name"] = a.get("name", str(spec)) + "_" + tag
    return a


SG_MODE = {"ours:sg": 1, "ours:sgs": 2, "ours:gdn": 0,     # explicit P44_ bits (make_call ORs in bit 0 SG); 0: make_call's per-arm default
           "ours:gva": 0, "ours:gva:qkf": 512, "ours:sgkoQ": 0}     # G2b: GVM / GVR come from make_call (q / k at H_qk); 512 = QKF
GVA = ("ours:gva", "ours:gva:qkf")                          # G2b: q / k passed unrepeated, at H_qk
TAG = {"ours:sgs": "_sgs", "ours:gva:qkf": "_qkf"}         # own hybrid workspace keys / names


def sg_mode_arm(spec, lens, be):
    """G2a (12-05): the arm `spec` with ours:sg's / ours:sgs's explicit P44_ bits (1: SG only, so make_call's per-arm SGS default stays
    off; 2: SGS, make_call ORs in SG; hybrid workspace keys '_sg' / '_sgs_sg' as before), or as given for ours:gdn (make_call's default);
    Unsupported where make_call has no SG path for it.  G2b: ours:gva / ours:gva:qkf as ours:gdn (+ QKF, key '_qkf'); ours:sgkoQ = the
    G1c koQ arm (key '_koQ') with make_call's default"""
    import copy
    from kda_b200 import arms as AR, api
    a = copy.deepcopy(ko_arm(spec, "ours:koQ") if be == "ours:sgkoQ" else AR.arm(spec))
    a["knobs"]["p44"] = int(a["knobs"].get("p44") or 0) | SG_MODE[be]
    if api._sg_arm(a, len(lens)) is None:
        raise OPS.Unsupported(f"{be}: arm {spec} has no P44_ SG path")
    if be in TAG:
        if a.get("hy", {}).get("key"):
            a["hy"]["key"] = a["hy"]["key"] + TAG[be]
        a["name"] = a.get("name", str(spec)) + TAG[be]
    return a


class _OursGVA:
    """G2b ours:gva: kda_b200.make_call on q / k at H_qk (no host repeat; e2e/ops.py's _Ours takes H from q and would pad H_qk)"""
    padded = False

    def __init__(self, spec, q, k, v, g, beta, A_log, dt, state, lens, gate):
        import kda_b200
        assert gate == "lb"
        if int(v.shape[2]) % 8:
            raise OPS.Unsupported(f"ours:gva: H_v {int(v.shape[2])} % 8 != 0 (the pad world repeats q / k on the host)")
        self.spec = spec
        self.c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, initial_state=state, spec=spec, cu_seqlens=list(lens))

    @property
    def out(self):
        return self.c.out

    def __call__(self):
        self.c()


def ours_call(be, q, k, v, z, bl, hq, hv, lens, st0, spec=None):
    """'ours' (routed arm) or 'ours:ko' / 'ours:koL' (G1b) on GDN inputs: q / k repeated to the V heads, gate z broadcast over channels
    (kernel gate lb * sigmoid(z), A_log = dt = 0), beta as logits.  'ours:sg' (G2a v0 / v1a): the same arm fed the scalar gate z
    [1, T, H_v] bf16 (P44_ SG only; an arm without an SG path raises Unsupported instead of timing the v-1 host expansion);
    'ours:sgs' (G2a v1): the same with P44_ SGS too; 'ours:gdn': the scalar gate with make_call's per-arm P44_ default.  G2b: 'ours:gva'
    (+ ':qkf') = ours:gdn with q / k at H_qk (make_call's P44_ GVM; Unsupported if it fell back to the host repeat); 'ours:sgkoQ'"""
    T, dev = sum(lens), q.device
    rep = hv // hq
    if be in GVA:
        q4, k4 = q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous()      # G2b: [1, T, H_qk, 128], read in place by the kernel
    else:
        q4 = q.repeat_interleave(rep, 1).unsqueeze(0).contiguous()
        k4 = k.repeat_interleave(rep, 1).unsqueeze(0).contiguous()
    if be in SG_MODE:
        g4 = z.to(torch.bfloat16).unsqueeze(0).contiguous()           # [1, T, H_v]: the same bf16 z the broadcast form repeats
    else:
        g4 = z.to(torch.bfloat16).unsqueeze(-1).expand(T, hv, DK).unsqueeze(0).contiguous()
    args = (q4, k4, v.unsqueeze(0).contiguous(), g4, bl.to(torch.bfloat16).unsqueeze(0).contiguous(),
            torch.zeros(hv, device=dev), torch.zeros(hv * DK, device=dev), st0, lens, "lb")
    if be == "ours":
        return OPS._Ours(spec, *args) if spec else OPS.make("ours", *args)
    if be in SG_MODE:
        spec = sg_mode_arm(spec or OPS.resolve_spec(list(lens), hv), lens, be)
        op = (_OursGVA if be in GVA else OPS._Ours)(spec, *args)
        if not op.c.sg:
            raise OPS.Unsupported(f"{be}: arm {op.spec} has no P44_ SG path (make_call fell back to the v-1 host expansion)")
        if be in GVA and not op.c.gvm:
            raise OPS.Unsupported(f"{be}: make_call fell back to the host repeat of q / k on arm {op.spec} (no P44_ GVM)")
        return op
    return OPS._Ours(ko_arm(spec or OPS.resolve_spec(list(lens), hv), be), *args)


def inputs(hq, hv, lens, dev, seed=0):
    """G0's inputs (one seed): q / k / v randn bf16, z ~ N(-3, 1) -> log decay lb * sigmoid(z), beta logits ~ N(0, 1)"""
    T = sum(lens)
    torch.manual_seed(seed)
    q = torch.randn(T, hq, DK, device=dev, dtype=torch.bfloat16)
    k = torch.randn(T, hq, DK, device=dev, dtype=torch.bfloat16)
    v = torch.randn(T, hv, DK, device=dev, dtype=torch.bfloat16)
    z = torch.randn(T, hv, device=dev) - 3.0
    bl = torch.randn(T, hv, device=dev)
    return q, k, v, z, bl


def parse(s):
    h, t = s.split(":")
    hq, hv = map(int, h.split("/"))
    if "x" in t:
        L, B = map(int, t.split("x"))
        lens = [L] * B
    else:
        lens = [int(t)]
    return hq, hv, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="16/32:16384")
    ap.add_argument("--backends", default="ours,fi:auto")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    for c in (a.cache or "").split(","):
        if c:
            jit.cache_install(c)
    if a.dry:
        dry_spoof(jit)
    jit.install_hook("check" if a.dry else "run")
    import flashinfer
    dev = torch.device("cuda")
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    fo = open(a.out, "a") if a.out else None
    for sh in a.shapes.split(","):
        hq, hv, lens = parse(sh)
        T, B = sum(lens), len(lens)
        q, k, v, z, bl = inputs(hq, hv, lens, dev)
        glog = LB * torch.sigmoid(z)                          # per (token, v head) log decay
        alpha = glog.exp().float().contiguous()
        beta = torch.sigmoid(bl).float().contiguous()
        cu = OPS.offsets(lens, dev)
        st0 = torch.zeros(B, hv, DK, DK, device=dev, dtype=torch.float32)
        def build(be):
            b0, _, force = be.partition("=")       # 'ours=<spec>' / 'ours:ko=<spec>': a forced arm instead of the routed one
            if b0 == "ours" or b0 in SG_MODE or b0 in KO:
                op = ours_call(b0, q, k, v, z, bl, hq, hv, lens, st0, force or None)
                return op, dict(spec=op.spec if isinstance(op.spec, str) else op.spec.get("name"), padded=op.padded,
                                sg=bool(getattr(op.c, "sg", False)), gvm=bool(getattr(op.c, "gvm", False)))
            out = torch.empty(T, hv, DK, device=dev, dtype=torch.bfloat16)
            ost = torch.empty_like(st0)

            def fn():
                flashinfer.chunk_gated_delta_rule(q, k, v, g=alpha, beta=beta, initial_state=st0, output_final_state=True,
                                                  output_state=ost, cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
                                                  output=out, backend=be[3:])
            fn()
            return fn, {}

        def emit(rec):
            print(json.dumps(rec), flush=True)
            if fo:
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
        # build -> capture -> time -> discard, every round, rotated (see sublayer.py)
        live = a.backends.split(",")
        recs, acc = {}, {}
        for r in range(a.rounds):
            for be in (live[r % len(live):] + live[:r % len(live)]) if live else []:
                rec = recs.setdefault(be, dict(g0="gdn_point", shape=sh, Hqk=hq, Hv=hv, T=T, B=B, backend=be, dry=a.dry))
                hold = []
                n0 = len(jit.CACHE_EV)
                try:
                    fn, info = build(be)
                    if r == 0 or "cute_misses" not in rec:
                        rec.update(cute_kernels=len(jit.CACHE_EV) - n0, cute_misses=sum(not e["hit"] for e in jit.CACHE_EV[n0:]))
                    gr = graph(fn, S)
                    hold = [fn, gr]
                    rec.update(info, eager=gr.eager)
                    acc.setdefault(be, []).append(time_b2b(gr.replay, S, a.reps))
                except Exception as ex:                     # noqa: BLE001
                    rec.update(error=f"{type(ex).__name__}: {str(ex)[:300]}", round=r)
                    live.remove(be)
                    emit(rec)
                finally:
                    del hold
                    fn = gr = None
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        for be in live:
            recs[be].update(us=round(statistics.median(acc[be]), 2), rounds=[round(x, 2) for x in acc[be]])
            emit(recs[be])
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.no_grad():
        main()
