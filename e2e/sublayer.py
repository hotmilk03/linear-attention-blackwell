"""E2E-L: one KDA sublayer per GPU (projections, short convs, gate / beta, KDA, gated RMSNorm, o_proj) at a model's real
dimensions, real weights of one layer, heads split as tensor parallelism splits them; the KDA call through each backend.

  python e2e/sublayer.py --model kimi48 --weights DIR --tp 1,2,4,8 --calls chunk8k,mix8k,long32k \
      --backends ours,fla,fi:auto,fi:cudnn --out layer.jsonl [--layer 0] [--dry]

Per (model, TP, call, backend): layer_us (the whole sublayer as one CUDA graph, b2b median), op_us (the KDA call alone, same
buffers), copy_us (the four buffer copies the harness adds so every backend reads the same bound buffers; identical for all
backends), share = op_us / (layer_us - copy_us), and the output's relative difference vs the first backend of the same gate.
Gate: bounded backends (ours, fi with lower_bound) run the model's raw gate through the lb -5 form; a softplus model then runs a
different gate there (timing is gate-independent; the model-level effect of bounding is the separate E0 study), marked
gate_exact=False.  The TP all-reduce of o_proj is not included (it is the same for every backend).
Timing: ROUNDS rounds x REPS back-to-back replays, backend order rotated every round."""
import argparse
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "e2e"))
import torch  # noqa: E402
import ops as OPS  # noqa: E402
import sweep as SW  # noqa: E402
from models import MODELS, NAMES, CALLS  # noqa: E402

DK = 128


def load_layer(model, wdir, layer, Hs, dev, seed=0):
    """the KDA sublayer weights of `layer` (0-based checkpoint index) for the first Hs heads (TP rank 0)"""
    m = MODELS[model]
    nm = NAMES[m["names"]]
    D, H = m["hidden"], m["H"]
    W = {}
    if wdir:
        import glob
        from safetensors import safe_open
        pre = m["prefix"].format(i=layer)
        want = {pre + v: k for k, v in nm.items() if v}
        for f in sorted(glob.glob(str(pathlib.Path(wdir) / "*.safetensors"))):
            with safe_open(f, "pt") as s:
                for key in s.keys():
                    if key in want:
                        W[want[key]] = s.get_tensor(key)
        miss = [k for k, v in nm.items() if v and k not in W]
        assert not miss, f"{model} layer {layer}: missing {miss} in {wdir}"
    else:                                                   # random weights of the right shapes (dry runs, no checkpoint)
        gen = torch.Generator().manual_seed(seed)
        r = lambda *s, sc=0.02: (torch.randn(*s, generator=gen) * sc).bfloat16()  # noqa: E731
        W = dict(q=r(H * DK, D), k=r(H * DK, D), v=r(H * DK, D), qc=r(H * DK, 1, 4, sc=0.3), kc=r(H * DK, 1, 4, sc=0.3),
                 vc=r(H * DK, 1, 4, sc=0.3), fa=r(DK, D), fb=r(H * DK, DK), b=r(H, D),
                 ga=r(DK, D) if nm["ga"] else None, gb=r(H * DK, DK) if nm["ga"] else r(H * DK, D),
                 on=torch.ones(DK).bfloat16(), o=r(D, H * DK), A=torch.log(torch.empty(H).uniform_(1, 16, generator=gen)),
                 dt=torch.empty(H * DK).uniform_(-4, -1, generator=gen))
        if nm["gbb"]:
            W["gbb"] = r(H * DK)
    n = Hs * DK
    out = dict(q=W["q"][:n], k=W["k"][:n], v=W["v"][:n], qc=W["qc"][:n], kc=W["kc"][:n], vc=W["vc"][:n], fa=W["fa"], fb=W["fb"][:n],
               b=W["b"][:Hs], gb=W["gb"][:n], on=W["on"], o=W["o"][:, :n],
               A=W["A"].reshape(-1)[:Hs].float(), dt=W["dt"].reshape(-1)[:n].float())
    if nm["gbb"]:
        out["gbb"] = W["gbb"][:n]
    if nm["ga"]:
        out["ga"] = W["ga"]
    return {k: v.to(dev).contiguous() if k in ("A", "dt") else v.to(dev, torch.bfloat16).contiguous() for k, v in out.items()}


class Sublayer:
    """the KDA sublayer of one GPU; forward(x) writes q/k/v/g/beta into the bound buffers, runs the bound op, returns y"""

    def __init__(self, W, Hs, T, lens, conv_silu, dev):
        from fla.modules import ShortConvolution, FusedRMSNormGated
        self.W, self.Hs, self.T, self.lens = W, Hs, T, lens
        n = Hs * DK
        act = "silu" if conv_silu else None
        self.convs = []
        for key in ("qc", "kc", "vc"):
            c = ShortConvolution(hidden_size=n, kernel_size=4, activation=act).to(dev, torch.bfloat16)
            c.weight.data.copy_(W[key])
            self.convs.append(c)
        self.norm = FusedRMSNormGated(DK, activation="sigmoid").to(dev, torch.bfloat16)
        self.norm.weight.data.copy_(W["on"])
        self.cu = OPS.offsets(lens, dev, torch.long) if len(lens) > 1 else None
        z = lambda *s: torch.empty(*s, device=dev, dtype=torch.bfloat16)  # noqa: E731
        self.q, self.k, self.v, self.g = z(1, T, Hs, DK), z(1, T, Hs, DK), z(1, T, Hs, DK), z(1, T, Hs, DK)
        self.beta = z(1, T, Hs)
        self.op = None

    def pre(self, x):
        W = self.W
        x2 = x.view(-1, x.shape[-1])
        outs = []
        for key, conv in zip(("q", "k", "v"), self.convs):
            y = (x2 @ W[key].t()).view(1, self.T, -1)
            y = conv(y, cu_seqlens=self.cu)
            outs.append(y[0] if isinstance(y, tuple) else y)
        g = (x2 @ W["fa"].t()) @ W["fb"].t()
        beta = x2 @ W["b"].t()
        return outs, g, beta

    def bind(self, x):
        (q, k, v), g, beta = self.pre(x)
        self.q.copy_(q.view_as(self.q))
        self.k.copy_(k.view_as(self.k))
        self.v.copy_(v.view_as(self.v))
        self.g.copy_(g.view_as(self.g))
        self.beta.copy_(beta.view_as(self.beta))

    def post(self, x, o):
        W = self.W
        x2 = x.view(-1, x.shape[-1])
        go = ((x2 @ W["ga"].t()) if "ga" in W else x2) @ W["gb"].t()     # low-rank or full-rank output gate
        if "gbb" in W:
            go = go + W["gbb"]
        o = self.norm(o, go.view(1, self.T, self.Hs, DK))
        return o.reshape(-1, self.Hs * DK) @ W["o"].t()

    def forward(self, x):
        self.bind(x)
        self.op()
        return self.post(x, self.op.out)

    def copies(self, x):
        """the harness's own buffer copies alone (what forward adds over a model that feeds the op directly)"""
        self.q.copy_(self.k)
        self.k.copy_(self.v)
        self.v.copy_(self.g)
        self.g.copy_(self.q)
        self.beta.copy_(self.beta)


class _Eager:
    def __init__(self, fn):
        self.replay = fn


def graph(fn, stream, warm=3):
    """fn captured as a CUDA graph (.replay); a call that cannot be captured (a host sync inside) is timed eagerly (.eager)"""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g, stream=stream):
            fn()
        g.replay()
        torch.cuda.synchronize()
        g.eager = False
        return g
    except Exception as ex:                                 # noqa: BLE001
        torch.cuda.synchronize()
        print(f"[sublayer] graph capture failed ({type(ex).__name__}: {str(ex)[:160]}); eager timing", flush=True)
        e = _Eager(fn)
        e.eager = True
        return e


def time_b2b(fn, stream, reps):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(stream)
    for _ in range(reps):
        fn()
    b.record(stream)
    b.synchronize()
    return a.elapsed_time(b) * 1000 / reps


def dry_spoof(jit):
    """dry mode: the CuTe kernels compile for a spoofed B200 (no-ops on this GPU); Triton (fla, the remap) keeps the real arch"""
    real = torch.cuda.get_device_capability()
    jit.spoof_b200()
    import triton
    triton.runtime.driver.active.get_device_capability = lambda d=None: real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kimi48")
    ap.add_argument("--weights", default="", help="checkpoint dir (*.safetensors); empty: random weights of the right shapes")
    ap.add_argument("--layer", type=int, default=None, help="0-based checkpoint layer (default: the model's first KDA layer)")
    ap.add_argument("--tp", default="1")
    ap.add_argument("--calls", default="chunk8k")
    ap.add_argument("--backends", default="ours,fla")
    ap.add_argument("--gate", default="model", help="model: the model's gate where the backend has it, else softplus>lb (bounded-only "
                    "backends on a softplus model) | lb | softplus | softplus>lb | both (lb and softplus)")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--cache", default=None, help="kda_b200 kernel cache tarball(s), comma separated")
    ap.add_argument("--dry", action="store_true", help="non-B200 GPU: spoofed B200, CuTe kernels no-ops (numbers meaningless)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from kda_b200 import jit
    jit.install()
    for c in (a.cache or "").split(","):
        if c:
            print(json.dumps(jit.cache_install(c))[:300], flush=True)
    if a.dry:
        dry_spoof(jit)
    jit.install_hook("check" if a.dry else "run")
    if "k32" in a.backends:                 # FROST piece cap / Cake CP parts -> 32, process-wide (run_sweep gives k32 arms their own process)
        import sota
        sota.install_k32()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    m = MODELS[a.model]
    layer = a.layer if a.layer is not None else (m["kda_layers"][0] - 1 if m.get("kda_layers") else 0)
    gates = {"model": ["serve"], "both": ["lb", "softplus"]}.get(a.gate, [a.gate])
    fo = open(a.out, "a") if a.out else None
    for tp in map(int, a.tp.split(",")):
        Hs = m["H"] // tp
        W = load_layer(a.model, a.weights, layer, Hs, dev)
        for call in a.calls.split(","):
            lens = CALLS[call]
            T = sum(lens)
            torch.manual_seed(1)
            x = torch.randn(1, T, m["hidden"], device=dev, dtype=torch.bfloat16)
            for gate in gates:
                L = Sublayer(W, Hs, T, lens, m["conv_silu"], dev)
                L.bind(x)
                st0 = torch.zeros(len(lens), Hs, DK, DK, device=dev, dtype=torch.float32)
                # every round: each backend in rotated order is built, captured, timed and discarded (capturing every backend first
                # and alternating replays hit illegal accesses in October (FlashInfer module-level state); build -> time -> discard did not)
                recs, acc, ref = {}, {}, None
                live = SW.expand(a.backends.split(","), lens, Hs)

                def emit(rec):
                    print(json.dumps(rec), flush=True)
                    if fo:
                        fo.write(json.dumps(rec) + "\n")
                        fo.flush()
                for r in range(a.rounds):
                    for be in (live[r % len(live):] + live[:r % len(live)]) if live else []:
                        gk, name = gate, be.removesuffix("@lb")
                        if gate == "serve":         # 'ours' and any backend named '<b>@lb' run a softplus model through the remap
                            bounded_only = be == "ours" or be.startswith("ours:") or be.endswith("@lb")
                            gk = "softplus>lb" if (m["gate"] == "softplus" and bounded_only) else m["gate"]
                        rec = recs.setdefault(be, dict(e2e="sublayer", model=a.model, layer=layer, tp=tp, H=Hs, call=call,
                                                       lens=lens if len(lens) <= 16 else None, T=T, B=len(lens), gate=gk, backend=be,
                                                       gate_exact=(gk == m["gate"]), dry=a.dry))
                        t0 = time.time()
                        n0 = len(jit.CACHE_EV)
                        hold = []
                        try:
                            op = OPS.make(name, L.q, L.k, L.v, L.g, L.beta, W["A"], W["dt"], st0, lens, gk)
                            L.op = op
                            gl = graph(lambda: L.forward(x), S)
                            op2 = OPS.make(name, L.q, L.k, L.v, L.g, L.beta, W["A"], W["dt"], st0, lens, gk)   # own workspace
                            go = graph(op2, S)
                            gc = graph(lambda: L.copies(x), S)
                            hold = [op, op2, gl, go, gc]
                            if "build_s" not in rec:
                                o = op.out.float().clone()
                                if ref is None:
                                    ref = o
                                rec.update(padded=getattr(op, "padded", False), spec=getattr(op, "spec", None), layer_eager=gl.eager,
                                           op_eager=go.eager, out_rel_vs_first=float((o - ref).norm() / ref.norm().clamp_min(1e-30)),
                                           build_s=round(time.time() - t0, 1),
                                           cute_kernels=len(jit.CACHE_EV) - n0, cute_misses=sum(not e["hit"] for e in jit.CACHE_EV[n0:]))
                            A = acc.setdefault(be, dict(layer=[], op=[], copy=[]))
                            A["layer"].append(time_b2b(gl.replay, S, a.reps))
                            A["op"].append(time_b2b(go.replay, S, a.reps))
                            A["copy"].append(time_b2b(gc.replay, S, a.reps))
                        except OPS.Unsupported as ex:
                            rec.update(unsupported=str(ex)[:300])
                            live.remove(be)
                            emit(rec)
                        except Exception as ex:             # noqa: BLE001
                            rec.update(error=f"{type(ex).__name__}: {str(ex)[:300]}", round=r)
                            live.remove(be)
                            emit(rec)
                        finally:
                            L.op = None
                            del hold
                            op = op2 = gl = go = gc = None
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                for be in live:
                    rec, A = recs[be], acc[be]
                    lm, om, cm = (statistics.median(A[k]) for k in ("layer", "op", "copy"))
                    rec.update(layer_us=round(lm, 2), op_us=round(om, 2), copy_us=round(cm, 2), layer_net_us=round(lm - cm, 2),
                               share=round(om / max(lm - cm, 1e-9), 4), layer_rounds=[round(z, 2) for z in A["layer"]], rounds=len(A["op"]))
                    emit(rec)
                del L
                torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.no_grad():
        main()
