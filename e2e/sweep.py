"""The first B200 sweep of the end-to-end study (E2E-L sublayers + G0 GDN points): one list, read by e2e/precompile.py (to build
every kernel 'ours' will need before the rental) and by e2e/remote_sweep.sh (to run it).

SUBLAYER rows: (model, TP list, calls).  Weights are random with the real dimensions (timing does not depend on the values; the
real-weight check is a separate small run).  Backends: ours + the model's SOTA set:
  bounded models (Kimi-K3, GLM-5.3-Flash, KDA-sigmoid): fi:auto, fi:cudnn, fla
  softplus models (Kimi-Linear-48B, AFM): fla, fi:auto (unbounded paths); ours runs softplus>lb (e2e/gate_remap.py)
G0 rows: Qwen GDN per-GPU (H_qk / H_v) and call shapes."""

SUBLAYER = [
    ("kimi48", (1, 2, 4, 8), ("chunk16k", "chunk8k", "chunk2k", "pack16x1k", "mix8k", "long32k")),
    ("kimi_k3", (4, 8, 16), ("chunk16k", "chunk8k", "chunk2k", "pack16x1k", "mix8k")),
    ("glm53_flash", (2, 4, 8), ("chunk16k", "chunk8k", "chunk2k", "pack16x1k", "mix8k")),
    ("afm_kda", (1, 2), ("chunk16k", "chunk8k", "chunk2k", "mix8k")),
    ("kdasig13", (1,), ("chunk16k", "chunk8k", "chunk2k", "mix8k")),
]
BACKENDS = {"lb": "ours,fi:auto,fi:cudnn,fla", "softplus": "ours,fla,fi:auto"}

G0 = ["16/32:16384", "16/32:8192", "16/32:2048", "16/32:1024x16",
      "8/16:16384", "8/16:8192", "8/16:2048",
      "4/16:16384", "4/16:8192", "2/8:16384", "2/8:8192",
      "16/64:8192", "16/48:8192"]
G0_BACKENDS = "ours,fi:auto,fi:flashinfer,fi:cudnn"

# sweep "b" (e2e6): the FlashInfer rows sweep "a" (e2e5) could not time fairly, same cells, ours again as the same-box anchor.
#   softplus models: FlashInfer's unbounded prefill (Cake, state as an indexed pool), auto with the pool, and cuDNN on the clamped
#                    gate (fi:cudnn@lb = the same softplus>lb remap ours runs)
#   bounded models:  auto again with int64 cu_seqlens (sweep a: int32 made the packed cute-dsl prefill refuse graph capture -> eager),
#                    auto with the pool, cuDNN again
BACKENDS_B = {"lb": "ours,fi:auto,fi:auto/pool,fi:cudnn", "softplus": "ours,fi:cake/pool,fi:auto/pool,fi:cudnn@lb"}
# sweep "c" (e2e7): the softplus models only, FlashInfer's unbounded Cake prefill with a bf16 state pool (sweep b: an fp32 pool is
# refused on the unbounded route of 0.7.2.post1). Cake keeps a bf16 state (less state traffic than ours, fp32): conservative for ours.
SUBLAYER_C = [r for r in SUBLAYER if r[0] in ("kimi48", "afm_kda")]
BACKENDS_C = {"lb": "", "softplus": "ours,fi:cake/pool16,fi:auto/pool16"}
# sweep "d" (e2e8): the single-sequence softplus cells where Cake's unbounded affine CP applies (fixed layout, H <= 16, T >= 8K);
# sweep c passed cu_seqlens, which keeps Cake on its sequential direct path.
SUBLAYER_D = [("kimi48", (2, 4, 8), ("chunk16k", "chunk8k", "long32k")), ("afm_kda", (2,), ("chunk16k", "chunk8k"))]
BACKENDS_D = {"lb": "", "softplus": "ours,fi:cake/pool16fx,fi:auto/pool16fx"}


K = 1024


def sota_set(lens, H, k32=False):
    """the scoreboard arms worth running on a cell. B = 1: the 12-02 candidates (sota.candidates) widened to the e2e heads (TIRx at
    H >= 16, not only 32; inst wherever H % 8 == 0) plus auto; the k32 arms at H <= 16, T >= 8K. B > 1: every arm with a varlen path."""
    T, B = sum(lens), len(lens)
    if k32:
        return ["frost_k32", "cake_cp_k32"] if (B == 1 and H <= 16 and T >= 8 * K) else []
    if B > 1:
        return ["frost", "smallbh_fp32", "auto"] + (["inst"] if H % 8 == 0 else [])   # TIRx: one sequence per call (state (1, H, ...))
    s = ["frost", "auto"]
    s += ["cake_cp"] if (H <= 16 or T >= 32 * K) else []
    s += ["tirx"] if (H % 8 == 0 and (H >= 16 or T == 2 * K)) else []
    s += ["smallbh_fp32"] if T <= 8 * K else []
    s += ["inst"] if H % 8 == 0 else []
    return s


def expand(backends, lens, H):
    """'sota:set' / 'sota:k32set' (optionally '@lb') -> one 'sota:<arm>' backend per arm of sota_set for this cell"""
    out = []
    for be in backends:
        base, at = (be[:-3], "@lb") if be.endswith("@lb") else (be, "")
        if base in ("sota:set", "sota:k32set"):
            out += [f"sota:{x}{at}" for x in sota_set(lens, H, base == "sota:k32set")]
        else:
            out.append(be)
    return out


# sweep "e" (e2e9): the tuned SOTA arms e2e5-e2e8 left out (TIRx, FROST piece cap 32, inst, Cake CP 32 parts, small-bh), ours again as
# the same-box anchor; the k32 arms run in their own process (run_sweep splits 'k32' backends off).
BACKENDS_E = {"lb": "ours,sota:set,sota:k32set", "softplus": "ours,sota:set@lb,sota:k32set@lb"}
# sweep "f" (e2e10, vLLM 0.33.0 venv): vLLM's own KDA prefills -- Triton (Kimi-Linear-48B's path, exact unbounded gate) and FlashKDA (the
# default for bounded gates) -- against ours on the same box.
BACKENDS_F = {"lb": "ours,vk:flashkda,vk:triton", "softplus": "ours,vk:triton,vk:flashkda@lb"}
# sweep "g" (L1, 12-04): unaligned calls -- the skewed batch mix8k at H <= 16 (k8bet today, loses to small-bh at H <= 8) and unaligned
# single prompts (k8bet today, not the B = 1 hybrids).  ours (k8bet), ours:pad64 (tail-padded to 64 -> the router's chunk-64 arms), and
# the cell's SOTA set (small-bh fp32, inst, frost, tirx ... as in sweep e).
SUBLAYER_G = [("kimi48", (1, 2, 4, 8), ("mix8k", "one2000", "one8100", "one16100")), ("kimi_k3", (8, 16), ("mix8k",)),
              ("glm53_flash", (4, 8), ("mix8k",)), ("afm_kda", (2,), ("mix8k",))]
BACKENDS_G = {"lb": "ours,ours:pad64,ours:pad64k,sota:set", "softplus": "ours,ours:pad64,ours:pad64k,sota:set@lb"}
# sweep "g2" (e2e15): sweep g's cells again for the arms e2e14 lost (FROST: cudnn-frontend pin; Cake CP: built without TIRx's CUDA_PATH;
# the k32 arms) and ours:pad64 with the fused pack layout (e2e14's index_copy_ layout was a scatter)
BACKENDS_G2 = {"lb": "ours:pad64,ours:pad64k,sota:frost,sota:cake_cp,sota:k32set",
               "softplus": "ours:pad64,ours:pad64k,sota:frost@lb,sota:cake_cp@lb,sota:k32set@lb"}
# sweep "g3" (e2e16): the B = 1 unaligned cells again, pad64k now on the nearest measured cell's arm (kda_b200.arms.route_b1_padded:
# CP at H16, SF at H8, the route hybrids at H32), paired on one box with the SOTA arms that won or tied there (FROST, k32, small-bh, auto)
SUBLAYER_G3 = [("kimi48", (1, 2, 4, 8), ("one2000", "one8100", "one16100"))]
BACKENDS_G3 = {"lb": "ours:pad64k,sota:frost,sota:k32set,sota:smallbh_fp32,sota:auto,sota:cake_cp",
               "softplus": "ours:pad64k,sota:frost@lb,sota:k32set@lb,sota:smallbh_fp32@lb,sota:auto@lb,sota:cake_cp@lb"}
# sweep "g4" (e2e17): Cake CP (affine CP, B = 1) on sweep g3's cells, paired with pad64k (e2e15 / e2e16: Cake's JIT found no ninja)
BACKENDS_G4 = {"lb": "ours:pad64k,sota:cake_cp,sota:k32set", "softplus": "ours:pad64k,sota:cake_cp@lb,sota:k32set@lb"}
# sweep "g5" (e2e19): pad64k one8100 at Kimi TP1 / 2 / 4 (H32 / 16 / 8) -- the rah u-scale fix must leave the timing as e2e16's
SUBLAYER_G5 = [("kimi48", (1, 2, 4), ("one8100",))]
BACKENDS_G5 = {"lb": "ours:pad64k", "softplus": "ours:pad64k"}
SWEEPS = {"a": (SUBLAYER, BACKENDS), "b": (SUBLAYER, BACKENDS_B), "c": (SUBLAYER_C, BACKENDS_C), "d": (SUBLAYER_D, BACKENDS_D),
          "e": (SUBLAYER, BACKENDS_E), "f": (SUBLAYER, BACKENDS_F), "g": (SUBLAYER_G, BACKENDS_G), "g2": (SUBLAYER_G, BACKENDS_G2), "g3": (SUBLAYER_G3, BACKENDS_G3), "g4": (SUBLAYER_G3, BACKENDS_G4), "g5": (SUBLAYER_G5, BACKENDS_G5)}
