"""0c (12-06): the FlashInfer arm with the plugin's mixed-call split, 'fi:<backend>@lb~sp' (e2e/vllm_kda.py FI_SPLIT).  Any CUDA GPU with
vLLM 0.33 + fla: FlashInfer's call is replaced by the fla reference (_ref_call) so the test checks the plumbing, not cuDNN:
  - 'fi:cudnn@lb~sp' on a mixed call (32 x 1-token h0 decodes + long pieces) == MODE 'ref' (which splits) bitwise: o and final state;
  - the fake FlashInfer saw only the long sequences (split), the 1-token ones ran vLLM's op; STATS split_calls +1;
  - 'fi:cudnn@lb' (no suffix): the fake FlashInfer saw the WHOLE call (no split);
  - MODE restored to the suffixed string after the call, also when the call raises.
Prints 'FISPLIT <ok>/<n>'; exit 1 on any failure."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "e2e"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402
from mix_split import inputs, call  # noqa: E402


def main():
    import vllm_kda as VK
    VK.install()
    seen = []

    def fake_fi(backend, q, k, v, g, beta, A, dt, st, lens, gate):
        seen.append((backend, list(lens), gate))
        return VK._ref_call(q.contiguous(), k.contiguous(), v.contiguous(), g, beta, st, list(lens))
    VK._fi_call = fake_fi
    ok, n = 0, 0

    def chk(name, c, detail=""):
        nonlocal ok, n
        n += 1
        ok += bool(c)
        print(f"{'ok  ' if c else 'FAIL'} {name} {detail}", flush=True)
    for H, lens in ((32, [1] * 32 + [2048]), (16, [1] * 32 + [700, 1500, 2300]), (32, [1] * 32 + [8192])):
        x = inputs(lens, H, seed=H + len(lens))
        h0 = x[7]
        with torch.inference_mode():
            VK.SPLIT, VK.CHECK = True, False
            VK.MODE = "ref"
            s0 = dict(VK.STATS.get("split", {})) if isinstance(VK.STATS.get("split"), dict) else None
            o_r, f_r = call(VK, x, h0.clone(), fresh_v=True)
            o_r, f_r = o_r.clone(), f_r.clone()
            VK.MODE = "fi:cudnn@lb~sp"
            seen.clear()
            nsplit0 = VK.STATS.get("split_calls", 0)
            o_s, f_s = call(VK, x, h0.clone(), fresh_v=True)
            nsplit1 = VK.STATS.get("split_calls", 0)
            chk(f"H{H} B{len(lens)} ~sp == ref (o)", torch.equal(o_s, o_r))
            chk(f"H{H} B{len(lens)} ~sp == ref (state)", torch.equal(f_s, f_r))
            longs = [m for m in lens if m > 1]
            chk(f"H{H} B{len(lens)} ~sp: FlashInfer saw only the long sequences", len(seen) == 1 and seen[0][1] == longs and seen[0][0] == "cudnn"
                and seen[0][2] == "lb", str(seen[:1])[:120])
            chk(f"H{H} B{len(lens)} ~sp: split_calls +1", nsplit1 == nsplit0 + 1, f"{nsplit0}->{nsplit1}")
            chk(f"H{H} ~sp: MODE restored", VK.MODE == "fi:cudnn@lb~sp", VK.MODE)
            VK.MODE = "fi:cudnn@lb"
            seen.clear()
            o_w, f_w = call(VK, x, h0.clone(), fresh_v=True)
            chk(f"H{H} B{len(lens)} no suffix: FlashInfer saw the whole call", len(seen) == 1 and seen[0][1] == lens, str([len(s[1]) for s in seen]))
            fb = VK.STATS["fallback"]
            chk(f"H{H} no fallback", fb == 0, f"fallback {fb} errors {VK.STATS['errors'][:1]}")

    def boom(*a, **k):
        raise RuntimeError("x")
    VK.MODE = "fi:cudnn@lb~sp"
    p0 = VK._patched
    VK._patched = boom
    try:
        VK.patched(None)
    except RuntimeError:
        pass
    VK._patched = p0
    chk("MODE restored after a raise", VK.MODE == "fi:cudnn@lb~sp", VK.MODE)
    print(f"FISPLIT {ok}/{n}")
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
