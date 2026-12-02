"""Dry-mode check (no B200 needed): calls with a sequence length that is not a multiple of 64 route to k8bet and build + launch at
H 8-96, B = 1 and B > 1, h0 random / zero / absent; at H 4 nothing of ours is routed (spec None).
  CUTE_DSL_ARCH=sm_100a python tests/unaligned.py"""
import sys, random, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import torch
from kda_b200 import jit, arms as AR
jit.spoof_b200(); torch.cuda.set_stream(torch.cuda.Stream()); jit.install_hook("check")
import inputs as IN, kda_b200
rng = random.Random(7); ok = bad = 0; seen = set()
cases = [([1000], 8), ([3000], 32), ([100, 200, 300], 16)]
for H in (4, 8, 16, 32, 64, 96):
    for _ in range(3):
        B = rng.choice([1, 2, 3, 5, 8])
        lens = [rng.randrange(1, 70) * 64 + rng.choice([0, 1, 17, 63]) for _ in range(B)]
        if all(x % 64 == 0 for x in lens): lens[0] += 5
        cases.append((lens, H))
for lens, H in cases:
    for h0 in ("random", "zero", "absent"):
        spec = AR.route_batch(lens, H, h0 != "absent")
        if H % 8:
            ok += spec is None; bad += spec is not None
            print(H, h0, lens[:6], spec, "no arm (expected)" if spec is None else "UNEXPECTED ARM", flush=True)
            continue
        try:
            (q, k, v, g, beta, A_log, dt, cu), st0 = IN.make_batch(lens, H, h0)
            c = kda_b200.make_call(q, k, v, g, beta, A_log, dt, None if h0 == "absent" else st0, cu_seqlens=lens, h0=h0 != "absent")
            c(); torch.cuda.synchronize(); ok += 1; r = "ok"
        except Exception as e:
            bad += 1; r = f"{type(e).__name__}: {str(e)[:200]}"
        print(H, h0, lens[:6], spec, r, flush=True)
miss = [e for e in jit.CACHE_EV if not e["hit"]]
print("UNALIGNED", ok, "ok", bad, "bad; compiled on first use", len(miss), "kernels")
sys.exit(1 if bad else 0)
