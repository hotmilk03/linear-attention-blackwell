"""The PKH B200 rounds' rows and arms (pkh1 / pkh2 / pkh3: results/pkh<n>/PREREG_PKH<n>.md), shared by
tests/pkh_precompile.py, tests/pkh_round.py and tests/pkh_pred.py (rows(round) -> {row id: (id, lens, H, h0, arms)}).
Rows run at kernel head counts (H % 8 == 0): the e2e layout pads H 12 / 20 with zero heads to 16 / 24, i.e. the same kernels and plans
as the H16 / H24 rows (PREREG: predictions of H12 / H20 = those rows').  k8 is the bitwise reference of every row (the WS hybrids and
k8dhs are recorded bit-identical to k8); the first non-k8 arm of a row is today's route (batch.route / routes_old.json / routes.json)."""
MIX8K = [3008, 2048, 1216, 960, 640, 320, 128, 64]      # Kimi mix8k [3000, 2048, 1200, 900, 600, 300, 100, 44] padded to 64


def PKH(ms):
    return [f"route:pkh{m}_x5mnq1_w2" for m in ms]


# (row id, lens, H, h0, arms).  12-05 (coordinator, axes1 baselines k8dhs 133.2 / 137.5 us at mix8k H16 / H32): the m sweep goes to
# H16 / H24 (H12 / H20 = the same kernels and plans after the e2e zero-head padding); H32 is a NO-GAIN check row (one PKH arm).
ROUND = [
    ("mix8k:16", MIX8K, 16, "random", ["route:k8", "route:k8dhs"] + PKH((32, 40, 48, 56, 64))),
    ("mix8k:24", MIX8K, 24, "random", ["route:k8", "route:k8dhs"] + PKH((40, 48, 56, 64))),
    ("mix8k:32", MIX8K, 32, "random", ["route:k8", "route:k8dhs"] + PKH((56,))),
    ("16x1024:8", [1024] * 16, 8, "random", ["route:k8", "route:k8dhs"] + PKH((64,))),
    ("16x1024:16", [1024] * 16, 16, "random", ["route:k8", "route:k8dhs"] + PKH((64,))),
    ("ctrlB:16", [1024, 3072, 4096], 16, "random", ["route:k8", "route:x5mnq1_w2"] + PKH((48,))),
    ("ctrl1:16", [2048], 16, "random", ["route:lzf5dx_rahWTME_x5rnq1_w4"]),
]
ROWS = {r[0]: r for r in ROUND}


def pad64(lens):
    """the plugin's layout: every sequence padded at its tail to a multiple of 64 tokens (e2e/pack_inputs.py)"""
    return [-(-int(x) // 64) * 64 for x in lens]


# pkh2 (12-05, after the router refit 4b0dfe1): (1) a second-box replicate of mix8k:16 / :24 (router picks pkh48 / pkh56 + neighbours,
# k8dhs, k8; h0 random as in pkh1) with the box controls; (2) chunked-prefill coverage at H16 / H24 (vLLM step budget 8K / 16K: one long
# chunk carrying h0 + new prompts -> h0 'mixed' = row 0 random, rows 1.. zero; unaligned lengths padded to 64 as the plugin does);
# (3) the no-gain keeps.  H12 / H20 (K3 TP8, AFM TP1) run zero-head padded to H16 / H24 in our stack (kernel H % 8 == 0): same kernels
# and plans as the H16 / H24 rows, so no separate rows.  Roles / router picks / predictions: results/pkh2/pkh2_pred.json
# (tests/pkh_pred.py).  At H16 B <= 6 (80 / 96 chains, idle SMs >= 40) the route is a WS hybrid and the PKH branch does not apply:
# those rows carry one PKH PROBE arm (information only).
CP8A = [6144, 1024, 512, 256, 256]                     # 8K step: 6K continuing chunk + 4 prompts
CP8B = [4096, 2048, 1024, 512, 256, 256]               # 8K step: 4K chunk + 5 prompts
SKEW8 = pad64([1500, 1400, 1300, 1200, 1100, 900, 500, 292])  # 8K step, mild skew (-> [1536, 1408, 1344, 1216, 1152, 960, 512, 320])
CP16 = [8192, 4096, 2048, 1024, 512, 512]             # 16K step: 8K chunk + 5 prompts
BND7 = pad64([3500, 1800, 1100, 800, 500, 300, 192])  # 8K step, B 7 (H16: 112 chains, idle 36) -> [3520, 1856, 1152, 832, 512, 320, 192]
K = ["route:k8", "route:k8dhs"]
ROUND2 = [
    ("mix8k:16", MIX8K, 16, "random", K + PKH((40, 48, 56))),
    ("mix8k:24", MIX8K, 24, "random", K + PKH((48, 56, 64))),
    ("ctrlB:16", [1024, 3072, 4096], 16, "random", ["route:k8", "route:x5mnq1_w2"] + PKH((48,))),
    ("ctrl1:16", [2048], 16, "random", ["route:lzf5dx_rahWTME_x5rnq1_w4"]),
    ("cp8a:24", CP8A, 24, "mixed", K + PKH((32, 40, 48))),
    ("cp8b:24", CP8B, 24, "mixed", K + PKH((48, 56, 64))),
    ("cp16:24", CP16, 24, "mixed", K + PKH((48, 56, 64))),
    ("bnd7:16", BND7, 16, "mixed", K + PKH((40, 48, 56))),
    ("skew8:16", SKEW8, 16, "mixed", K + PKH((56,))),
    ("skew8:24", SKEW8, 24, "mixed", K + PKH((56,))),
    ("mix8k:32", MIX8K, 32, "random", K + PKH((56,))),
    ("16x1024:16", [1024] * 16, 16, "random", K + PKH((64,))),
    ("cp8a:16", CP8A, 16, "mixed", ["route:k8", "route:x5mnq1_w2", "route:k8dhs"] + PKH((32,))),
    ("cp8b:16", CP8B, 16, "mixed", ["route:k8", "route:x4mq1_w2", "route:k8dhs"] + PKH((40,))),
    ("cp16:16", CP16, 16, "mixed", ["route:k8", "route:x4mq1_w2", "route:k8dhs"] + PKH((40,))),
]
# pkh3 (12-05): the hybrid-domain extension (batch.PKH_HYB_ON / env KDA_PKH_HYB / route(..., pkh_hyb=)): rows whose pkh2-router pick is a
# WS or RA hybrid, PKH priced against that pick's tail-rule fluid model.  Box controls first (ctrlB:16 / mix8k:16 pkh48 / ctrl1:16, as
# pkh2), then the router's flips (the pkh2 probes cp8b / cp16 at H16, new chunked-prefill mixes with x4m / x3mn / x5mn bases at H16, one
# H8 B 10 row (Kimi TP4), one H32 B 3 row (Kimi TP1)), then the keeps (the pkh2 probe cp8a:16 at 0.973 predicted, two RA picks: Kimi A2
# 16K at H16 (rahWTME_x5mnq1_w2, the closest realistic RA row at 0.992) and cp8b at H8 (rahWTME_x5mnq1_w3), x5mn keeps at H8 (Kimi
# mix8k) and H16 B 3).  The route (pkh2 router) is the decision denominator; k8 is the bitwise reference (RA arms: FP64 only).
CP16B = [12288, 2048, 1024, 512, 256, 256]             # 16K step: 12K continuing chunk + 5 prompts
CP8G = pad64([3000, 2000, 1500, 900, 500, 300])       # 8K step, B 6, two mid chunks -> [3008, 2048, 1536, 960, 512, 320]
CP8F = pad64([5000, 1500, 700, 600, 300])             # 8K step, B 5 -> [5056, 1536, 704, 640, 320]
CP8H = [2048, 1024, 1024, 1024, 1024, 512, 512, 512, 256, 256]   # 8K step, B 10 (H8: 80 chains)
CP3 = [6144, 1024, 1024]                              # 8K step, B 3 (F47 / rtb1 row; H32: 96 chains)
A2 = [12288, 2048, 1024, 1024]                        # Kimi A2 16K (bnd1 / rtb1 row)
CP16H = [8192, 4096, 4096]                            # 16K step, B 3
ROUND3 = [
    ("ctrlB:16", [1024, 3072, 4096], 16, "random", ["route:k8", "route:x5mnq1_w2"] + PKH((48,))),
    ("mix8k:16", MIX8K, 16, "random", K + PKH((48,))),
    ("ctrl1:16", [2048], 16, "random", ["route:lzf5dx_rahWTME_x5rnq1_w4"]),
    ("cp8b:16", CP8B, 16, "mixed", ["route:k8", "route:x4mq1_w2"] + PKH((32, 40, 48))),
    ("cp16:16", CP16, 16, "mixed", ["route:k8", "route:x4mq1_w2"] + PKH((32, 40, 48))),
    ("cp16b:16", CP16B, 16, "mixed", ["route:k8", "route:x4mq1_w2"] + PKH((32, 40))),
    ("cp8g:16", CP8G, 16, "mixed", ["route:k8", "route:x3mnq1_w2"] + PKH((40, 48, 56))),
    ("cp8f:16", CP8F, 16, "mixed", ["route:k8", "route:x5mnq1_w2"] + PKH((32, 40))),
    ("cp8h:8", CP8H, 8, "mixed", ["route:k8", "route:x4mq1_w2"] + PKH((40, 48))),
    ("cp3:32", CP3, 32, "mixed", ["route:k8", "route:x3mnq1_w2"] + PKH((40, 48, 56))),
    ("cp8a:16", CP8A, 16, "mixed", ["route:k8", "route:x5mnq1_w2"] + PKH((32, 40))),
    ("a2:16", A2, 16, "mixed", ["route:k8", "route:rahWTME_x5mnq1_w2"] + PKH((32,))),
    ("cp8b:8", CP8B, 8, "mixed", ["route:k8", "route:rahWTME_x5mnq1_w3"] + PKH((32,))),
    ("mix8k:8", MIX8K, 8, "random", ["route:k8", "route:x5mnq1_w2"] + PKH((32,))),
    ("cp16h:16", CP16H, 16, "mixed", ["route:k8", "route:x5mnq1_w2"] + PKH((32,))),
]
# pkh4a (12-06, PKH stage 2: PKH on the RAH arm; PREREG results/pkh4/PREREG_PKH4A.md): rows / arms / roles in bench/pkh4a.json (the box
# file, as bench/u3box.json); every route:pkh<m>_rahWTME_x5mnq1_w3 arm's bitwise reference is the row's unpacked route:rahWTME_x5mnq1_w3
# (tests/pkh_round.py gate bitwise_vs_ra), every other arm's k8 (RA arms: FP64 only).
def _pkh4a(box=None):
    import json
    import pathlib
    doc = json.loads((pathlib.Path(__file__).resolve().parents[1] / "bench" / "pkh4a.json").read_text())
    if box is None:
        return [(r["row"], r["lens"], r["H"], r["h0"], r["arms"]) for r in doc["rows"]], {}
    full = {r["row"]: r for r in doc["rows"]}
    rows = [(b["row"], full[b["row"]]["lens"], full[b["row"]]["H"], full[b["row"]]["h0"], b["arms"]) for b in doc["boxes"][box]]
    return rows, {b["row"]: bool(b.get("fp64", False)) for b in doc["boxes"][box]}


# 12-06 vast split (bench/pkh4a.json "boxes"): pkh4a1 = the decisive box, pkh4a2 = probes / keeps, pkh4a2s = pkh4a2's 200-call stress-only
# pass of pkh4a1's PKH-RAH arms (tests/pkh_round.py --phase stress)
ROUND4A, _ = _pkh4a()
ROUND4A1, FP64_4A1 = _pkh4a("pkh4a1")
ROUND4A2, FP64_4A2 = _pkh4a("pkh4a2")
ROUND4A2S, _ = _pkh4a("pkh4a2_stress")
PKH4A_RA_REF = "route:rahWTME_x5mnq1_w3"      # the bitwise reference of the PKH-RAH arms


def _pkh4b():
    """pkh4b (12-06): PKH-RAH at H24 / H8 (bench/pkh4b.json); every row's arms + its FP64 flag"""
    import json
    import pathlib
    doc = json.loads((pathlib.Path(__file__).resolve().parents[1] / "bench" / "pkh4b.json").read_text())
    return [(r["row"], r["lens"], r["H"], r["h0"], r["arms"]) for r in doc["rows"]], {r["row"]: bool(r.get("fp64")) for r in doc["rows"]}


ROUND4B, FP64_4B = _pkh4b()
ROUNDS = {"pkh1": ROUND, "pkh2": ROUND2, "pkh3": ROUND3, "pkh4a": ROUND4A, "pkh4a1": ROUND4A1, "pkh4a2": ROUND4A2, "pkh4a2s": ROUND4A2S,
          "pkh4b": ROUND4B}
FP64_ROWS = {"pkh4a1": FP64_4A1, "pkh4a2": FP64_4A2, "pkh4a2s": {}, "pkh4b": FP64_4B}    # rows that carry the FP64 truth (others: --no-fp64)


def fp64_of(rnd, row):
    """whether a round's row computes the FP64 truth (every row of the rounds before the vast split)"""
    return FP64_ROWS.get(rnd, {}).get(row, rnd not in FP64_ROWS)


def ra_ref(spec):
    """pkh4: the bitwise reference of a PKH-RAH arm (route:pkh<m>_rahWTME_*: the unpacked rahWTME_x5mnq1_w3 of the same row), else None"""
    return PKH4A_RA_REF if spec.startswith("route:pkh") and "_rahWTME_" in spec else None


def rows(rnd="pkh1"):
    return {r[0]: r for r in ROUNDS[rnd]}
