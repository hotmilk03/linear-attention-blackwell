"""sv2b: H16 route sensitivity to the chain-side ring protocol (Tring with bytes, landing Ll), recalibrated model (Lw = Lp + 2 k)."""
import srvsim as S
P = dict(Ls=1500, Lr=900, Ln=600, Lq=600, F0=25000)
def run(nch, T, D, Tc, Tring, Ll):
    return S.sim(nch, T, D, 18000, Tc, Tring=Tring, Ll=Ll, Lw=20000, **P)["end"]
for tag, T in (("8K H16", 8192), ("16K H16", 16384)):
    b = run(16, T, 4, 1000, 3200, 850)
    row = []
    for tr, ll in ((2700, 850), (2200, 850), (3200, 500), (2700, 500), (1600, 500)):
        row.append(f"Tring {tr} Ll {ll}: {run(16, T, 4, 1000, tr, ll) / b:.3f}")
    print(tag, " | ".join(row), flush=True)
