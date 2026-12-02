"""sv2 readout check: SRQH speeds only the SERVER prep copy (the chain CTA's warm-window copy is unchanged: Lw fixed) and may delay the
servers' start (t0: the compute WG's empty role + barrier 14 before the prep's inc).  Lp_srv x 0.91 (= server-alone 0.909)."""
import srvsim as S
P = dict(Ls=1500, Lr=900, Ln=600, Lq=600, Ll=850, F0=25000)
def run(nch, T, D, Tc, tr, g, t0):
    return S.sim(nch, T, D, 18000 * g, Tc, Tring=tr, Lw=20000, t0=t0, **P)["end"]
for tag, nch, T, D, Tc, tr in (("8K H32", 32, 8192, 3, 1050, 4150), ("4K H32", 32, 4096, 4, 1050, 4150), ("16K H32", 32, 16384, 3, 1050, 4150), ("8K H16", 16, 8192, 4, 1000, 3200)):
    b = run(nch, T, D, Tc, tr, 1.0, 0)
    print(tag, " | ".join(f"g {g} t0 {t0}: {run(nch, T, D, Tc, tr, g, t0) / b:.3f}" for g, t0 in ((0.91, 0), (0.91, 3000), (1.0, 3000), (0.91, 6000))), flush=True)
