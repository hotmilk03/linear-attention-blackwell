"""sv1-recalibrated sensitivity: server prep latency Lp x g (servers + the warm window) -> full route and server-alone, Tc32 1050, a 1.0,
Tring 4150 / 3200 (H32 / H16 full), 3350 (H32 server-alone)."""
import srvsim as S
P = dict(Ls=1500, Lr=900, Ln=600, Lq=600, Ll=850, F0=25000)
def run(nch, T, D, Lp, Tc, Tring):
    return S.sim(nch, T, D, Lp, Tc, Tring=Tring, Lw=Lp + 2000, **P)["end"]
for tag, nch, T, D, Tc, tr in (("8K H32", 32, 8192, 3, 1050, 4150), ("4K H32", 32, 4096, 4, 1050, 4150), ("16K H32", 32, 16384, 3, 1050, 4150), ("8K H16", 16, 8192, 4, 1000, 3200)):
    b = run(nch, T, D, 18000, Tc, tr)
    print(tag, " ".join(f"{g}:{run(nch, T, D, 18000 * g, Tc, tr) / b:.3f}" for g in (0.95, 0.9, 0.85, 0.8, 0.7)), flush=True)
b = run(32, 8192, 3, 18000, 250, 3350)
print("SA 8K H32", " ".join(f"{g}:{run(32, 8192, 3, 18000 * g, 250, 3350) / b:.3f}" for g in (0.95, 0.9, 0.85, 0.8, 0.7)), flush=True)
