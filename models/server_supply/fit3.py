"""sv1 recalibration: the warm window's in-SM prep latency scales with the prep (Lw = a Lp); Sa_ (no server compute) = Lp x f on servers AND
on the chain CTA's warm window.  Fit f from Sa_SA / SA (server-alone, 0.777), then Tc(H32), a from the full-route ceilings."""
import srvsim as S, sys
P = dict(Ls=1500, Lr=900, Ln=600, Lq=600, Ll=850, F0=25000)
def run(nch, T, D, Lp, Tc, Tring, a):
    return S.sim(nch, T, D, Lp, Tc, Tring=Tring, Lw=a * Lp + 2000, **P)["end"]
mode = sys.argv[1]
TR = float(sys.argv[3]) if len(sys.argv) > 3 else 2400
if mode == "f":
    base = run(32, 8192, 3, 18000, 250, TR, 0.6)
    for f in (0.15, 0.25, 0.35, 0.45):
        print("f", f, round(run(32, 8192, 3, 18000 * f, 250, TR, 0.6) / base, 3), flush=True)
else:
    f = float(sys.argv[2])
    for Tc32 in (1000, 1050, 1100):
        for a in (0.6, 1.0):
            out = []
            for nch, T, D, Tc in ((32, 8192, 3, Tc32), (32, 4096, 4, Tc32), (32, 16384, 3, Tc32), (16, 8192, 4, 1000)):
                tr = 4150 if nch == 32 else 3200
                b = run(nch, T, D, 18000, Tc, tr, a)
                z = run(nch, T, D, 18000 * f, Tc, tr, a)
                out.append(round(z / b, 3))
            b8 = run(32, 8192, 3, 18000, Tc32, 4150, a)
            print("Tc32", Tc32, "a", a, "Sa ceilings 8K/4K/16K H32, 8K H16:", out, "| lzf5 8K H32 model/meas %.3f" % (b8 / 336670), flush=True)
