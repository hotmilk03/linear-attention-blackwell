import srvsim as S
for nch, T, D, Tc, m, tag in ((32, 8192, 3, 1150, 336670, "8K H32 w3"), (32, 4096, 4, 1150, 95.18 * 1840, "4K H32 w4"), (32, 16384, 3, 1150, None, "16K H32 w3"),
                              (16, 8192, 4, 1000, 152.73 * 1965, "8K H16 w4 route")):
    base = S.sim(nch, T, D, 18000, Tc, Tring=3200, F0=25000, Lw=12000)["end"]
    row = []
    for f in (0.88, 0.80, 0.70, 0.5, 0.2):
        r = S.sim(nch, T, D, 18000 * f, Tc, Tring=3200, F0=25000, Lw=12000)["end"]
        row.append(f"{f}:{r / base:.3f}")
    sa = S.sim(nch, T, D, 18000, 250, Tring=2400, F0=25000, Lw=12000)["end"]
    print(tag, "model base", round(base), ("meas " + str(round(m)) + " ratio %.3f" % (base / m)) if m else "", "| server-alone/base %.3f" % (sa / base), "|", " ".join(row), flush=True)
