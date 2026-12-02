import srvsim as S, itertools
M = [("H16 8K w4", 16, 8192, 4, 211180), ("H16 16K w4", 16, 16384, 4, 386650), ("H32 8K w4", 32, 8192, 4, 314260), ("H32 8K w3", 32, 8192, 3, 304920)]
best = []
for Lp, Tring, F0 in itertools.product((17000, 18000, 19000, 20000), (2400, 2600, 2800), (15000, 25000)):
    errs = []
    for name, nch, T, D, m in M:
        r = S.sim(nch, T, D, Lp, 250, Tring=Tring, F0=F0, Lw=12000)
        errs.append(r["end"] / m)
    best.append((max(abs(e - 1) for e in errs), Lp, Tring, F0, [round(e, 3) for e in errs]))
best.sort()
for b in best[:8]:
    print(b)
