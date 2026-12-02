import srvsim as S
P = dict(Lp=18000, F0=25000, Lw=12000)
# ring skeleton with copies (Lsduhoz, DR w4) H16 8K: 244.2k -> Tring with bytes
for Tr in (2800, 3000, 3200, 3400):
    r = S.sim(16, 8192, 4, P["Lp"], 250, Tring=Tr, F0=P["F0"], Lw=P["Lw"])
    print("skel+copies Tring", Tr, round(r["end"] / 244180, 3))
# full chain lzf5 w3: H16 8K 312.7k, H16 16K 583.2k; H32 8K 336.7k
for Tc in (1000, 1050, 1100, 1150):
    out = []
    for nch, T, D, m in ((16, 8192, 3, 312690), (16, 16384, 3, 583180), (32, 8192, 3, 336670)):
        r = S.sim(nch, T, D, P["Lp"], Tc, Tring=3200, F0=P["F0"], Lw=P["Lw"])
        out.append(round(r["end"] / m, 3))
    print("full Tc", Tc, out)
