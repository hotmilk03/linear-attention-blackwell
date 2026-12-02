# GENERATED copy of exp/_tmp/kf/ksc/d31/hyplan_src.py (pk31_fork.py).  Do not edit.
"""d31 hybrid (k8 chains + idle-SM prep servers through a per-(chain, instance) L2 ring): pure-python plan + workspace layout
(no torch / cutlass).  Copied verbatim into the generated fork as pk31/hyplan.py by pk31_fork.py; imported by pk31/forward.py,
pk31_proto.py and pk31_run.py, so the kernel constants, the host plan and the models share ONE definition.  d31/DESIGN.md §1-§2.

Roles (one launch, grid = SM count, one CTA per SM, all co-resident):
  CTA s <  NCH  chain: k8 on one whole chain (piece s of the k8 plan).  Prep instance i (chunks c = i mod 5) is SERVED when bit i of
                the mask is set: its ra warp takes the chain's records from ring (s, i) instead of computing them; the other instances
                compute (k8's fused prep loop, unchanged).  The chain roles (compute / epilogue / MMA / loader) are pk30's.
  CTA s >= NCH  server: the chain roles see an empty piece range; the prep warps run k8's fused prep loop (COMPUTE mode) or load
                DUMP records (COPY mode, the pi oracle) over the server's units; epilogue warps 4-7 (stage s -> warp 4 + (s & 3))
                store each finished stage into its ring slot (MDW: the thread that waited for its bulk writes releases ready itself)
                and free the stage.
Units: the served chunks of one chain inside one 5-chunk window form runs of consecutive chunks; a unit is one run (cta, c0, n).
Global unit order = (window, chain CTA, run); unit u -> server u mod N_srv (static round-robin: every chain's production front
advances at the same rate, the load differs by at most one unit per server, no host or device scheduling state); every server
works through its units in increasing u (deadlock-freedom argument: DESIGN.md §2.3).
Workspace = the kernel's expt tensor (bytes):
  [0, 16 KB)        int64 DUMP record bases, one per chain piece (= the pk30 DUMP / REPLAY header, offset by K records)
  [16 KB, 32 KB)    int32 hybrid header: MAGIC, NCH, W_r, MODE, NSRV, CNT, RING, MASK, ..., POFF + s = server unit range of CTA s
  [CNT, RING)       counters per ring (cta, i): 256 B; ready[slot] (int32, = record index + 1 held by the slot) at +4 slot,
                    consumed (int32, records of this ring whose loads have landed in the chain's smem) at +CON
  [RING, ...)       ring records [cta][i][slot], dsp10 record layout (WS_REC bytes each; A | B | . | D | GT | BT)
  [32 KB + K WS_REC, ...)  DUMP records (COPY mode and the DUMP / REPLAY arms; record (piece j, chunk c) at base[j] + c)
"""

C = 32
NST = 5                      # k8: prep instances = stages; chunk c of a one-piece chain CTA belongs to instance c mod 5
WS_HDR = 32768               # = kernel WS_HDR (the DUMP record area starts here, at record index base[j])
WS_REC = 35456               # = kernel WS_REC (dsp10 record stride)
HDR_OFF = 16384              # byte offset of the int32 hybrid header inside expt (kernel HY_HDRF = HDR_OFF // 4 float32 elements)
HDR_W = 4096
H_MAGIC, H_NCH, H_WR, H_MODE, H_NSRV, H_CNT, H_RING, H_MASK, H_NUNIT = 0, 1, 2, 3, 4, 5, 6, 7, 8
H_POFF = 64                  # words H_POFF .. H_POFF + G: server unit range per CTA (chain CTAs: empty)
MAGIC = 0x4831               # 'H1'
CNTB = 256                   # bytes of counters per ring (ready[<= 16] in the first 64 B, consumed at +CON: separate 128 B lines)
CON = 128
WR_MAX = 8                   # ring slots per (chain, instance): the area is sized for WR_MAX, the header picks W_r <= WR_MAX
WR_DEFAULT = 4
MIN_SRV = 16                 # routing: hybrid only with >= MIN_SRV idle SMs (else k8)
MODES = {"compute": 0, "copy": 1}


def served(mask):
    return [i for i in range(NST) if (mask >> i) & 1]


def runs_of_window(m, n, mask):
    """the served chunks of window m (chunks 5m .. 5m+4, < n) as runs of consecutive chunks [(c0, len)]"""
    out, cur = [], None
    for c in range(NST * m, min(NST * m + NST, n)):
        if (mask >> (c % NST)) & 1:
            if cur is None:
                cur = [c, 1]
            else:
                cur[1] += 1
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


def units(chunks, mask):
    """chunks[j] = chunk count of chain CTA j -> the global unit list [(cta, c0, n)] in (window, cta, run) order"""
    out = []
    nw = max(((n + NST - 1) // NST for n in chunks), default=0)
    for m in range(nw):
        for j, n in enumerate(chunks):
            for c0, ln in runs_of_window(m, n, mask):
                out.append((j, c0, ln))
    return out


def assign(chunks, mask, n_srv):
    """server -> its units, in increasing global unit index (static round-robin)"""
    srv = [[] for _ in range(n_srv)]
    for u, x in enumerate(units(chunks, mask)):
        srv[u % n_srv].append(x)
    return srv


def layout(nch, dump_chunks=0):
    """byte offsets: counters, ring (sized for WR_MAX), K (record index of the first DUMP record), total bytes"""
    cnt = WS_HDR
    ring = cnt + ((nch * NST * CNTB + 1023) // 1024) * 1024
    ring_end = ring + nch * NST * WR_MAX * WS_REC
    K = (ring_end - WS_HDR + WS_REC - 1) // WS_REC
    total = WS_HDR + (K + dump_chunks) * WS_REC
    return dict(cnt=cnt, ring=ring, ring_end=ring_end, K=K, total=total)


def counter_addr(cnt, cta, i):
    return cnt + (cta * NST + i) * CNTB


def ring_addr(ring, cta, i, slot, wr):
    return ring + ((cta * NST + i) * wr + slot) * WS_REC


def dump_bases(chunks, K):
    """int64 DUMP header: base[j] = K + chunks of pieces < j"""
    out, acc = [], K
    for n in chunks:
        out.append(acc)
        acc += n
    return out


def route_ok(nch, sm, mask, one_piece_full, min_srv=MIN_SRV):
    return bool(one_piece_full) and mask != 0 and nch >= 1 and sm - nch >= min_srv


def build(chain_ids, chain_tok, sm, mask, mode="compute", wr=WR_DEFAULT, dump=False, min_srv=MIN_SRV):
    """host plan of one hybrid launch.
    chain_ids[j], chain_tok[j]: chain id (seq * H + head) and token count of chain CTA j (one whole chain per CTA, k8's plan order);
    sm = grid (SM count); mask = served prep instances (bit i = instance i); mode 'compute' | 'copy'; wr = ring slots per (chain,
    instance) (power of two <= WR_MAX).  Returns the plan arrays (python lists: chain pieces then server units), the int32 header
    (HDR_W words), the int64 DUMP bases of the chain pieces, the layout and per-server statistics."""
    nch = len(chain_ids)
    assert all(t % C == 0 and t > 0 for t in chain_tok), "hybrid: full chunks only"
    assert wr & (wr - 1) == 0 and 1 <= wr <= WR_MAX, wr
    assert 0 < mask < (1 << NST), mask
    nsrv = sm - nch
    if nsrv < max(1, min_srv):
        raise ValueError(f"hybrid: {nch} chains leave {nsrv} server SMs (< {min_srv})")
    if sm + 1 > HDR_W - H_POFF:
        raise ValueError("hybrid: too many CTAs for the header")
    chunks = [t // C for t in chain_tok]
    srv = assign(chunks, mask, nsrv)
    soff, sch, st0, stn, ssr, sds = [0], [], [], [], [], []
    for s in range(sm):
        if s < nch:
            sch.append(chain_ids[s])
            st0.append(0)
            stn.append(chain_tok[s])
            ssr.append(-1)
            sds.append(-1)
        soff.append(len(sch))
    poff = [0] * (sm + 1)
    for s in range(nch + 1):
        poff[s] = nch
    for k in range(nsrv):
        poff[nch + k] = len(sch)
        for j, c0, n in srv[k]:
            sch.append(chain_ids[j])
            st0.append(c0 * C)
            stn.append(n * C)
            ssr.append(-1)
            sds.append(j)                    # the consumer CTA (ring row); COPY: the DUMP piece
        poff[nch + k + 1] = len(sch)
    lay = layout(nch, sum(chunks) if dump else 0)
    hdr = [0] * HDR_W
    hdr[H_MAGIC], hdr[H_NCH], hdr[H_WR], hdr[H_MODE], hdr[H_NSRV] = MAGIC, nch, wr, MODES[mode], nsrv
    hdr[H_CNT], hdr[H_RING], hdr[H_MASK], hdr[H_NUNIT] = lay["cnt"], lay["ring"], mask, len(sch) - nch
    for i, v in enumerate(poff):
        hdr[H_POFF + i] = v
    srv_chunks = [sum(n for _, _, n in x) for x in srv]
    return dict(soff=soff, schain=sch, spt0=st0, sptn=stn, ssrc=ssr, sdst=sds, hdr=hdr, poff=poff, servers=srv, nch=nch, nsrv=nsrv,
                wr=wr, mask=mask, mode=mode, chunks=chunks, layout=lay, bases=dump_bases(chunks, lay["K"]), srv_chunks=srv_chunks,
                served_chunks=sum(srv_chunks), total_chunks=sum(chunks),
                f=sum(srv_chunks) / max(1, sum(chunks)), ring_bytes_used=nch * len(served(mask)) * wr * WS_REC)


def emulate(P):
    """$0 dataflow emulation of the kernel's address arithmetic on a plan (mirrors pk31/kernel.py text; DESIGN.md §2.4):
    walks every server position exactly as the dumpers / server prep do (stage = position mod 5) and every served chain instance's
    records as its ra warp does; checks that every served (cta, chunk) is produced exactly once, consumed exactly once, the
    producer's and the consumer's ring slot / counter addresses agree, rings and counters are disjoint and inside the layout, the
    COPY source record equals the DUMP writer's record, and no unserved chunk is produced.  Returns dict(ok, errors, stats)."""
    err = []
    lay, wr, nch, mask = P["layout"], P["wr"], P["nch"], P["mask"]
    hdr = P["hdr"]
    prod, cons = {}, {}
    for s in range(nch, nch + P["nsrv"]):
        k0, k1 = hdr[H_POFF + s], hdr[H_POFF + s + 1]
        pos = 0
        for kx in range(k1 - k0):
            pc = k0 + kx
            n = (P["sptn"][pc] + C - 1) // C
            j = P["sdst"][pc]
            c0 = P["spt0"][pc] // C
            for ci in range(n):
                c = c0 + ci
                jr, i = c // NST, c - (c // NST) * NST
                if not (mask >> i) & 1:
                    err.append(f"server {s} position {pos}: chunk {c} of cta {j} is not served")
                ring = (j, i)
                slot = jr & (wr - 1)
                ra = hdr[H_RING] + ((j * NST + i) * hdr[H_WR] + slot) * WS_REC
                ca = hdr[H_CNT] + (j * NST + i) * CNTB
                src = WS_HDR + (P["bases"][j] + c) * WS_REC       # COPY: the DUMP record of (piece j, chunk c)
                dst_dump = WS_HDR + (P["bases"][j] + c) * WS_REC  # the DUMP writer (pk30 P30_ 1) on chain piece j, chunk c
                if (j, c) in prod:
                    err.append(f"(cta {j}, chunk {c}) produced twice")
                prod[(j, c)] = (ra, ca, slot, jr + 1, src == dst_dump, s, pos)
                pos += 1
    for j in range(nch):
        n = P["chunks"][j]
        for i in served(mask):
            for r in range((n - i + NST - 1) // NST):
                c = i + NST * r
                ra = hdr[H_RING] + ((j * NST + i) * hdr[H_WR] + (r & (hdr[H_WR] - 1))) * WS_REC
                ca = hdr[H_CNT] + (j * NST + i) * CNTB
                cons[(j, c)] = (ra, ca, r & (wr - 1), r + 1)
    if set(prod) != set(cons):
        miss = sorted(set(cons) - set(prod))[:5]
        extra = sorted(set(prod) - set(cons))[:5]
        err.append(f"produced != consumed: missing {miss}, extra {extra}")
    for key in set(prod) & set(cons):
        p, q = prod[key], cons[key]
        if p[:4] != q:
            err.append(f"{key}: producer slot / counter / ready value {p[:4]} != consumer {q}")
        if not p[4]:
            err.append(f"{key}: COPY source != DUMP record")
    rings = sorted({(v[0] - hdr[H_RING]) // WS_REC for v in prod.values()})
    if prod and (min(v[0] for v in prod.values()) < lay["ring"] or max(v[0] for v in prod.values()) + WS_REC > lay["ring_end"]):
        err.append("ring record outside the ring area")
    if prod and max(v[1] for v in prod.values()) + CNTB > lay["ring"]:
        err.append("counters overlap the ring")
    if lay["ring_end"] > WS_HDR + lay["K"] * WS_REC:
        err.append("ring overlaps the DUMP area")
    per_srv = {}
    for v in prod.values():
        per_srv[v[5]] = per_srv.get(v[5], 0) + 1
    return dict(ok=not err, errors=err[:20], produced=len(prod), rings_touched=len(rings),
                srv_min=min(per_srv.values(), default=0), srv_max=max(per_srv.values(), default=0))
