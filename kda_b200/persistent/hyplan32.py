# r5a: pk73c3's hyplan32 + H_CPN.  # cp3: pk72c2's hyplan32 + the CPF exit-flag words.  # cp2: pk71cp's hyplan32 with CPD at warm <= 1.  # cp1: pk70p1's hyplan32 + CPD.  # GENERATED from c18s/pk56s/hyplan32.py (+ c18w RAMP).  Do not edit.
# Previously: GENERATED copy of the shared planner source.
"""d32 hybrid hand-off v2 (pk32 P32_ V2): pure-python plan + workspace layout + dataflow emulation (no torch / cutlass).  Copied
verbatim into the generated fork as pk32/hyplan32.py by pk32_fork.py; imported by pk32/forward.py, pk32_proto.py and pk32_run.py,
so the kernel constants, the host plan and the models share ONE definition.  d32/DESIGN.md §1-§2.

What changes against d31 (hyplan.py, which stays the plan of the P31_-only arms):
  * rings are generalised: ring id rid = cta * 5 + inst * GI, served index n = rec * RM + inst * RI, slot = n mod D
      per-instance  (GI 1, RM 1, RI 0): d31's rings, D slots each (record rec of instance i -> slot rec mod D)
      per-chain     (GI 0, RM r, RI 1): one ring per chain (id 5 cta) shared by its r served instances in chunk order (mask (1 << r) - 1)
    Ring ids stay 5 cta .. 5 cta + 4 in both modes (NG = 5), so a chain's counters are always its five 256-B blocks (the kernel-end
    reset zeroes them without a loop) and its records stay inside its 5 * WR_MAX-record area (D <= WR_MAX in both modes)
  * consumed is PER SLOT (cons[slot] = n + 1 once record n has LANDED in the chain's smem: early consumed, EC), so a per-chain ring
    with several writer instances keeps one writer per slot at a time (the slot's next record can only be written after cons)
  * assignment: groups G (chain-affine): chains and servers are split into G contiguous blocks; every block is d31's static round-robin
    over its own units in (window, chain, run) order (G 1 == d31)
  * DC (decoupled oracle): chains replay the DUMP records (no ready poll, no consumed), servers compute + store without waiting
Header words (int32, at HDR_OFF bytes of expt): d31's MAGIC .. NUNIT, then NG 9, GI 10, RM 11, RI 12, DC 13; POFF 64 + s.
Layout: identical to hyplan.layout (same WR_MAX / CNTB / WS_REC), so the d30 DUMP arm (k8dp, P30_ 1) writes its records where the DC
arms read them.  Counters per ring: ready[slot] at +4 slot, cons[slot] at +CON + 4 slot (D <= 16).
cp1 CPD: build(dedup=src, uz=True) serves only SOURCE chains (src[j] == j); a dependent (transfer) chain reads its
source's ring slots and keeps its own counters; header words H_DDS + j = src[j], H_DDP + j = the dependent of source j or -1; the U area gets
one extra never-written ring (rid nch * 5, D slots): a transfer chain's u copy reads it (u = 0).  emulate() checks the two-consumer form
(emulate_dd)."""

C = 32
NST = 5
WS_HDR = 32768
WS_REC = 35456
HDR_OFF = 16384
HDR_W = 4096
H_MAGIC, H_NCH, H_WR, H_MODE, H_NSRV, H_CNT, H_RING, H_MASK, H_NUNIT = 0, 1, 2, 3, 4, 5, 6, 7, 8
H_NG, H_GI, H_RM, H_RI, H_DC = 9, 10, 11, 12, 13
H_WARM = 14                  # r39 T1 WS: windows < H_WARM are prepped by the chain CTA itself
H_CPF = 17                   # cp3 CPF: byte offset of the chain CTAs' exit flags
H_CPN = 18                   # r5a CPN: pieces per head N of a CP call (2N - 1 sequences)
H_SIDE = 16                 # c19s SDS: byte offset of the side channel (chain j, slot s at + 9344 (j 32 + s))
SD_K, SD_B = 32, 9344         # c19s SDS: slots per chain, slot bytes
H_U = 15                     # rah RAH: byte offset of the U ring (u of record slot rid * D + slot at + 8192 (rid * D + slot))
U_BYTES = 8192               # rah RAH: one u tile per record slot
H_DDS, H_DDP = 1024, 1536    # cp1 CPD: src[j] / dependent of j (-1) per chain CTA j
H_POFF = 64
H_PHB = 2048                 # pu0 PHU: user row of kernel row 0 of piece p (PH-map with unequal cuts), p < N <= 32
MAGIC = 0x4832               # 'H2'
CNTB = 256
CON = 128
WR_MAX = 8                   # = hyplan.WR_MAX: the ring area holds nch * 5 * WR_MAX records (address space)
D_MAX = 16                   # ready[] / cons[] entries per ring (64 B each)
MIN_SRV = 16
RINGS = ("inst", "chain")
REC_BYTES = 31296            # bytes written / read per served chunk (A 16384 + B 12288 + D 2048 + GT 512 + BT 64)


def served(mask):
    return [i for i in range(NST) if (mask >> i) & 1]


def contiguous(mask):
    return mask != 0 and (mask & (mask + 1)) == 0


def runs_of_window(m, n, mask):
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


def units(chunks, mask, ctas=None, warm=0, ramp=0):
    """the unit list [(cta, c0, n)] in (window, cta, run) order over the chain CTAs `ctas` (default: all); windows < warm are
    the chain's own (r39 T1 WS).  c18w RAMP: windows warm .. warm + ramp - 1 as single-chunk units in (window, instance, cta) order"""
    ctas = list(range(len(chunks))) if ctas is None else list(ctas)
    out = []
    nw = max(((chunks[j] + NST - 1) // NST for j in ctas), default=0)
    for m in range(int(warm), nw):
        if m < int(warm) + int(ramp):
            for i in range(NST):
                if (mask >> i) & 1:
                    for j in ctas:
                        if NST * m + i < chunks[j]:
                            out.append((j, NST * m + i, 1))
            continue
        for j in ctas:
            for c0, ln in runs_of_window(m, chunks[j], mask):
                out.append((j, c0, ln))
    return out


def blocks(n, g):
    """n items into g contiguous blocks (sizes differ by <= 1): [(lo, hi)]"""
    return [(n * k // g, n * (k + 1) // g) for k in range(g)]


def assign(chunks, mask, n_srv, groups=1, warm=0, ramp=0, src=None):
    """server -> its units in increasing (group-local) unit order.  groups 1: d31's static round-robin over all chains; groups G:
    chain block k (contiguous) is served only by server block k, each block a round-robin of its own units (deadlock-freedom: d31's
    argument inside every block; blocks share nothing)"""
    cl = [j for j in range(len(chunks)) if src is None or src[j] == j]        # cp1 CPD: source chains only
    nch = len(cl)
    g = max(1, min(int(groups), nch, n_srv))
    srv = [[] for _ in range(n_srv)]
    for (c_lo, c_hi), (s_lo, s_hi) in zip(blocks(nch, g), blocks(n_srv, g)):
        ns = s_hi - s_lo
        for u, x in enumerate(units(chunks, mask, cl[c_lo:c_hi], warm, ramp)):
            srv[s_lo + u % ns].append(x)
    return srv


def layout(nch, dump_chunks=0, rah=False, side=False, uz=False, cpf=False):
    """== hyplan.layout: counters, ring (sized for WR_MAX per (chain, instance)), K (record index of the first DUMP record), total"""
    cnt = WS_HDR
    ring = cnt + ((nch * NST * CNTB + 1023) // 1024) * 1024
    ring_end = ring + nch * NST * WR_MAX * WS_REC
    K = (ring_end - WS_HDR + WS_REC - 1) // WS_REC
    total = WS_HDR + (K + dump_chunks) * WS_REC
    out = dict(cnt=cnt, ring=ring, ring_end=ring_end, K=K, total=total)
    if rah:
        # rah RAH: the U ring after everything else (the ring / DUMP addresses of the other arms do not move)
        u = ((total + 1023) // 1024) * 1024
        out.update(u=u, total=u + (nch * NST * WR_MAX + (WR_MAX if uz else 0)) * U_BYTES)   # cp1 CPD uz: + the zero ring
    if side:
        # c19s SDS: the side channel after the U ring (K slots per chain; flags live in the counter blocks)
        assert rah, "c19s SDS: on RAH only"
        sd = ((out["total"] + 1023) // 1024) * 1024
        out.update(side=sd, total=sd + nch * SD_K * SD_B)
    if cpf:
        # cp3 CPF: one int32 exit flag per chain CTA after everything else (zeroed by the host on eager calls and by the correction's last CTA)
        cf = ((out["total"] + 1023) // 1024) * 1024
        out.update(cpf=cf, total=cf + ((nch * 4 + 255) // 256) * 256)
    return out


def ring_params(ring, mask, slots):
    """(NG, GI, RM, RI) of a ring mode (NG = 5 always: the ring-id stride per chain); raises on an invalid combination"""
    if ring == "inst":
        if not 1 <= slots <= WR_MAX:
            raise ValueError(f"per-instance ring: 1 <= D <= {WR_MAX} (got {slots})")
        return NST, 1, 1, 0
    if ring == "chain":
        if not contiguous(mask):
            raise ValueError("per-chain ring: contiguous mask (1 << r) - 1 only")
        if not 1 <= slots <= WR_MAX:
            raise ValueError(f"per-chain ring: 1 <= D <= {WR_MAX} (got {slots})")
        return NST, 0, bin(mask).count("1"), 1
    raise ValueError(ring)


def rec_of(c):
    return c // NST, c % NST


def ring_slot(P, cta, c):
    assert c // NST >= P.get("warm", 0), "WS: a chain-local chunk has no ring slot"
    """(rid, n, slot) of chunk c of chain CTA cta (the dumper's formula; the kernel computes the same)"""
    rec, i = rec_of(c)
    rid = cta * NST + i * P["GI"]
    n = (rec - P.get("warm", 0)) * P["RM"] + i * P["RI"]
    return rid, n, n % P["D"]


def dump_bases(chunks, K):
    out, acc = [], K
    for n in chunks:
        out.append(acc)
        acc += n
    return out


def route_ok(nch, sm, mask, one_piece_full, min_srv=MIN_SRV):
    return bool(one_piece_full) and mask != 0 and nch >= 1 and sm - nch >= min_srv


def build(chain_ids, chain_tok, sm, mask, ring="inst", slots=2, groups=1, dc=False, dump=False, min_srv=MIN_SRV, warm=0, rah=False,
          srv_cap=0, ramp=0, side=False, dedup=None, cpf=False):
    """host plan of one v2 hybrid launch (one whole chain per chain CTA, k8's plan order).  Returns the plan arrays (chain pieces then
    server units), the int32 header, the int64 DUMP bases, the layout, ring parameters and per-server statistics."""
    nch = len(chain_ids)
    assert all(t % C == 0 and t > 0 for t in chain_tok), "hybrid: full chunks only"
    assert 0 < mask < (1 << NST), mask
    warm = int(warm)
    assert 0 <= warm <= 7 and not (warm and dc), "WS: 0 <= warm <= 7, not with DC"
    ramp = int(ramp)
    assert 0 <= ramp <= 8 and not (ramp and dc), "c18w RAMP: 0 <= ramp <= 8, not with DC"
    NG, GI, RM, RI = ring_params(ring, mask, slots)
    nsrv = sm - nch
    if nsrv < max(1, min_srv):
        raise ValueError(f"hybrid: {nch} chains leave {nsrv} server SMs (< {min_srv})")
    if sm + 1 > HDR_W - H_POFF:
        raise ValueError("hybrid: too many CTAs for the header")
    chunks = [t // C for t in chain_tok]
    ncap = nsrv if not srv_cap else max(1, min(nsrv, int(srv_cap)))     # c18p: only the first ncap server CTAs serve
    src_ = check_dedup(dedup, chunks, nch) if dedup is not None else None
    assert src_ is None or (not dc and not dump and not side and True), "cp1 / cp2 CPD (ra0: RAH or k8; j0a / j0b: J0 <= 7 on both): no DC / DUMP / SDS"
    srv = assign(chunks, mask, ncap, groups, warm, ramp, src_) + [[] for _ in range(nsrv - ncap)]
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
            sds.append(j)                    # the consumer CTA (ring row)
        poff[nch + k + 1] = len(sch)
    need_dump = bool(dump or dc)
    assert not (rah and dc), "rah RAH: no DC (f0: any served-instance mask)"
    assert not cpf or src_ is not None, "cp3 CPF: on the CP-LB (dedup) plan only"
    lay = layout(nch, sum(chunks) if need_dump else 0, rah=rah, side=side, uz=src_ is not None, cpf=cpf)
    hdr = [0] * HDR_W
    hdr[H_MAGIC], hdr[H_NCH], hdr[H_WR], hdr[H_MODE], hdr[H_NSRV] = MAGIC, nch, slots, 0, nsrv
    hdr[H_CNT], hdr[H_RING], hdr[H_MASK], hdr[H_NUNIT] = lay["cnt"], lay["ring"], mask, len(sch) - nch
    hdr[H_NG], hdr[H_GI], hdr[H_RM], hdr[H_RI], hdr[H_DC] = NG, GI, RM, RI, int(bool(dc))
    hdr[H_WARM] = warm
    hdr[H_U] = lay.get("u", 0)
    hdr[H_SIDE] = lay.get("side", 0)
    hdr[H_CPF] = lay.get("cpf", 0)
    if src_ is not None:
        assert H_POFF + sm + 1 <= H_DDS and H_DDP + nch <= HDR_W, "cp1 CPD: header room"
        dep = [-1] * nch
        for j, s_ in enumerate(src_):
            if s_ != j:
                dep[s_] = j
        for j in range(nch):
            hdr[H_DDS + j] = src_[j]
            hdr[H_DDP + j] = dep[j]
    for i, v in enumerate(poff):
        hdr[H_POFF + i] = v
    srv_chunks = [sum(n for _, _, n in x) for x in srv]
    nr = len(served(mask))
    rings_used = nch * (nr if ring == "inst" else 1)
    return dict(soff=soff, schain=sch, spt0=st0, sptn=stn, ssrc=ssr, sdst=sds, hdr=hdr, poff=poff, servers=srv, nch=nch, nsrv=nsrv,
                ring=ring, D=slots, NG=NG, GI=GI, RM=RM, RI=RI, groups=max(1, min(int(groups), nch, nsrv)), dc=bool(dc), mask=mask,
                chunks=chunks, layout=lay, bases=dump_bases(chunks, lay["K"]), srv_chunks=srv_chunks, served_chunks=sum(srv_chunks),
                total_chunks=sum(chunks), f=sum(srv_chunks) / max(1, sum(chunks)), ring_bytes_used=rings_used * slots * WS_REC,
                wr=slots, mode="compute", warm=warm, srv_used=ncap, ramp=ramp, dedup=src_,
                dd_pairs=sum(1 for j, s_ in enumerate(src_) if s_ != j) if src_ is not None else 0,
                uz=(lay["u"] + nch * NST * slots * U_BYTES, slots * U_BYTES) if (src_ is not None and rah) else None,
                cpf=(lay["cpf"], nch) if cpf else None)


def footprint_mb(nch, mask, ring, slots):
    nr = len(served(mask))
    return nch * (nr if ring == "inst" else 1) * slots * WS_REC / 1e6


def emulate(P):
    """$0 dataflow emulation of the kernel's v2 address arithmetic on a plan (mirrors the pk32 kernel text; DESIGN.md §2.4).
    Server side = the dumper's formulas (rid = 5 cta + i GI, n, slot = n mod D from (cta, chunk)); chain side = the ra warp's formulas
    per record j (rid = 5 cta + inst GI, n = j RM + inst RI, slot = n mod D).  Checks: every
    served chunk produced once and consumed once, producer / consumer rid, n, slot, ready value, cons target, ring and counter address
    agree, per slot the records follow n, n + D, n + 2D, ... (one writer per slot at a time), rings / counters inside their areas and
    disjoint across chains, DC: the chain's DUMP address == the DUMP writer's (piece j, chunk c), no unserved chunk produced."""
    if P.get("dedup") is not None:
        return emulate_dd(P)
    err = []
    lay, nch, mask, hdr = P["layout"], P["nch"], P["mask"], P["hdr"]
    Dd, GI, RM, RI = hdr[H_WR], hdr[H_GI], hdr[H_RM], hdr[H_RI]
    W = hdr[H_WARM]
    prod, cons = {}, {}
    ring_hi = lay["ring"] + nch * NST * WR_MAX * WS_REC
    for s in range(nch, nch + P["nsrv"]):
        k0, k1 = hdr[H_POFF + s], hdr[H_POFF + s + 1]
        pos = 0
        for pc in range(k0, k1):
            n_ = (P["sptn"][pc] + C - 1) // C
            j = P["sdst"][pc]
            c0 = P["spt0"][pc] // C
            for ci in range(n_):
                c = c0 + ci
                rec, i = c // NST, c - (c // NST) * NST
                if not (mask >> i) & 1:
                    err.append(f"server {s} position {pos}: chunk {c} of cta {j} is not served")
                rid = j * NST + i * GI
                if rec < W:
                    err.append(f"server {s}: chunk {c} of cta {j} is in a warm window")
                n = (rec - W) * RM + i * RI
                slot = n % Dd
                ra = hdr[H_RING] + (rid * Dd + slot) * WS_REC
                ca = hdr[H_CNT] + rid * CNTB
                if (j, c) in prod:
                    err.append(f"(cta {j}, chunk {c}) produced twice")
                prod[(j, c)] = (rid, n, slot, ra, ca, n + 1, n - Dd + 1, s, pos)
                pos += 1
    slot_seq = {}
    for j in range(nch):
        nchunks = P["chunks"][j]
        for i in served(mask):
            rid = j * NST + i * GI
            for r in range(W, (nchunks - i + NST - 1) // NST):
                c = i + NST * r
                n = (r - W) * RM + i * RI                 # the ring warp re-reads the header and divides every record (DESIGN §4.1)
                slot = n % Dd
                ra = hdr[H_RING] + (rid * Dd + slot) * WS_REC
                ca = hdr[H_CNT] + rid * CNTB
                cons[(j, c)] = (rid, n, slot, ra, ca, n + 1)
                slot_seq.setdefault((rid, slot), []).append(n)
                da = WS_HDR + (P["bases"][j] + c) * WS_REC
                if P.get("dc") and not (WS_HDR + lay["K"] * WS_REC <= da < WS_HDR + (lay["K"] + sum(P["chunks"])) * WS_REC):
                    err.append(f"DC: DUMP record of (cta {j}, chunk {c}) outside the DUMP area")
    if set(prod) != set(cons):
        miss = sorted(set(cons) - set(prod))[:5]
        extra = sorted(set(prod) - set(cons))[:5]
        err.append(f"produced != consumed: missing {miss}, extra {extra}")
    for key in set(prod) & set(cons):
        p, q = prod[key], cons[key]
        if p[:6] != q:
            err.append(f"{key}: producer (rid, n, slot, ring, counter, ready) {p[:6]} != consumer {q}")
    for (rid, slot), ns in slot_seq.items():
        ns = sorted(ns)
        if any(b - a != Dd for a, b in zip(ns, ns[1:])):
            err.append(f"ring {rid} slot {slot}: records {ns[:6]} do not step by D = {Dd}")
    if prod:
        if min(v[3] for v in prod.values()) < lay["ring"] or max(v[3] for v in prod.values()) + WS_REC > ring_hi:
            err.append("ring record outside the ring area")
        if max(v[4] for v in prod.values()) + CNTB > lay["ring"]:
            err.append("counters overlap the ring")
        rid_cta = {}
        for (j, c), v in prod.items():
            rid_cta.setdefault(v[0], set()).add(j)
        if any(len(x) > 1 for x in rid_cta.values()):
            err.append("a ring shared by two chain CTAs")
    if lay["ring_end"] > WS_HDR + lay["K"] * WS_REC:
        err.append("ring overlaps the DUMP area")
    if Dd > D_MAX:
        err.append(f"D {Dd} > {D_MAX} counter entries")
    per_srv = {}
    for v in prod.values():
        per_srv[v[7]] = per_srv.get(v[7], 0) + 1
    return dict(ok=not err, errors=err[:20], produced=len(prod), rings=len({v[0] for v in prod.values()}),
                srv_min=min(per_srv.values(), default=0), srv_max=max(per_srv.values(), default=0))



def check_dedup(src, chunks, nch):
    """cp1 CPD: validate src (len nch; a source is its own source; at most ONE dependent per source; twins have equal chunk counts)"""
    src = [int(x) for x in src]
    if len(src) != nch:
        raise ValueError(f"cp1 CPD: src has {len(src)} entries for {nch} chains")
    dep = {}
    for j, s in enumerate(src):
        if not 0 <= s < nch or src[s] != s:
            raise ValueError(f"cp1 CPD: chain {j} -> {s} is not a source")
        if s != j:
            if s in dep:
                raise ValueError(f"cp1 CPD: source {s} has two dependents ({dep[s]}, {j})")
            if chunks[j] != chunks[s]:
                raise ValueError(f"cp1 CPD: chain {j} ({chunks[j]} chunks) != its source {s} ({chunks[s]})")
            dep[s] = j
    return src


def emulate_dd(P):
    """cp1 CPD form of emulate(): server side = the dumper's formulas on SOURCE chains (rid = 5 j + i GI, n, slot, record address, own
    counter block, the dependent's counter block from H_DDP); chain side = the ring warp's formulas (record address from _cp_rid = the
    source's ring, u address from _cp_urid = the zero ring for a dependent, poll / release on the chain's own counter block).  Checks: every
    served chunk of every SOURCE produced exactly once, every chain's served chunk consumed from the right (ring, n, slot, address), the
    producer releases ready exactly on the consumers' counter blocks and waits exactly their cons words, header tables agree with the plan,
    slots step by D, no unit of a dependent chain is produced, a dependent's u tile is the zero ring (never a producer's U slot), rings /
    counters / U inside their areas."""
    err = []
    lay, nch, mask, hdr = P["layout"], P["nch"], P["mask"], P["hdr"]
    Dd, GI, RM, RI, W = hdr[H_WR], hdr[H_GI], hdr[H_RM], hdr[H_RI], hdr[H_WARM]
    src = P["dedup"]
    for j in range(nch):
        if hdr[H_DDS + j] != src[j]:
            err.append(f"header src[{j}] {hdr[H_DDS + j]} != plan {src[j]}")
        dep = [x for x in range(nch) if src[x] == j and x != j]
        if hdr[H_DDP + j] != (dep[0] if dep else -1):
            err.append(f"header dep[{j}] {hdr[H_DDP + j]} != {dep}")
    ring_hi = lay["ring"] + nch * NST * WR_MAX * WS_REC
    has_u = "u" in lay                                   # ra0: the k8 (RA-off) v2 ring has no U ring
    u_lo, u_hi = (lay["u"], lay["total"]) if has_u else (0, 0)
    prod, uprod = {}, set()
    for s in range(nch, nch + P["nsrv"]):
        k0, k1 = hdr[H_POFF + s], hdr[H_POFF + s + 1]
        for pc in range(k0, k1):
            n_ = (P["sptn"][pc] + C - 1) // C
            j = P["sdst"][pc]
            c0 = P["spt0"][pc] // C
            if src[j] != j:
                err.append(f"server {s}: a unit of dependent chain {j}")
            for ci in range(n_):
                c = c0 + ci
                rec, i = c // NST, c % NST
                if not (mask >> i) & 1 or rec < W:
                    err.append(f"server {s}: chunk {c} of cta {j} not served / warm")
                rid = j * NST + i * GI
                n = (rec - W) * RM + i * RI
                slot = n % Dd
                p_ = hdr[H_DDP + j]
                cnts = [hdr[H_CNT] + rid * CNTB] + ([hdr[H_CNT] + (p_ * NST + i * GI) * CNTB] if p_ >= 0 else [])
                if (j, c) in prod:
                    err.append(f"(cta {j}, chunk {c}) produced twice")
                ua = hdr[H_U] + (rid * Dd + slot) * U_BYTES
                uprod.add(ua)
                prod[(j, c)] = dict(rid=rid, n=n, slot=slot, ra=hdr[H_RING] + (rid * Dd + slot) * WS_REC, ua=ua, cnts=cnts, s=s)
    cons = {}
    slot_seq = {}
    zero_lo = hdr[H_U] + nch * NST * Dd * U_BYTES
    for j in range(nch):
        for i in served(mask):
            rid_own = j * NST + i * GI
            rid_dat = rid_own + (src[j] - j) * NST            # the kernel's _cp_rid
            rid_u = nch * NST if src[j] != j else rid_own      # the kernel's _cp_urid
            for r in range(W, (P["chunks"][j] - i + NST - 1) // NST):
                c = i + NST * r
                n = (r - W) * RM + i * RI
                slot = n % Dd
                ua = hdr[H_U] + (rid_u * Dd + slot) * U_BYTES
                cons.setdefault((src[j], c), []).append(dict(j=j, rid=rid_dat, n=n, slot=slot, ra=hdr[H_RING] + (rid_dat * Dd + slot) * WS_REC,
                                                             cnt=hdr[H_CNT] + rid_own * CNTB, ua=ua, dep=src[j] != j))
                if src[j] == j:
                    slot_seq.setdefault((rid_dat, slot), []).append(n)
                if has_u and src[j] != j and not (zero_lo <= ua < zero_lo + Dd * U_BYTES):
                    err.append(f"dependent {j} chunk {c}: u address {ua} outside the zero ring")
                if has_u and (ua + U_BYTES > u_hi or ua < u_lo):
                    err.append(f"chain {j} chunk {c}: u address outside the U area")
    if set(prod) != set(cons):
        err.append(f"produced != consumed: missing {sorted(set(cons) - set(prod))[:5]}, extra {sorted(set(prod) - set(cons))[:5]}")
    for key in set(prod) & set(cons):
        p, qs = prod[key], cons[key]
        for q in qs:
            if (p["rid"], p["n"], p["slot"], p["ra"]) != (q["rid"], q["n"], q["slot"], q["ra"]):
                err.append(f"{key}: producer {p} != consumer {q}")
            if has_u and not q["dep"] and q["ua"] != p["ua"]:
                err.append(f"{key}: source u address {q['ua']} != producer's {p['ua']}")
        if sorted(p["cnts"]) != sorted(q["cnt"] for q in qs):
            err.append(f"{key}: producer counter blocks {p['cnts']} != consumers' {[q['cnt'] for q in qs]}")
    if has_u and any(zero_lo <= a < zero_lo + Dd * U_BYTES for a in uprod):
        err.append("a producer writes the zero ring")
    for (rid, slot), ns in slot_seq.items():
        ns = sorted(ns)
        if any(b - a != Dd for a, b in zip(ns, ns[1:])):
            err.append(f"ring {rid} slot {slot}: records {ns[:6]} do not step by D = {Dd}")
    if prod:
        if min(v["ra"] for v in prod.values()) < lay["ring"] or max(v["ra"] for v in prod.values()) + WS_REC > ring_hi:
            err.append("ring record outside the ring area")
        if max(max(v["cnts"]) for v in prod.values()) + CNTB > lay["ring"]:
            err.append("counters overlap the ring")
    if Dd > D_MAX:
        err.append(f"D {Dd} > {D_MAX} counter entries")
    per_srv = {}
    for v in prod.values():
        per_srv[v["s"]] = per_srv.get(v["s"], 0) + 1
    return dict(ok=not err, errors=err[:20], produced=len(prod), consumed=sum(len(x) for x in cons.values()),
                rings=len({v["rid"] for v in prod.values()}), srv_min=min(per_srv.values(), default=0),
                srv_max=max(per_srv.values(), default=0), zero_ring=(zero_lo, zero_lo + Dd * U_BYTES))


def cp_src(chain_ids, cu, H):
    """cp1 CPD: src[j] per chain CTA j of a CP call (2N - 1 sequences [main 0..N-1 | transfer 1..N-1]; chain id = seq * H + head): a
    transfer chain (seq s >= N) reads the records of main piece s - N + 1, same head; every other chain is its own source"""
    nseq = len(cu) - 1
    if nseq < 3 or nseq % 2 == 0:
        raise ValueError(f"cp1 CPD: a CP call has 2N - 1 >= 3 sequences (got {nseq})")
    N = (nseq + 1) // 2
    pos = {c: j for j, c in enumerate(chain_ids)}
    out = []
    for j, c in enumerate(chain_ids):
        s, h = c // H, c % H
        out.append(pos[(s - N + 1) * H + h] if s >= N else j)
    return out


def cp_src_ph(chain_ids, H, HN):
    """U2 PH + CPD: src[j] per chain CTA j of a PH-map call (one or more sequences; chain id = seq * H + kernel head, H = 2 HN kernel heads
    [mains | transfers]): a transfer chain (head >= HN) reads the records of its main (head - HN, same sequence); every other chain is its
    own source"""
    assert H == 2 * HN, (H, HN)
    pos = {c: j for j, c in enumerate(chain_ids)}
    out = []
    for j, c in enumerate(chain_ids):
        s, h = c // H, c % H
        out.append(pos[s * H + h - HN] if h >= HN else j)
    return out


# ------------------------------------------------------------------------------------------------------------------------ pkh PKH
# PKH (packed hybrid, P32_ bit 6 on persistent_cph's WS x-arms; ksc/plan/mixed/PKH_CENSUS.md, PKH_DESIGN.md): m chain CTAs each run
# several WHOLE chains back to back (k8's LPT over cost = chunks + PIECE_OVERHEAD, pieces in LPT assignment order), the other sm - m CTAs
# are servers.  A chain CTA's position P = its CTA-cumulative chunk index (k8's stage stream: instance = P mod 5).  The warm window is
# PER CTA (positions P < 5 warm of a served instance are prepped in-SM, whatever piece they fall in); every other served position comes
# from ring (cta, instance) as record rec = P div 5 (n = (rec - warm) RM + i RI, slot = n mod D: build()'s formulas on P).  Server units
# are build()'s window-major runs over the CTA streams, cut at piece boundaries (a unit is one chain's contiguous chunk range); a unit
# carries ssrc = P0 (its first chunk's CTA position: the kernel dumper's c) and spt0 = the chain-local token offset (the prep's input).
# Header word H_PKN + j = CTA j's total chunks (the ring loop's record bound).  No DC / DUMP / DEDUP / groups.
# pkh4 PKH-RAH (stage 2, rah=True): the RAH arm (rahWTME: RA chain, servers build u / w): + the U ring (layout(m, rah=True), header H_U;
# u of record slot (rid, slot) at H_U + (rid D + slot) U_BYTES, rid = the CTA's ring id as above).  The chain loader's in-SM test is
# per CTA (kernel _rah_insm_pk: chunk t of piece kx is in-SM iff kx == 0 and t < 5 J0), so every chain CTA's FIRST piece (its largest
# chain under LPT) must hold >= 5 J0 chunks: build_packed refuses otherwise (first_min), and only mask 31 (every instance served).
H_PKN = 256                  # pkh PKH: header words H_PKN + j (j < m) = total chunks of chain CTA j
PIECE_OVERHEAD = 3           # = persistent*/forward.PIECE_OVERHEAD (LPT cost of a piece = chunks + 3)
PKH_MAX_PIECES = HDR_OFF // 8   # the int64 DUMP base table below the header: one word per chain piece (forward w64[:npc])
MAP32_ORDER = (0, 1, 2, 0, 3)   # kernel HY_MAP32 0x30210: stage s -> dumper warp (MAP); the deadlock model's per-warp order


def lpt(costs, nslots):
    """== persistent*/forward._lpt: longest-processing-time packing of whole chains -> (slots: chain indices in assignment order, loads)"""
    import heapq
    heap = [(0, slot) for slot in range(nslots)]
    heapq.heapify(heap)
    slots = [[] for _ in range(nslots)]
    loads = [0] * nslots
    for chain in sorted(range(len(costs)), key=lambda c: (-costs[c], c)):
        load, slot = heapq.heappop(heap)
        slots[slot].append(chain)
        loads[slot] = load + costs[chain]
        heapq.heappush(heap, (loads[slot], slot))
    return slots, loads


def pkh_span(chunks, m):
    """LPT makespan (chunks + PIECE_OVERHEAD per piece) of whole chains on min(m, len(chunks)) CTAs, and the per-CTA loads"""
    m = max(1, min(int(m), len(chunks)))
    _, loads = lpt([n + PIECE_OVERHEAD for n in chunks], m)
    return max(loads), loads


def pkh_first_min(chunks, m):
    """build_packed's first_min without building: the smallest first piece over the chain CTAs = the m-th largest chain (LPT gives each
    of the m largest chains its own empty CTA first); pkh4 PKH-RAH routes only when it is >= 5 J0 (forward, batch.pkh_ra_guard)"""
    m = max(1, min(int(m), len(chunks)))
    return sorted(chunks, reverse=True)[m - 1]


def build_packed(chain_ids, chain_tok, sm, mask, m, ring="inst", slots=2, warm=1, ramp=0, min_srv=MIN_SRV, rah=False):
    """host plan of one PKH launch: min(m, chains) chain CTAs, each a list of whole chains (LPT), then sm - m servers.  chain_ids: kernel
    chain ids (seq * H + head), chain_tok: tokens per chain (whole 32-token chunks).  Same dict as build() (mode 'pkh'; chunks = the CTAs'
    total chunks) + pieces [(cta, chain index, CTA base position, chunks)], cta_total, loads, makespan, npc (chain pieces), first_min.
    rah (pkh4 PKH-RAH): + the U ring (layout rah, header H_U); ValueError unless mask 31 and first_min >= 5 warm (the loader's in-SM test)."""
    nchain = len(chain_ids)
    assert nchain >= 1 and len(chain_tok) == nchain
    assert all(t % C == 0 and t > 0 for t in chain_tok), "PKH: whole 32-token chunks, no empty chain"
    assert 0 < mask < (1 << NST), mask
    warm, ramp = int(warm), int(ramp)
    assert 1 <= warm <= 7, "PKH: on the WS hybrid (1 <= J0 <= 7: the per-CTA warm window)"
    assert 0 <= ramp <= 8, ramp
    NG, GI, RM, RI = ring_params(ring, mask, slots)
    m = min(int(m), nchain)
    assert m >= 1, m
    nsrv = sm - m
    if nsrv < max(1, min_srv):
        raise ValueError(f"PKH: {m} chain CTAs leave {nsrv} server SMs (< {min_srv})")
    if H_POFF + sm + 1 > H_PKN or H_PKN + m > H_DDS:
        raise ValueError("PKH: header room (POFF < H_PKN, H_PKN + m <= H_DDS)")
    if nchain > PKH_MAX_PIECES:
        raise ValueError(f"PKH: {nchain} chain pieces > {PKH_MAX_PIECES} (the DUMP base table below the header)")
    chunks = [t // C for t in chain_tok]
    cslots, loads = lpt([n + PIECE_OVERHEAD for n in chunks], m)
    first_min = min(chunks[sl[0]] for sl in cslots)
    assert first_min == pkh_first_min(chunks, m)
    if rah and mask != (1 << NST) - 1:
        raise ValueError(f"PKH-RAH: mask 31 only (got {mask})")
    if rah and first_min < NST * warm:
        raise ValueError(f"PKH-RAH: a chain CTA's first piece has {first_min} chunks < 5 J0 = {NST * warm} (loader in-SM test kx == 0)")
    pieces, cta_total, piece_at = [], [], {}
    for j, sl in enumerate(cslots):
        P = 0
        for c in sl:
            pieces.append((j, c, P, chunks[c]))
            for p in range(P, P + chunks[c]):
                piece_at[(j, p)] = (c, P)
            P += chunks[c]
        cta_total.append(P)
    # window-major runs over the CTA streams (build()'s unit order), cut at piece boundaries
    units_ = []
    for (j, P0, n) in units(cta_total, mask, None, warm, ramp):
        cur = None
        for p in range(P0, P0 + n):
            c, b = piece_at[(j, p)]
            if cur is not None and cur[3] == c:
                cur[2] += 1
            else:
                if cur is not None:
                    units_.append(tuple(cur))
                cur = [j, p, 1, c, p - b]
        units_.append(tuple(cur))
    srv = [[] for _ in range(nsrv)]
    for u, x in enumerate(units_):
        srv[u % nsrv].append(x)                       # d31's static round-robin (groups 1)
    soff, sch, st0, stn, ssr, sds = [0], [], [], [], [], []
    for j in range(sm):
        if j < m:
            for c in cslots[j]:
                sch.append(chain_ids[c])
                st0.append(0)
                stn.append(chain_tok[c])
                ssr.append(-1)
                sds.append(-1)
        soff.append(len(sch))
    npc = len(sch)
    poff = [0] * (sm + 1)
    for s in range(m + 1):
        poff[s] = npc
    for k in range(nsrv):
        poff[m + k] = len(sch)
        for (j, P0, n, c, c0) in srv[k]:
            sch.append(chain_ids[c])
            st0.append(c0 * C)                        # chain-local token offset: the server prep's input rows
            stn.append(n * C)
            ssr.append(P0)                            # pkh: the consumer CTA's position of the unit's first chunk (the dumper's c)
            sds.append(j)
        poff[m + k + 1] = len(sch)
    lay = layout(m, 0, rah=bool(rah))
    hdr = [0] * HDR_W
    hdr[H_MAGIC], hdr[H_NCH], hdr[H_WR], hdr[H_MODE], hdr[H_NSRV] = MAGIC, m, slots, 0, nsrv
    hdr[H_U] = lay.get("u", 0)                        # pkh4 PKH-RAH: the U ring (0 without RAH, as build())
    hdr[H_CNT], hdr[H_RING], hdr[H_MASK], hdr[H_NUNIT] = lay["cnt"], lay["ring"], mask, len(sch) - npc
    hdr[H_NG], hdr[H_GI], hdr[H_RM], hdr[H_RI], hdr[H_DC] = NG, GI, RM, RI, 0
    hdr[H_WARM] = warm
    for i, v in enumerate(poff):
        hdr[H_POFF + i] = v
    for j in range(m):
        hdr[H_PKN + j] = cta_total[j]
    srv_chunks = [sum(x[2] for x in s) for s in srv]
    nr = len(served(mask))
    return dict(soff=soff, schain=sch, spt0=st0, sptn=stn, ssrc=ssr, sdst=sds, hdr=hdr, poff=poff, servers=srv, nch=m, nsrv=nsrv,
                ring=ring, D=slots, NG=NG, GI=GI, RM=RM, RI=RI, groups=1, dc=False, mask=mask, chunks=list(cta_total), layout=lay,
                bases=dump_bases(chunks, lay["K"]), srv_chunks=srv_chunks, served_chunks=sum(srv_chunks), total_chunks=sum(chunks),
                f=sum(srv_chunks) / max(1, sum(chunks)), ring_bytes_used=m * (nr if ring == "inst" else 1) * slots * WS_REC, wr=slots,
                mode="pkh", warm=warm, ramp=ramp, dedup=None, m=m, pieces=pieces, cta_total=cta_total, loads=loads,
                makespan=max(loads), npc=npc, units=units_, chain_chunks=chunks, chain_ids=list(chain_ids),
                ppc=(min(len(x) for x in cslots), max(len(x) for x in cslots)), first_min=first_min, rah=bool(rah))


def _pkh_fused(tot_pieces, inst, cap):
    """the kernel's fused prep loop on one chain CTA for one instance (pkh form): per piece t_full = chunks, t = min(t_full,
    max(cap - pos, 0)), li0 = (inst - ph0) mod 5, n_iters = ceil((t - li0) / 5), ph0 += t_full, pos += t_full -> CTA positions prepped"""
    out, ph0, pos = [], 0, 0
    for b, n in tot_pieces:
        t = min(n, max(cap - pos, 0))
        li0 = (inst - ph0) % NST
        nit = max(0, (t - li0 + NST - 1) // NST)
        out += [b + li0 + NST * it for it in range(nit)]
        ph0 = (ph0 + n) % NST
        pos += n
    return out


def emulate_packed(P, loader="cta"):
    """$0 dataflow emulation of the PKH kernel formulas on a build_packed plan (mirrors persistent_cph/kernel.py under PKH32):
      server dumper  c = ssrc[u] + ci (CTA position), rec = c div 5, i = c mod 5, rid = 5 j + i GI, n = (rec - J0) RM + i RI, slot = n mod D
      server prep    chain schain[u], chain-local chunk spt0[u] / 32 + ci  (must be the chunk the consumer's position c holds)
      chain ring     records r = J0 .. ceil((H_PKN[j] - inst) / 5) - 1 of every served instance, position c = inst + 5 r
      chain fused    per piece: t = min(t_full, max(5 J0 - pos, 0)) for a served instance (no cap otherwise), li0 from the CTA stream
    Checks: every position of every CTA is prepped exactly once (in-SM xor ring), each served position produced once by a unit of the
    right (chain, chain-local chunk), producer / consumer (rid, n, slot, ring address, counter block, ready value) agree, slots step by D,
    a served instance preps exactly min(J0, its records) in-SM (the ring loop's starting parities), no unit crosses a piece, header words,
    ring / counter areas, DUMP base table room.
    pkh4 PKH-RAH (P['rah']): mask 31; every CTA's first piece >= 5 J0 chunks; the chain loader's in-SM set (kernel _rah_insm_pk: chunk t
    of piece kx with kx == 0 and t < 5 J0 -> the v TMA to VRAW / U2ACC and the VFREE / QKC waits) == the fused prep loop's in-SM CTA
    positions (the prep builds u / w there) on every CTA; header H_U == the layout's U ring; every produced / consumed u tile
    H_U + (rid D + slot) U_BYTES inside the U ring.  loader='piece' emulates the stage-1 piece-local test (t < 5 J0 in every piece;
    the negative control: it must disagree on a multi-piece CTA)."""
    err = []
    lay, m, mask, hdr = P["layout"], P["nch"], P["mask"], P["hdr"]
    Dd, GI, RM, RI, W = hdr[H_WR], hdr[H_GI], hdr[H_RM], hdr[H_RI], hdr[H_WARM]
    sm = m + P["nsrv"]
    if hdr[H_NCH] != m:
        err.append("header NCH != m")
    if P["npc"] > PKH_MAX_PIECES:
        err.append(f"{P['npc']} chain pieces > {PKH_MAX_PIECES}")
    if H_POFF + sm + 1 > H_PKN or H_PKN + m > H_DDS:
        err.append("header words overlap (POFF / PKN / DDS)")
    ring_hi = lay["ring"] + m * NST * WR_MAX * WS_REC
    # the chain CTAs' piece maps from the plan arrays (what the kernel's chain roles read: soff / schain / sptn)
    cid = {c: k for k, c in enumerate(P["chain_ids"])}
    holds, pieces_of = {}, {}
    for j in range(m):
        b = 0
        pieces_of[j] = []
        for k in range(P["soff"][j], P["soff"][j + 1]):
            n = P["sptn"][k] // C
            if P["spt0"][k] != 0 or P["ssrc"][k] != -1 or P["sdst"][k] != -1:
                err.append(f"chain piece {k}: not a whole chain (spt0 / ssrc / sdst)")
            for p in range(b, b + n):
                holds[(j, p)] = (P["schain"][k], p - b)
            pieces_of[j].append((b, n))
            b += n
        if hdr[H_PKN + j] != b:
            err.append(f"header PKN[{j}] {hdr[H_PKN + j]} != CTA total {b}")
    for s in range(m, sm):
        if P["soff"][s] != P["soff"][s + 1]:
            err.append(f"server CTA {s} has chain pieces")
    # server side
    prod = {}
    for s in range(m, sm):
        k0, k1 = hdr[H_POFF + s], hdr[H_POFF + s + 1]
        for u in range(k0, k1):
            n_ = (P["sptn"][u] + C - 1) // C
            j, P0, ch, c0 = P["sdst"][u], P["ssrc"][u], P["schain"][u], P["spt0"][u] // C
            if not 0 <= j < m or P0 < 0:
                err.append(f"unit {u}: consumer {j} / P0 {P0}")
                continue
            if P["spt0"][u] % C or P["sptn"][u] % C or n_ < 1:
                err.append(f"unit {u}: not whole chunks")
            for ci in range(n_):
                c = P0 + ci
                if holds.get((j, c)) != (ch, c0 + ci):
                    err.append(f"unit {u}: position {c} of CTA {j} holds {holds.get((j, c))}, the unit preps ({ch}, {c0 + ci}) "
                               f"(crosses a piece or wrong chain)")
                rec, i = c // NST, c % NST
                if not (mask >> i) & 1 or rec < W:
                    err.append(f"unit {u}: position {c} of CTA {j} is not served / in the warm window")
                rid = j * NST + i * GI
                n = (rec - W) * RM + i * RI
                slot = n % Dd
                if (j, c) in prod:
                    err.append(f"(cta {j}, position {c}) produced twice")
                prod[(j, c)] = (rid, n, slot, hdr[H_RING] + (rid * Dd + slot) * WS_REC, hdr[H_CNT] + rid * CNTB, n + 1)
    # chain side: ring records + fused-loop in-SM positions
    cons, insm, slot_seq = {}, {}, {}
    for j in range(m):
        tot = hdr[H_PKN + j]
        for i in range(NST):
            sv = (mask >> i) & 1
            fused = _pkh_fused(pieces_of[j], i, NST * W if sv else 1 << 30)
            for c in fused:
                if c % NST != i:
                    err.append(f"cta {j} inst {i}: fused position {c} of another instance")
                insm[(j, c)] = insm.get((j, c), 0) + 1
            if not sv:
                continue
            nrec = (tot - i + NST - 1) // NST
            if len(fused) != min(W, nrec):
                err.append(f"cta {j} inst {i}: {len(fused)} in-SM records != min(J0 {W}, {nrec}) (ring loop parities)")
            rid = j * NST + i * GI
            for r in range(W, nrec):
                c = i + NST * r
                n = (r - W) * RM + i * RI
                slot = n % Dd
                cons[(j, c)] = (rid, n, slot, hdr[H_RING] + (rid * Dd + slot) * WS_REC, hdr[H_CNT] + rid * CNTB, n + 1)
                slot_seq.setdefault((rid, slot), []).append(n)
    for (j, c), v in insm.items():
        if v != 1 or (j, c) in cons:
            err.append(f"(cta {j}, position {c}) prepped {v} x in-SM{' and from the ring' if (j, c) in cons else ''}")
    every = set(holds)
    if set(insm) | set(cons) != every:
        miss = sorted(every - set(insm) - set(cons))[:5]
        err.append(f"positions never prepped: {miss}")
    if set(prod) != set(cons):
        err.append(f"produced != consumed: missing {sorted(set(cons) - set(prod))[:5]}, extra {sorted(set(prod) - set(cons))[:5]}")
    for key in set(prod) & set(cons):
        if prod[key] != cons[key]:
            err.append(f"{key}: producer {prod[key]} != consumer {cons[key]}")
    for (rid, slot), ns in slot_seq.items():
        ns = sorted(ns)
        if any(b - a != Dd for a, b in zip(ns, ns[1:])):
            err.append(f"ring {rid} slot {slot}: records {ns[:6]} do not step by D = {Dd}")
    if prod:
        if min(v[3] for v in prod.values()) < lay["ring"] or max(v[3] for v in prod.values()) + WS_REC > ring_hi:
            err.append("ring record outside the ring area")
        if max(v[4] for v in prod.values()) + CNTB > lay["ring"]:
            err.append("counters overlap the ring")
        rid_cta = {}
        for (j, c), v in prod.items():
            rid_cta.setdefault(v[0], set()).add(j)
        if any(len(x) > 1 for x in rid_cta.values()):
            err.append("a ring shared by two chain CTAs")
    if max((v[1] for v in cons.values()), default=0) < 0:
        err.append("negative served index")
    if P.get("rah"):
        # pkh4 PKH-RAH: the RAH loader / fused-prep agreement and the U ring
        if mask != (1 << NST) - 1:
            err.append(f"RAH: mask {mask} != 31")
        if "u" not in lay or hdr[H_U] != lay["u"]:
            err.append(f"RAH: header H_U {hdr[H_U]} != the layout's U ring {lay.get('u')}")
        fz_of = {}
        for (j, c) in insm:
            fz_of.setdefault(j, set()).add(c)
        for j in range(m):
            pcs = pieces_of[j]
            if pcs[0][1] < NST * W:
                err.append(f"RAH: cta {j} first piece {pcs[0][1]} chunks < 5 J0 {NST * W}")
            if loader == "piece":
                ldr = {b + t for (b, n) in pcs for t in range(min(n, NST * W))}
            else:
                ldr = {pcs[0][0] + t for t in range(min(pcs[0][1], NST * W))}
            if ldr != fz_of.get(j, set()):
                err.append(f"RAH: cta {j} loader in-SM {sorted(ldr)[:8]} != fused in-SM {sorted(fz_of.get(j, set()))[:8]}")
        u_lo, u_hi = lay.get("u", 0), lay["total"]
        for key, v in list(prod.items()) + list(cons.items()):
            ua = hdr[H_U] + (v[0] * Dd + v[2]) * U_BYTES
            if ua < u_lo or ua + U_BYTES > u_hi:
                err.append(f"RAH: {key} u tile {ua} outside the U ring [{u_lo}, {u_hi})")
                break
    if Dd > D_MAX or Dd > WR_MAX:
        err.append(f"D {Dd} > {min(D_MAX, WR_MAX)}")
    per_srv = {}
    for s in range(m, sm):
        per_srv[s] = sum(P["sptn"][u] // C for u in range(hdr[H_POFF + s], hdr[H_POFF + s + 1]))
    return dict(ok=not err, errors=err[:20], produced=len(prod), consumed=len(cons), insm=len(insm), positions=len(every),
                srv_min=min(per_srv.values(), default=0), srv_max=max(per_srv.values(), default=0))


def acyclic_packed(P, reverse_servers=False):
    """deadlock check of a PKH plan: the event graph is a DAG (Kahn).  Every wait is a monotone conjunction of earlier events and all
    sm CTAs are co-resident (grid = SM count, one CTA per SM), so acyclic <=> no reachable deadlock under any timing.
      server s, its position p (units in order), stage p mod 5, dumper warp MAP32_ORDER[p mod 5]:
        prep(p)  <- dump(p - 5)                                  (RFREE / SFREE from the dumper)
        dump(p)  <- prep(p); the consumer's load of record n - D of the same ring (EA: cons[slot] >= n - D + 1);
                    the previous position of the same dumper warp
      chain CTA j, position c (CTA-cumulative):
        load(c)  <- proc(c - 5) (stage free); a served ring position also <- dump(its server position)
        proc(c)  <- load(c), proc(c - 1)
    reverse_servers: the negative control (each server walks its units backwards -> a cycle)."""
    hdr, m = P["hdr"], P["nch"]
    Dd, GI, RM, RI, W, mask = hdr[H_WR], hdr[H_GI], hdr[H_RM], hdr[H_RI], hdr[H_WARM], P["mask"]
    sm = m + P["nsrv"]
    deps, who, pos_of = {}, {}, {}
    for j in range(m):
        for i in range(NST):
            if (mask >> i) & 1:
                for r in range(W, (hdr[H_PKN + j] - i + NST - 1) // NST):
                    pos_of[(j * NST + i * GI, (r - W) * RM + i * RI)] = (j, i + NST * r)
    for s in range(m, sm):
        us = list(range(hdr[H_POFF + s], hdr[H_POFF + s + 1]))
        if reverse_servers:
            us = us[::-1]
        pos = [(P["sdst"][u], P["ssrc"][u] + ci) for u in us for ci in range(P["sptn"][u] // C)]
        lastw = {}
        for p, (j, c) in enumerate(pos):
            who[(j, c)] = ("dump", s, p)
            deps[("prep", s, p)] = [("dump", s, p - NST)] if p >= NST else []
            rec, i = c // NST, c % NST
            n = (rec - W) * RM + i * RI
            prv = pos_of.get((j * NST + i * GI, n - Dd))
            w = MAP32_ORDER[p % NST]
            deps[("dump", s, p)] = [("prep", s, p)] + ([("load",) + prv] if prv else []) + \
                ([("dump", s, lastw[w])] if w in lastw else [])
            lastw[w] = p
    for j in range(m):
        for c in range(hdr[H_PKN + j]):
            deps[("load", j, c)] = ([("proc", j, c - NST)] if c >= NST else []) + ([who[(j, c)]] if (j, c) in who else [])
            deps[("proc", j, c)] = [("load", j, c)] + ([("proc", j, c - 1)] if c else [])
    indeg = {n: 0 for n in deps}
    out = {n: [] for n in deps}
    for n, ds in deps.items():
        for d in ds:
            if d not in deps:
                return dict(ok=False, why=f"missing node {d}", nodes=len(deps), done=0)
            indeg[n] += 1
            out[d].append(n)
    q = [n for n, k in indeg.items() if k == 0]
    seen = 0
    while q:
        n = q.pop()
        seen += 1
        for o in out[n]:
            indeg[o] -= 1
            if indeg[o] == 0:
                q.append(o)
    return dict(ok=seen == len(deps), nodes=len(deps), done=seen)

if __name__ == "__main__":
    import sys
    bad = 0
    for nch, mask, ring, D, g in [(64, 15, "inst", 1, 1), (64, 15, "inst", 2, 4), (64, 15, "chain", 6, 1), (72, 7, "inst", 2, 4),
                                  (96, 3, "inst", 2, 1), (96, 3, "chain", 3, 4), (32, 31, "inst", 1, 1), (32, 31, "chain", 4, 2),
                                  (7, 0b10101, "inst", 2, 1), (5, 15, "chain", 2, 2), (64, 15, "chain", 8, 1)]:
        P = build(list(range(nch)), [8192] * nch, 148, mask, ring, D, g, dc=True)
        e = emulate(P)
        bad += not e["ok"]
        print(nch, bin(mask), ring, D, g, "f", round(P["f"], 3), "ok" if e["ok"] else e["errors"][:3], e["srv_min"], e["srv_max"],
              f"{footprint_mb(nch, mask, ring, D):.1f} MB")
    sys.exit(1 if bad else 0)
