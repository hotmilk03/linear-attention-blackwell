# GENERATED copy of exp/_tmp/kf/ksc/dsp16/s4plan_src.py (pk16_fork.py).  Do not edit.
"""dsp16 copy of dsp14/s4plan_src.py (+ the CAP capture area after the audit area); dsp14 copy of dsp12/s4plan_src.py + the AUDIT area (dsp14/DESIGN.md §2).  dsp12 S4 v2 (idle-SM prep servers): pure-python plan + workspace layout (no torch / cutlass).  Copied verbatim into the
generated fork as pk12/s4plan.py by pk12_fork.py; imported by pk12/forward.py, pk12_proto.py, pk12_dataflow.py and
pk12_run.py so that the kernel constants, the host plan and the models share ONE definition.  dsp12/DESIGN.md §1-§2.

Roles (one launch, grid = SM count, one CTA per SM): CTA slot < NCH are chain consumers (one whole chain each, the pk11
replay consumer reading the ring), CTA slot >= NCH are prep servers (the fused prep code + a dumper warp).
Server work unit = one DS-W2 window: chunks [2w, 2w+1] of one chain (the last window of an odd chain has one chunk).  The
base family (no W2) uses the same units: a 2-chunk piece of single-chunk windows carries no coupling at all.
Assignment: the global unit list in (window w, chain) order, unit u -> server u mod N_srv; every server works through its
units in increasing u (window-major), i.e. the production front of every chain advances at the same rate.
Workspace (the kernel's expt tensor, bytes):
  [0, HDR)            int32 header: HDR_MAGIC, NCH, W_r, AUTO, n_chain_ids, N_srv, ..., POFF + i = piece range of CTA i
  [CNT, RING)         per chain id: 256 B; ready[slot] (int32, = c + 1 of the record held by the slot) at +4 slot, consumed
                      (int32, chunks whose loads have landed in the consumer's smem) at +CON
  [RING, ...)         ring records [chain id][slot] of the dsp10 record layout (WS_REC bytes each)
"""

C = 32
NST = 6                      # prep instances = stages (I6)
HDR = 4096
H_MAGIC, H_NCH, H_WR, H_AUTO, H_NID, H_NSRV = 0, 1, 2, 3, 4, 5
H_AUD, H_AMC = 6, 7          # dsp14 AUDIT: 1 = audit area present; max chunks per chain id (always set)
H_CAP = 8                    # dsp16 CAP: 1 = capture area present (after the audit area)
H_POFF = 16                  # words H_POFF .. H_POFF + G: per-CTA piece offsets (G <= 1024)
HDR_W = HDR // 4
MAGIC = 0x5334               # 'S4'
CNT = HDR
CNTB = 256                   # bytes of counters per chain id (ready[<=16] in the first 64 B, consumed at +CON)
CON = 128
MAXID = 1024
RING = CNT + MAXID * CNTB    # 266,240 B (4 KB multiple)
WS_REC = 35456               # dsp10 record stride (A 16 KB | B 12 KB | C 2 KB | D 2 KB | GT 512 | BT 64 | pad | HS 2 KB)
R_GT, N_GT, R_BT, N_BT, R_HS, N_HS = 32768, 512, 33280, 64, 33408, 2048
SB = 32768                   # stage bytes (HALF + VOUT): regions A + B + C + D = one bulk store
RING_CAP = 40 << 20          # ring bytes budget (L2 ~126 MB on B200)
WR_MIN, WR_MAX = 8, 16       # slots per chain: power of two, >= NST + 2 (the consumer publishes consumed NST chunks late)
SLEEP_NS = 64                # nanosleep between polls


def choose_wr(n_ids, cap=RING_CAP, lo=WR_MIN, hi=WR_MAX):
    """largest power of two in [lo, hi] with n_ids x W_r x WS_REC <= cap (lo if none fits)"""
    w = hi
    while w > lo and n_ids * w * WS_REC > cap:
        w //= 2
    return w


def units(chunks):
    """chunks[i] = chunk count of chain id i -> the global unit list [(chain id, first chunk, n chunks)] in (window,
    chain) order"""
    out = []
    nw = max(((n + 1) // 2 for n in chunks), default=0)
    for w in range(nw):
        for ch, n in enumerate(chunks):
            if 2 * w < n:
                out.append((ch, 2 * w, min(2, n - 2 * w)))
    return out


def assign(chunks, n_srv):
    """server -> its units, in increasing global unit index (round-robin)"""
    srv = [[] for _ in range(n_srv)]
    for u, x in enumerate(units(chunks)):
        srv[u % n_srv].append(x)
    return srv


def ring_bytes(n_ids, wr):
    return n_ids * wr * WS_REC


def ws_bytes(n_ids, wr, audit=0, maxc=0, cap=0):
    """[RING, RING + ring) ring; dsp14 AUDIT: then n_ids x maxc records, record (chain, c) at index chain * maxc + c;
    dsp16 CAP: then the capture area, same layout"""
    return RING + ring_bytes(n_ids, wr) + (n_ids * maxc * WS_REC if audit else 0) + (n_ids * maxc * WS_REC if cap else 0)


def audit_offset(n_ids, wr):
    return RING + ring_bytes(n_ids, wr)


def build(chain_ids, chain_tok, n_ids, sm, mode="s4", wr=0, cap_bytes=RING_CAP, audit=0, cap=0):
    """host plan of one S4 launch.
    chain_ids[j], chain_tok[j]: chain id (= seq * H + head) and token count of chain CTA j (whole chains, one per CTA, in
    the persistent planner's order); n_ids = number of chain ids (ring rows); sm = grid (SM count).
    mode 's4': CTAs 0 .. NCH-1 = consumers, NCH .. sm-1 = servers; 'srv' (srv_only): every CTA a server, no consumers,
    consumed waits skipped, ready not published (AUTO = 1).
    Returns dict(soff, schain, spt0, sptn, ssrc, sdst (python lists, the kernel's plan arrays: chain pieces then server
    windows), hdr (int32 words, HDR_W), poff, servers, nch, nsrv, wr, ring_bytes, ws_bytes, ...)."""
    assert mode in ("s4", "srv")
    nch = len(chain_ids)
    assert all(t % C == 0 and t > 0 for t in chain_tok), "S4: full chunks only"
    chunks = [0] * n_ids
    for ch, t in zip(chain_ids, chain_tok):
        assert chunks[ch] == 0, "S4: one piece per chain"
        chunks[ch] = t // C
    ncta = nch if mode == "s4" else 0
    nsrv = sm - ncta
    if nsrv < 1:
        raise ValueError(f"S4: {nch} chains leave no server SM (grid {sm})")
    if n_ids > MAXID or sm + 1 > HDR_W - H_POFF:
        raise ValueError("S4: too many chain ids / CTAs for the header")
    wr = int(wr) or choose_wr(n_ids, cap_bytes)
    assert wr & (wr - 1) == 0 and WR_MIN <= wr <= 64, wr
    srv = assign(chunks, nsrv)
    soff, sch, st0, stn = [0], [], [], []
    for s in range(sm):
        if s < ncta:
            sch.append(chain_ids[s])
            st0.append(0)
            stn.append(chain_tok[s])
        soff.append(len(sch))
    poff = list(soff[:ncta + 1])
    for s in range(nsrv):
        for ch, c0, nc in srv[s]:
            sch.append(ch)
            st0.append(c0 * C)
            stn.append(nc * C)
        poff.append(len(sch))
    hdr = [0] * HDR_W
    hdr[H_MAGIC], hdr[H_NCH], hdr[H_WR], hdr[H_AUTO], hdr[H_NID], hdr[H_NSRV] = MAGIC, ncta, wr, int(mode == "srv"), n_ids, nsrv
    maxc = max(chunks) if chunks else 0
    hdr[H_AUD], hdr[H_AMC] = int(bool(audit)), maxc
    hdr[H_CAP] = int(bool(cap))
    for i, v in enumerate(poff):
        hdr[H_POFF + i] = v
    npc = len(sch)
    return dict(soff=soff, schain=sch, spt0=st0, sptn=stn, ssrc=[-1] * npc, sdst=[-1] * npc, hdr=hdr, poff=poff,
                servers=srv, nch=ncta, nsrv=nsrv, wr=wr, n_ids=n_ids, chunks=chunks, mode=mode,
                ring_bytes=ring_bytes(n_ids, wr), ws_bytes=ws_bytes(n_ids, wr, audit, maxc, cap), audit=int(bool(audit)), maxc=maxc,
                audit_off=audit_offset(n_ids, wr), cap=int(bool(cap)),
                cap_off=audit_offset(n_ids, wr) + (n_ids * maxc * WS_REC if audit else 0),
                srv_chunks=[sum(n for _, _, n in x) for x in srv],
                offload=1.0 if mode == "s4" else None)
