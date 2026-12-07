"""HY lifetime: ownership, release and a safety cap for the generators' hybrid workspaces (forward.HY), host only.

ksc/plan/unify/HY_LIFETIME.md.  forward.HY (kda_b200/persistent/forward.py, kda_b200/persistent_cph/forward.py) caches per generator F:
  shared    HY['bufs'][ckey] = ent: the hybrid plan's i32 tensors + its workspace buffer (15-20 MiB in the churn loop); ckey = ('ent' |
            'ent32' | 'entpkh' | 'ent35', HY key, knob bits, ring options, plan content, cu, ...): one per (arm, shape), shared by every
            call object of that arm and shape; HY['bufs'][bkey] = the buffer itself ('buf', ...: ents of one chain structure share it)
  per plan  HY['ptr'][pkey] (data_ptr of the plan's tensors -> the key a CUDA-graph capture looks up), HY['fast'][fk] (id() of the plan
            tensors; holds them), HY['bufs'][('k8' | 'k8v2' | 'k8pkh', pkey)] (the not-routable fallback; holds them)
A call object holds its k8 plan (the make_plan tuple) but not its ent, and a captured CUDA graph uses the ent's tensors by raw pointer:
HY was their only owner and never dropped anything (one ent per shape, one fast / ptr per call object).  This module adds, without one
byte of forward.py changing (forward.py and kernel.py key every precompiled kernel cache: jit.source_shas, cache_install):
  ownership  every eager F._launch_forward with a plan registers the HY entries it touched under the plan's token -- its `mid` tensor
             (make_plan tuple [8], sched [7]: private to the plan, never held by HY) -- and pins the ents on it (token._kda_hy_keep): the
             plan, and so the call object holding it, keeps its workspaces alive whatever HY drops; a live call's graphs stay valid.
  release    release(F, plan) (kda_b200.release(c) for a call object): HY forgets the plan's per-plan entries and every shared entry that
             no other live, unreleased plan uses.  No memory is freed under the plan: it goes when the plan (the call, its graphs) goes.
  death      a plan freed (weakref on its token): its per-plan entries go at the next registration; its shared entries stay cached (as
             before) but are unreferenced from then on.
  cap        KDA_HY_CACHE (default CAP_DEFAULT; <= 0: unbounded, the pre-HY-lifetime caching), read at install: an LRU over the managed
             shared entries of F; above the cap the least recently used entries that no live plan references are dropped (never a
             referenced one, never one of the current launch).  Entries made before install or by a launch without a plan are pinned
             (neither the cap nor release drops them; arms.reset_row still clears everything).
Mechanics: install(F) swaps HY['ptr' / 'fast' / 'bufs'] for _Track dicts (same contents; they log the keys forward.py touches while a launch
is registered) and wraps F._launch_forward (eager calls only: under CUDA graph capture the original runs untouched, nothing registered).
jit.generator / jit.forks install it on first use."""
import collections
import os
import weakref

CAP_DEFAULT = 16
ENV = "KDA_HY_CACHE"
_K8 = ("k8", "k8v2", "k8pkh")               # per-plan HY['bufs'] entries (the not-routable fallback)
_ENT = ("ent", "ent32", "entpkh", "ent35")  # shared HY['bufs'] entries (one per arm + shape)
_DICTS = ("ptr", "fast", "bufs")


def cap_from_env():
    v = os.environ.get(ENV, "").strip()
    if not v:
        return CAP_DEFAULT
    try:
        return int(v)
    except ValueError:
        raise ValueError(f"{ENV}={v!r}: an integer (<= 0: unbounded)") from None


def _tag(k):
    return k[0] if isinstance(k, tuple) and k and isinstance(k[0], str) else None


class _Track(dict):
    """a HY dict that logs (write?, key) while a launch is being registered (log: a list); forward.py's dict operations are unchanged"""
    __slots__ = ("log",)

    def __init__(self, *a):
        dict.__init__(self, *a)
        self.log = None

    def __setitem__(self, k, v):
        dict.__setitem__(self, k, v)
        if self.log is not None:
            self.log.append((True, k))

    def get(self, k, d=None):
        if self.log is not None:
            self.log.append((False, k))
        return dict.get(self, k, d)


def _tracks(F):
    """HY's ptr / fast / bufs as _Track dicts (re-wrapped if something replaced them since install)"""
    HY, out = F.HY, []
    for n in _DICTS:
        d = HY.get(n)
        if not isinstance(d, _Track):
            d = _Track(d or {})
            HY[n] = d
        out.append(d)
    return out


def _pinned_now(F):
    return {k for k in (F.HY.get("bufs") or {}) if _tag(k) in _ENT}


def life(F):
    """F's registry (None: not installed)"""
    return getattr(getattr(F, "_launch_forward", None), "_hy_life", None)


def install(F):
    """idempotent: track F's HY and wrap F._launch_forward (the registry is returned)"""
    L = life(F)
    if L is not None:
        return L
    import torch
    L = dict(cap=cap_from_env(), own={}, byid={}, users={}, lru=collections.OrderedDict(), pk={}, pinned=_pinned_now(F), dead=[], n=0,
             registered=0, evicted=0, released=0, swept=0, errors=[])
    _tracks(F)
    orig = F._launch_forward

    def _launch_forward(*a, **k):
        if torch.cuda.is_current_stream_capturing():
            return orig(*a, **k)
        sched = k.get("sched")
        tok = sched[7] if isinstance(sched, tuple) and len(sched) > 7 and isinstance(sched[7], torch.Tensor) else None
        ds = _tracks(F)
        logs = ([], [], [])
        for d_, l_ in zip(ds, logs):
            d_.log = l_
        try:
            return orig(*a, **k)
        finally:
            for d_ in ds:
                d_.log = None
            if any(w for lg in logs for w, _ in lg):
                try:
                    _register(F, L, tok, *logs)
                except Exception as ex:  # noqa: BLE001  bookkeeping never fails a launch; stats() reports it
                    if len(L["errors"]) < 16:
                        L["errors"].append(f"{type(ex).__name__}: {ex}"[:300])

    _launch_forward.__wrapped__ = orig
    _launch_forward.__doc__ = orig.__doc__
    _launch_forward._hy_life = L
    F._launch_forward = _launch_forward
    return L


def _owner(L, tok):
    oid = L["byid"].get(id(tok))
    if oid is not None:
        r = L["own"].get(oid)
        if r is not None and r["ref"]() is tok:
            return oid, r
    L["n"] += 1
    oid = L["n"]
    dead = L["dead"]
    r = dict(ref=weakref.ref(tok, lambda _w, _o=oid, _d=dead: _d.append(_o)), per=set(), shared=set(), tid=id(tok))
    L["own"][oid] = r
    L["byid"][id(tok)] = oid
    return oid, r


def _buf_of(ent):
    s = ent.get("sched") if isinstance(ent, dict) else None
    return s[7] if isinstance(s, tuple) and len(s) > 7 and hasattr(s[7], "data_ptr") else None


def _register(F, L, tok, plog, flog, blog):
    _sweep(F, L)
    ptr, bufs = F.HY["ptr"], F.HY["bufs"]
    pkeys = list(dict.fromkeys(k for w, k in plog if w))
    per = ([("ptr", k) for k in pkeys] + [("fast", k) for w, k in flog if w]
           + [("bufs", k) for w, k in blog if w and _tag(k) in _K8])
    shared = list(dict.fromkeys([t for t in (dict.get(ptr, k) for k in pkeys) if _tag(t) in _ENT]
                                + [k for w, k in blog if w and _tag(k) in _ENT]))
    bks = [k for _, k in blog if _tag(k) == "buf"]
    L["registered"] += 1
    if tok is None:                          # no plan, no owner: nothing can say when it is free -> pinned
        for ck in shared:
            L["pinned"].add(ck)
            L["lru"].pop(ck, None)
        return
    oid, rec = _owner(L, tok)
    for k in per:
        prev = L["pk"].get(k)
        if prev is not None and prev != oid:  # a recycled data_ptr / id: the key is this plan's now
            pr = L["own"].get(prev)
            if pr is not None:
                pr["per"].discard(k)
        L["pk"][k] = oid
        rec["per"].add(k)
    keep = getattr(tok, "_kda_hy_keep", None)
    if keep is None:
        keep = {}
        tok._kda_hy_keep = keep
    for ck in shared:
        ent = dict.get(bufs, ck)
        if ent is None:
            continue
        keep[id(ent)] = ent                  # ownership: the plan keeps every ent it launched with (its graphs may point at any of them)
        L["users"].setdefault(ck, set()).add(oid)
        rec["shared"].add(ck)
        if ck in L["pinned"]:
            continue
        bk, b = L["lru"].get(ck), _buf_of(ent)
        for k in bks:
            if b is not None and dict.get(bufs, k) is b:
                bk = k
        L["lru"][ck] = bk
        L["lru"].move_to_end(ck)
    _evict(F, L, set(shared))


def _drop(F, L, ck):
    """HY forgets shared entry ck (and its buffer's lookup when no other managed entry uses that bkey)"""
    HY = F.HY
    bk = L["lru"].pop(ck, None)
    L["users"].pop(ck, None)
    ent = HY["bufs"].pop(ck, None)
    if bk is not None and bk not in L["lru"].values():
        HY["bufs"].pop(bk, None)
    if ent is not None and HY.get("last") is ent:
        HY["last"] = None
    return int(ent is not None)


def _evict(F, L, protect):
    cap, lru = L["cap"], L["lru"]
    if cap <= 0 or len(lru) <= cap:
        return 0
    n = 0
    for ck in list(lru):
        if len(lru) <= cap:
            break
        if ck in protect or L["users"].get(ck):
            continue
        n += _drop(F, L, ck)
        lru.pop(ck, None)
    L["evicted"] += n
    return n


def _forget(F, L, oid, rec):
    """the owner's per-plan entries leave HY (unless another plan took the key over); it stops referencing its shared entries"""
    HY = F.HY
    for k in rec["per"]:
        if L["pk"].get(k) == oid:
            del L["pk"][k]
            d = HY.get(k[0])
            if isinstance(d, dict):
                d.pop(k[1], None)
    for ck in rec["shared"]:
        u = L["users"].get(ck)
        if u is not None:
            u.discard(oid)
    if L["byid"].get(rec["tid"]) == oid:
        del L["byid"][rec["tid"]]


def _sweep(F, L):
    dead = L["dead"]
    while dead:
        oid = dead.pop()
        rec = L["own"].pop(oid, None)
        if rec is not None:
            _forget(F, L, oid, rec)
            L["swept"] += 1


def release(F, plan):
    """HY of generator F forgets plan's entries: its per-plan ones, and every shared one no other live, unreleased plan uses (returns how
    many shared entries were dropped).  plan: a make_plan tuple (its [8] is the owner token).  No memory is freed under the plan (it keeps
    its ents: token._kda_hy_keep); a later eager launch with it registers again.  0 when F is not installed or the plan never launched
    a hybrid."""
    L = life(F) if F is not None else None
    if L is None or not isinstance(plan, tuple) or len(plan) < 9:
        return 0
    tok = plan[8]
    _sweep(F, L)
    oid = L["byid"].get(id(tok))
    rec = L["own"].get(oid) if oid is not None else None
    if rec is None or rec["ref"]() is not tok:
        return 0
    del L["own"][oid]
    _forget(F, L, oid, rec)
    n = 0
    for ck in rec["shared"]:
        if not L["users"].get(ck) and ck not in L["pinned"]:
            n += _drop(F, L, ck)
    L["released"] += 1
    return n


def reset(F):
    """arms.reset_row: HY's dicts were cleared -> so is the registry (plans keep their own ents until they are freed)"""
    L = life(F)
    if L is None:
        return
    for k in ("own", "byid", "users", "lru", "pk"):
        L[k].clear()
    L["dead"].clear()
    L["pinned"] = _pinned_now(F)


def set_cap(F, cap):
    """change F's cap (tests; KDA_HY_CACHE is read at install) and apply it now"""
    L = install(F)
    L["cap"] = int(cap)
    _sweep(F, L)
    return _evict(F, L, set())


def stats(F):
    """F's registry counters (None: not installed)"""
    L = life(F)
    if L is None:
        return None
    _sweep(F, L)
    lru = L["lru"]
    return dict(cap=L["cap"], managed=len(lru), referenced=sum(1 for ck in lru if L["users"].get(ck)), pinned=len(L["pinned"]),
                owners=len(L["own"]), per_plan=len(L["pk"]), registered=L["registered"], evicted=L["evicted"], released=L["released"],
                swept=L["swept"], errors=list(L["errors"]))
