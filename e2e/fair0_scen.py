"""fair0 step rows (12-06; PLAN_1206_FAIR_E2E.md step 0c, ksc/plan/e2e_share/SCENARIOS_REAL.md §5.1 / §10): serving-like engine steps
"prefill piece(s) + N decodes", each measured as ONE engine step inside the one vLLM engine of e2e/opshare.py (--rows).

  python3 -I e2e/fair0_scen.py test                          the simulator unit test (every row's measured step as specified), exit 1 if not
  python3 -I e2e/fair0_scen.py table [--rows ...]            every row's requests and predicted steps
  python3 -I e2e/fair0_scen.py calls [--rows ...] [--H 32,16] the KDA prefill call of every step of every row (JSON lines; precompile input)

Engine (opshare.py with --rows): prefix caching off (mamba_cache_mode 'none': no block-aligned split), sync scheduling, one budget
C = max_num_batched_tokens = 15360 + 128 = 15488 for every row.  vLLM V1's FCFS scheduler (v1/core/sched/scheduler.py schedule(),
long_prefill_token_threshold 0): RUNNING requests first in admission order (a decoding one takes 1 token, a partial prefill min(remaining,
budget left)), then WAITING requests in arrival order while budget is left, the last one admitted chunked to the budget left.  A row is a
list of requests in arrival order (llm.generate adds them in list order before the first step):
  dec     N prompts of 16 tokens, max_tokens = k + 1: prefilled in step 0, then one decode per step; the k-th decode is in the measured step
          k and is their last (they finish there)
  filler  max_tokens = 1 prompts that use up step 0's budget, so that a later whole prompt waits and lands whole in step k
  others  the prompts whose chunks make step k's prefill (tail = the last piece of a prompt whose head ran earlier: h0; whole = a fresh
          prompt in one piece; head = the first piece of a prompt, the rest runs after step k)
A step's composition (comp): n_dec decodes (1 token each, h0), and the prefill pieces in schedule order as [tokens, ctx, prompt_len] (ctx =
tokens of that request computed before the step: > 0 = the piece starts from h0; MLA attends to ctx + the piece).  opshare.py records the
engine's actual comp of the measured step (from the scheduler output) and flags the row INVALID unless it equals `want`.

KDA call per step (vLLM 0.33 kimi_k3/nvidia/kda_metadata.py:489-501): with any prefill in the step every non-spec request goes through one
prefill call, its cu_seqlens in the batch order of vLLM 0.33's (V2) model runner: v1/worker/gpu/model_runner.py sort_batch_req_ids = decodes
(1 token) first, then the rest by scheduled tokens ascending (stable: ties in schedule order).  So decodes are 1-token segments with h0
first, the prefill pieces follow shortest first (pack16k_d32's step k: 1500, 5760, 8196).  opshare.py records the call's real lens per step
for the non-vllm arms (kda_lens, from the plugin's cu_seqlens read) and compares them with this prediction (kda_lens_ok).  The plugin (e2e/vllm_kda.py _split_plan /
_split_take, KDA_PLUGIN_SPLIT_L 1, rule 'fit') takes the 1-token sequences out of our call (vLLM's recurrent op runs them) when there are
>= n_min(H, N) of them; below n_min a call splits only while its lens are new (its first SPLIT_STABLE = 20 layer calls), then runs unsplit."""
import argparse
import json
import math
import os
import sys
import time

C_DEF = 15360 + 128          # the one step budget of every row (15360 = the align-mode piece at TP1; + 128 decodes in mixed16k_d128)
DEC_LEN = 16                 # decoder prompt tokens
HEAD_EXTRA = 256             # pack16k_d32: tokens of the third prompt after its head (prefilled in the step after the measured one)
AGENT_LEN = 122880           # agent2k_ctx128k_d32: prompt tokens (its last 2048 = the measured tail; MLA context 120832 before it)


class Req:
    __slots__ = ("role", "plen", "max_tokens")

    def __init__(self, role, plen, max_tokens):
        self.role, self.plen, self.max_tokens = role, int(plen), int(max_tokens)

    def __repr__(self):
        return f"{self.role}:{self.plen}/{self.max_tokens}"


class Row:
    def __init__(self, name, reqs, k, want, long=False, note=""):
        self.name, self.reqs, self.k, self.want, self.long, self.note = name, reqs, k, want, long, note

    @property
    def n_dec(self):
        return self.want["n_dec"]

    def max_len(self):
        return max(r.plen + r.max_tokens for r in self.reqs)

    def max_seqs(self, C=C_DEF):
        """the most requests scheduled in one step (simulated): max_num_seqs must be >= this"""
        return max(len(s) for s in simulate(self.reqs, C))


def want(n_dec, pieces):
    """the intended composition: n_dec decodes + pieces [(tokens, ctx, prompt_len)] in schedule order"""
    pieces = [[int(t), int(c), int(p)] for t, c, p in pieces]
    return dict(n_dec=int(n_dec), dec_tok=[1] if n_dec else [], pieces=pieces, tok=int(n_dec) + sum(t for t, _, _ in pieces),
                n_seq=int(n_dec) + len(pieces))


def comp_of(sched):
    """a step's composition from its scheduled requests [(tokens, ctx, prompt_len)] in schedule order (simulated or the engine's).  A
    request with ctx >= its prompt is decoding (its 1 token is the previous step's sample)"""
    dec = [t for t, c, p in sched if c >= p]
    pieces = [[int(t), int(c), int(p)] for t, c, p in sched if c < p]
    return dict(n_dec=len(dec), dec_tok=sorted(set(dec)), pieces=pieces, tok=sum(t for t, _, _ in sched), n_seq=len(sched))


def same(a, b):
    return all(a.get(k) == b.get(k) for k in ("n_dec", "dec_tok", "pieces", "tok", "n_seq"))


def short(c):
    """'32d + 15360@14976/30336 + ...' (tokens@ctx/prompt; ctx 0 = fresh)"""
    if not c:
        return "-"
    grp = []                                             # consecutive equal pieces as 'n x t@ctx/prompt'
    for pc in c["pieces"]:
        if grp and grp[-1][0] == pc:
            grp[-1][1] += 1
        else:
            grp.append([pc, 1])
    p = " + ".join((f"{n} x " if n > 1 else "") + f"{t}@{x}/{q}" for (t, x, q), n in grp)
    return (f"{c['n_dec']}d" + (" + " if p else "") if c["n_dec"] else "") + (p or "") + f"  [{c['tok']} tok]"


# ------------------------------------------------------------------------------------------------------------------- the rows
def build_rows(C=C_DEF):
    """name -> Row.  Every `want` below is written from the row's spec (independent of simulate(); the unit test checks they agree)"""
    R = {}
    dl = DEC_LEN

    def dec(n, k):
        return [Req("dec", dl, k + 1) for _ in range(n)]

    for N in (32, 128):                                  # 1 / 2: N decodes + one 15360 piece with h0 (prompt = step-0 head + 15360)
        head = C - N * dl
        L = head + 15360
        R[f"mixed16k_d{N}"] = Row(f"mixed16k_d{N}", dec(N, 1) + [Req("tail", L, 1)], 1, want(N, [(15360, head, L)]),
                                  note=f"step 0: {N} x {dl} + head {head}")
    L = C + 15360                                        # 3: prefill-only step, one 15360 piece with h0
    R["chunk16k"] = Row("chunk16k", [Req("tail", L, 1)], 1, want(0, [(15360, C, L)]), note=f"step 0: head {C}")
    N = 32
    head = C - N * dl                                    # 4: 32 decodes + [tail 5760 h0, whole 1500, head of a third prompt]
    tail, whole = 5760, 1500
    hc = C - N - tail - whole                            # = C - N - 7260
    R["pack16k_d32"] = Row("pack16k_d32", dec(N, 1) + [Req("tail", head + tail, 1), Req("whole", whole, 1), Req("head", hc + HEAD_EXTRA, 1)],
                           1, want(N, [(tail, head, head + tail), (whole, 0, whole), (hc, 0, hc + HEAD_EXTRA)]),
                           note=f"head of the third prompt = C - N - 7260 = {hc}; its last {HEAD_EXTRA} run in step 2")
    R["chunk8k_d32"] = Row("chunk8k_d32", dec(N, 1) + [Req("filler", head, 1), Req("whole", 8192, 1)], 1,   # 5: a filler keeps 8192 whole
                           want(N, [(8192, 0, 8192)]), note=f"step 0: {N} x {dl} + filler {head}")
    mu = (700, 1500, 2300, 3700)                         # 6: 4 whole fresh prompts
    R["mixu8k_d32"] = Row("mixu8k_d32", dec(N, 1) + [Req("filler", head, 1)] + [Req("whole", x, 1) for x in mu], 1,
                          want(N, [(x, 0, x) for x in mu]), note=f"step 0: {N} x {dl} + filler {head}")
    R["chunk2k_h0_d32"] = Row("chunk2k_h0_d32", dec(N, 1) + [Req("tail", head + 2048, 1)], 1,   # 7: one 2048 tail with h0
                              want(N, [(2048, head, head + 2048)]), note=f"step 0: {N} x {dl} + head {head}")
    # 8: one 2048 tail with h0 at the end of an AGENT_LEN prompt (MLA context AGENT_LEN - 2048).  Steps 1 .. k-1 carry N decodes + C - N
    # tokens of it; a filler in step 0 trims its head so that exactly 2048 are left for step k
    L, t8, mid = AGENT_LEN, 2048, C - N
    k = 1 + max(0, math.ceil((L - t8 - head) / mid))
    h0_ = L - t8 - (k - 1) * mid
    assert 0 < h0_ <= head, (h0_, head)
    fill = head - h0_
    R["agent2k_ctx128k_d32"] = Row("agent2k_ctx128k_d32", dec(N, k) + ([Req("filler", fill, 1)] if fill else []) + [Req("tail", L, 1)], k,
                                   want(N, [(t8, L - t8, L)]), long=True,
                                   note=f"step 0: {N} x {dl} + filler {fill} + head {h0_}; steps 1..{k - 1}: {N}d + {mid}")
    return R


ROWS = build_rows()
ORDER = ("mixed16k_d32", "mixed16k_d128", "chunk16k", "pack16k_d32", "chunk8k_d32", "mixu8k_d32", "chunk2k_h0_d32", "agent2k_ctx128k_d32")
assert tuple(ROWS) == tuple(sorted(ROWS, key=ORDER.index))


def row_names(spec):
    if spec in ("all", "*"):
        return list(ORDER)
    out = [s for s in spec.split(",") if s]
    bad = [s for s in out if s not in ROWS]
    if bad:
        raise SystemExit(f"unknown rows {bad}; known: {','.join(ORDER)}")
    return out


# ------------------------------------------------------------------------------------------------------------------- the simulator
def simulate(reqs, C=C_DEF, max_seqs=1 << 30, max_steps=100000):
    """vLLM V1's scheduler for these requests (no prefix cache, no spec decode, unlimited KV, every step samples one token per request
    whose prefill is complete): -> list of steps, a step = [(req index, tokens, ctx)] in schedule order (running first, then waiting)"""
    n = len(reqs)
    done_tok = [0] * n                # computed tokens
    out = [0] * n                     # sampled tokens
    running, waiting, steps = [], list(range(n)), []
    while running or waiting:
        budget, sched = C, []
        for i in running:
            if budget <= 0:
                break
            new = min(reqs[i].plen + out[i] - done_tok[i], budget)
            if new > 0:
                sched.append((i, new, done_tok[i]))
                budget -= new
        while budget > 0 and waiting and len(running) < max_seqs:
            i = waiting.pop(0)
            new = min(reqs[i].plen - done_tok[i], budget)
            running.append(i)
            sched.append((i, new, done_tok[i]))
            budget -= new
        if not sched:
            raise RuntimeError("simulate: nothing schedulable (max_seqs?)")
        steps.append(sched)
        for i, new, _ in sched:
            done_tok[i] += new
            if done_tok[i] >= reqs[i].plen + out[i]:
                out[i] += 1
        running = [i for i in running if out[i] < reqs[i].max_tokens]
        if len(steps) > max_steps:
            raise RuntimeError("simulate: too many steps")
    return steps


def predict(row, C=C_DEF):
    """(comp of the measured step k, every step's comp)"""
    st = simulate(row.reqs, C)
    comps = [comp_of([(t, c, row.reqs[i].plen) for i, t, c in s]) for s in st]
    return (comps[row.k] if row.k < len(comps) else None), comps


# ------------------------------------------------------------------------------------------------------------------- KDA calls
def split_nmin(H, N):
    """e2e/vllm_kda.split_nmin (same env knobs and defaults; the test compares them when vllm_kda imports)"""
    tab = {int(h): int(n) for h, n in (x.split(":") for x in os.environ.get("KDA_PLUGIN_SPLIT_NMIN", "32:29,16:87").split(",") if x)}
    a = tab.get(H)
    if a is None:
        a = tab.get(32 if H >= 32 else 16, 1)
    if N <= 2048:
        return a
    if N >= 8192:
        return 1
    return max(1, round(a + (1 - a) * (math.log2(N) - 11) / 2))


def kda_call(comp, H, split_l=None, split_min=None):
    """the KDA prefill call of a step (one per KDA layer) and what the plugin's 'ours' path compiles for it at H heads per GPU"""
    split_l = int(os.environ.get("KDA_PLUGIN_SPLIT_L", "1")) if split_l is None else split_l
    split_min = int(os.environ.get("KDA_PLUGIN_SPLIT_MIN", "1")) if split_min is None else split_min
    seqs = sorted([(1, True)] * comp["n_dec"] + [(t, c > 0) for t, c, _ in comp["pieces"]], key=lambda x: (x[0] != 1, x[0]))
    lens, h0 = [t for t, _ in seqs], [h for _, h in seqs]
    short_ = [i for i, n in enumerate(lens) if 0 < n <= split_l]
    long_ = [i for i, n in enumerate(lens) if n > split_l]
    d = dict(H=H, B=len(lens), T=sum(lens), lens=lens, h0=h0, n_short=len(short_))
    if short_ and not long_:
        d.update(split="all", ours=[])                          # vLLM's op on the whole call (no ours call)
    elif short_ and len(short_) >= max(1, split_min):
        ls = [lens[i] for i in long_]
        nm = split_nmin(H, sum(ls))
        d.update(lens_split=ls, h0_split=[h0[i] for i in long_], n_min=nm)
        if len(short_) >= nm:
            d.update(split="always", ours=[ls])
        else:                                                   # first SPLIT_STABLE calls of these lens split, later ones do not
            d.update(split="churn_then_unsplit", ours=[ls, lens])
    else:
        d.update(split="none", ours=[lens])
    return d


def calls(names, Hs, C=C_DEF):
    out = []
    for nm in names:
        row = ROWS[nm]
        _, comps = predict(row, C)
        for i, c in enumerate(comps):
            for H in Hs:
                out.append(dict(row=nm, step=i, measured=i == row.k, comp=short(c), **kda_call(c, H)))
    return out


# ------------------------------------------------------------------------------------------------------------------- engine hook
class StepRec:
    """per engine step of an armed llm.generate call: the scheduled composition, and for step `target` its wall time / profile.

    Wraps the in-process engine core's step_fn and scheduler.schedule (the hook points of e2e/vllm_model.StepTimer; VLLM_ENABLE_V1_
    MULTIPROCESSING=0).  schedule: before the real call, every request's (computed tokens, prompt tokens); after it, the scheduler
    output's num_scheduled_tokens (dict order = schedule order) -> [(tokens, ctx, prompt_len)].  step_fn, at step `target` (counting
    only steps that scheduled tokens): synchronise, counters snapshot (snap()), the profiler (if any) started, a record_function range
    `window` opened, the timer started; the step (schedule + forward + sample + update_from_output); synchronise, the timer stopped, the
    range closed, the profiler stopped, snapshot.  pre(i) / post(i) run around every armed step (post returns extra fields for it).
    Not armed: plain pass-through."""

    def __init__(self, llm, window="opshare::generate"):
        core = getattr(llm.llm_engine, "engine_core", None)
        core = getattr(core, "engine_core", core)
        self.ok = hasattr(core, "step_fn") and hasattr(core, "scheduler") and hasattr(core.scheduler, "requests")
        self.window = window
        self.orig_step = None
        self.armed, self.steps, self.idx, self.target = False, [], 0, None
        self.prof = self.snap = self.pre = self.post = None
        self._cur = None
        self.core = core
        if not self.ok:
            return
        f, sch = core.step_fn, core.scheduler
        schedule0 = sch.schedule
        self.orig_step = getattr(f, "__name__", None)      # 'step' (sync scheduling, no batch queue) is what the rows assume

        def schedule(*a, **k):
            if not self.armed:
                return schedule0(*a, **k)
            before = {rid: (r.num_computed_tokens, r.num_prompt_tokens) for rid, r in sch.requests.items()}
            so = schedule0(*a, **k)
            self._cur = [(int(n),) + tuple(before.get(rid, (-1, -1))) for rid, n in so.num_scheduled_tokens.items()]
            return so

        def step_fn():
            if not self.armed:
                return f()
            import torch
            tgt = self.idx == self.target and not self._tdone
            self._cur = None
            if self.pre is not None:
                self.pre(self.idx)
            rf, s0, ms = None, None, None
            if tgt:
                torch.cuda.synchronize()
                s0 = self.snap() if self.snap is not None else None
                if self.prof is not None:
                    self.prof.start()
                    from torch.autograd.profiler import record_function
                    rf = record_function(self.window)
                    rf.__enter__()
                t = time.perf_counter()
            try:
                r = f()
            finally:
                if tgt:
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t) * 1e3
                    if rf is not None:
                        rf.__exit__(None, None, None)
                    if self.prof is not None:
                        self.prof.stop()
                        self.prof = None                  # one profiled step per arming (a profile object does not restart)
            if self._cur:
                rec = dict(i=self.idx, sched=self._cur)
                if tgt:
                    self._tdone = True
                    rec.update(ms=ms, target=True, s0=s0, s1=self.snap() if self.snap is not None else None)
                if self.post is not None:
                    rec.update(self.post(self.idx) or {})
                self.steps.append(rec)
                self.idx += 1
            elif tgt:
                self.empty_target += 1                    # the target call scheduled nothing: the next scheduled step is not timed
            return r

        core.step_fn, sch.schedule = step_fn, schedule

    def arm(self, target, prof=None, snap=None, pre=None, post=None):
        self.armed, self.steps, self.idx, self.target, self._tdone, self.empty_target = True, [], 0, target, False, 0
        self.prof, self.snap, self.pre, self.post = prof, snap, pre, post

    def disarm(self):
        self.armed = False
        self.prof = None
        st, self.steps = self.steps, []
        return st

    @staticmethod
    def comp(step):
        return comp_of(step["sched"]) if step else None


# ------------------------------------------------------------------------------------------------------------------- CLI
def selftest(C=C_DEF):
    """every row's predicted measured step == its spec; the spec details the task named; vllm_kda.split_nmin == split_nmin"""
    bad = []
    for nm in ORDER:
        row = ROWS[nm]
        got, comps = predict(row, C)
        if not got or not same(got, row.want):
            bad.append(f"{nm}: predicted {short(got)} != want {short(row.want)}")
        if any(c["tok"] > C for c in comps):
            bad.append(f"{nm}: a step over the budget")
        last_dec = max(i for i, c in enumerate(comps) if c["n_dec"]) if row.n_dec else None
        if row.n_dec and last_dec != row.k:
            bad.append(f"{nm}: the decoders' last step {last_dec} != k {row.k}")
        if row.n_dec and any(comps[i]["n_dec"] != row.n_dec for i in range(1, row.k + 1)):
            bad.append(f"{nm}: a step 1..k without all {row.n_dec} decodes")
    W = {n: ROWS[n].want for n in ORDER}
    spec = [
        ("mixed16k_d32", W["mixed16k_d32"]["n_dec"] == 32 and [p[0] for p in W["mixed16k_d32"]["pieces"]] == [15360]
         and W["mixed16k_d32"]["pieces"][0][1] > 0),
        ("mixed16k_d128", W["mixed16k_d128"]["n_dec"] == 128 and W["mixed16k_d128"]["pieces"][0][0] == 15360
         and W["mixed16k_d128"]["pieces"][0][1] > 0 and W["mixed16k_d128"]["tok"] == C),
        ("chunk16k", W["chunk16k"]["n_dec"] == 0 and W["chunk16k"]["pieces"][0][:1] == [15360] and W["chunk16k"]["pieces"][0][1] > 0),
        ("pack16k_d32", W["pack16k_d32"]["n_dec"] == 32 and [p[0] for p in W["pack16k_d32"]["pieces"]] == [5760, 1500, C - 32 - 7260]
         and [p[1] > 0 for p in W["pack16k_d32"]["pieces"]] == [True, False, False]
         and W["pack16k_d32"]["pieces"][1][2] == 1500 and W["pack16k_d32"]["pieces"][2][2] > W["pack16k_d32"]["pieces"][2][0]),
        ("chunk8k_d32", W["chunk8k_d32"]["n_dec"] == 32 and W["chunk8k_d32"]["pieces"] == [[8192, 0, 8192]]),
        ("mixu8k_d32", W["mixu8k_d32"]["n_dec"] == 32 and W["mixu8k_d32"]["pieces"] == [[x, 0, x] for x in (700, 1500, 2300, 3700)]),
        ("chunk2k_h0_d32", W["chunk2k_h0_d32"]["n_dec"] == 32 and W["chunk2k_h0_d32"]["pieces"][0][0] == 2048
         and W["chunk2k_h0_d32"]["pieces"][0][1] > 0 and W["chunk2k_h0_d32"]["pieces"][0][2] == W["chunk2k_h0_d32"]["pieces"][0][1] + 2048),
        ("agent2k_ctx128k_d32", W["agent2k_ctx128k_d32"]["n_dec"] == 32 and W["agent2k_ctx128k_d32"]["pieces"] == [[2048, AGENT_LEN - 2048,
                                                                                                                    AGENT_LEN]]),
    ]
    bad += [f"{nm}: spec check failed" for nm, ok in spec if not ok]
    # the simulator itself on hand cases (FCFS order, chunking of the last admitted request, running before waiting, max_seqs)
    st = simulate([Req("a", 10, 1), Req("b", 30, 1), Req("c", 5, 1)], C=20)
    if st != [[(0, 10, 0), (1, 10, 0)], [(1, 20, 10)], [(2, 5, 0)]]:
        bad.append(f"simulate hand case 1: {st}")
    st = simulate([Req("d", 4, 3), Req("e", 30, 1)], C=20)
    if st != [[(0, 4, 0), (1, 16, 0)], [(0, 1, 4), (1, 14, 16)], [(0, 1, 5)]]:
        bad.append(f"simulate hand case 2: {st}")
    st = simulate([Req("a", 5, 1), Req("b", 5, 1)], C=100, max_seqs=1)
    if st != [[(0, 5, 0)], [(1, 5, 0)]]:
        bad.append(f"simulate hand case 3 (max_seqs): {st}")
    c = kda_call(ROWS["mixed16k_d32"].want, 32)
    if c["lens"] != [1] * 32 + [15360] or c["split"] != "always" or c["ours"] != [[15360]]:
        bad.append(f"kda_call mixed16k_d32 H32: {c['split']} {c['ours']}")
    c = kda_call(ROWS["pack16k_d32"].want, 32)          # the V2 runner's order (seen on the 5090: lens 32 x 1, 1500, 5760, 8196)
    if c["lens"] != [1] * 32 + [1500, 5760, C - 32 - 7260] or c["h0"] != [True] * 32 + [False, True, False]:
        bad.append(f"kda_call pack16k_d32 order: {c['lens'][32:]} {c['h0'][32:]}")
    c = kda_call(ROWS["chunk2k_h0_d32"].want, 16)
    if c["split"] != "churn_then_unsplit" or c["ours"] != [[2048], [1] * 32 + [2048]]:
        bad.append(f"kda_call chunk2k_h0_d32 H16: {c['split']}")
    try:                                        # the plugin's own rule (needs torch: the venv python; python3 -I skips it)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import vllm_kda as VK
        for H in (4, 8, 16, 32, 64):
            for N in (512, 2048, 3000, 4096, 6000, 8192, 15360):
                if VK.split_nmin(H, N) != split_nmin(H, N):
                    bad.append(f"split_nmin H{H} N{N}: {VK.split_nmin(H, N)} vs {split_nmin(H, N)}")
        cmp = "vllm_kda.split_nmin compared"
    except Exception as ex:  # noqa: BLE001
        cmp = f"vllm_kda not importable here ({type(ex).__name__}): split_nmin not compared"
    return bad, cmp


def table(names, C=C_DEF):
    for nm in names:
        row = ROWS[nm]
        got, comps = predict(row, C)
        roles = {}
        for r in row.reqs:
            roles.setdefault((r.role, r.plen, r.max_tokens), 0)
            roles[(r.role, r.plen, r.max_tokens)] += 1
        print(f"## {nm}  k={row.k}  steps={len(comps)}  {'LONG ' if row.long else ''}{row.note}")
        print("   requests: " + ", ".join(f"{n} x {ro} {pl} tok max_tokens {mt}" for (ro, pl, mt), n in roles.items()))
        print(f"   want     : {short(row.want)}")
        for i, c in enumerate(comps):
            print(f"   step {i}{' *' if i == row.k else '  '}: {short(c)}")


def main():
    global ROWS
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("test", "table", "calls"))
    ap.add_argument("--rows", default="all")
    ap.add_argument("--H", default="32,16", help="calls: KDA heads per GPU")
    ap.add_argument("--budget", type=int, default=C_DEF)
    a = ap.parse_args()
    names = row_names(a.rows)
    if a.budget != C_DEF:
        ROWS = build_rows(a.budget)
    if a.what == "test":
        bad, cmp = selftest(a.budget)
        print(f"| row | k | steps | want = predicted measured step |")
        print("|---|---:|---:|---|")
        for nm in ORDER:
            got, comps = predict(ROWS[nm], a.budget)
            print(f"| {nm} | {ROWS[nm].k} | {len(comps)} | {short(got)} |")
        print(cmp)
        print("FAIL:\n  " + "\n  ".join(bad) if bad else f"PASS ({len(ORDER)} rows, budget {a.budget})")
        sys.exit(1 if bad else 0)
    if a.what == "table":
        table(names, a.budget)
        return
    for c in calls(names, [int(x) for x in a.H.split(",") if x], a.budget):
        print(json.dumps(c))


if __name__ == "__main__":
    main()
