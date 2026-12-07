"""PKH B200 round runner (pkh1 / pkh2 / pkh3 / pkh4a: results/pkh<n>/PREREG_PKH<n>.md): ONE row per process; the remote script
wraps each process in a process-group watchdog, so a hang loses only its row and the jsonl says which stage / arm hung.
  python tests/pkh_round.py --row mix8k:16 [--round pkh1|pkh2] --cache a.tgz[,b.tgz] --out pkh1.jsonl [--phase full|time] [--rounds 15]
                            [--reps 20] [--stress 200] [--dry]
full (phase G + T + S of the PREREG):
  inputs (bench/inputs.make_batch, seeded) -> FP64 truth (tests/reference.py) -> per arm in the row's order (k8 first): eager call,
  routing / plan meta (HY routed / meta), FP64 precision, bitwise vs k8 (o and final state; RA arms: recorded, not a gate -- they are
  not bitwise k8 by design, the FP64 gate decides); k8 determinism (second call)
  -> CUDA graphs (bench/ablation.capture: 3 eager, capture, 5 replays) + graph replay == eager bitwise
  -> timing: bench/ablation.rounds (ROUNDS rounds, arm order rotated by the round index, REPS replays per block, NVML SM clock)
  -> stress: every PKH arm and the hybrid route: N calls, half eager / half graph replays, each output bitwise vs k8's
time (phase R): the timing rounds only (an interleaved replicate in a fresh process; gates are not repeated)
pkh4a: a PKH-RAH arm (route:pkh<m>_rahWTME_*) is gated bitwise against the row's unpacked route:rahWTME_x5mnq1_w3 (gate bitwise_vs_ra:
o and final state; the decisive gate), and its stress calls are compared with that reference instead of k8.
pkh4a1 / pkh4a2 (vast split): the FP64 truth only on the rows the box marks (tests/pkh_rows.fp64_of; --no-fp64 forces it off);
phase stress = eager + bitwise gates + capture + graph == eager + stress, no FP64, no timing (pkh4a2's 200-call pass of pkh4a1's arms).
pkh4b: when the row's unpacked RA reference did not route (more chains than SMs - 16: its k8 fallback), bitwise_vs_ra is information
(ok None; the row's FP64 gate decides) and the PKH-RAH arm's stress compares with its own first eager output (determinism).
Every stage is one flushed jsonl record (kind = arm / gate / time / stress / row)."""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "bench", ROOT / "tests"):
    sys.path.insert(0, str(p))
import torch  # noqa: E402
from pkh_rows import rows, ra_ref, fp64_of  # noqa: E402


def emit(fo, rec):
    rec["t"] = round(time.time(), 1)
    s = json.dumps(rec)
    print(s[:600], flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True)
    ap.add_argument("--round", default="pkh1")
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--phase", choices=("full", "time", "stress"), default="full")
    ap.add_argument("--no-fp64", action="store_true", help="skip the FP64 truth / fp64_vs_k8 (pkh4a1 / pkh4a2: off on the unmarked rows)")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--stress", type=int, default=200)
    ap.add_argument("--dry", action="store_true", help="5090 flow smoke: spoofed B200, CuTe kernels no-ops (numbers meaningless)")
    a = ap.parse_args()
    rid, lens, H, h0, arms = rows(a.round)[a.row]
    torch.backends.cuda.matmul.allow_tf32 = False
    S = torch.cuda.Stream()
    torch.cuda.set_stream(S)
    import ablation as AB
    AB.ROUNDS, AB.REPS = a.rounds, a.reps
    from kda_b200 import arms as AR, jit
    import kda_b200
    import inputs as IN
    import reference as REF
    jit.install()
    fo = open(a.out, "a") if a.out else None
    for t in a.cache.split(","):
        if t:
            r = jit.cache_install(t)
            emit(fo, dict(kind="cache", row=rid, installed=r.get("installed"), tgz=t, reason=r.get("reason")))
    if a.dry:
        jit.spoof_b200()
    jit.install_hook("check" if a.dry else "run")
    clock = AB.Clock()
    base = dict(row=rid, H=H, B=len(lens), T=sum(lens), phase=a.phase, round=a.round, h0=h0)
    t_row = time.time()
    inp, st0 = IN.make_batch(lens, H, h0)
    truth = None
    if a.phase == "full" and not a.dry and not a.no_fp64 and fp64_of(a.round, a.row):
        truth = REF.truth(torch, inp, st0, lens)
        emit(fo, dict(base, kind="stage", stage="truth", s=round(time.time() - t_row, 1)))
    calls, outs, mode_of = {}, {}, {}
    for spec in arms:
        rec = dict(base, kind="arm", spec=spec)
        emit(fo, dict(base, kind="stage", stage="build", spec=spec))
        t0 = time.time()
        try:
            n0 = len(jit.CACHE_EV)
            c = kda_b200.make_call(*inp[:7], None if h0 == "absent" else st0, spec=spec, cu_seqlens=lens, h0=h0 != "absent")
            c()
            torch.cuda.synchronize()
            rec["compiled"] = sum(not e["hit"] for e in jit.CACHE_EV[n0:])
            F, ak = c.F, AR.arm(spec)["hy"]["key"]
            rec["routed"] = (F.HY.get("routed") or {}).get(ak)
            m = (F.HY.get("meta") or {}).get(ak)
            mode_of[spec] = (m or {}).get("mode") if not rec["routed"] else None
            if m:
                rec["meta"] = {k: m.get(k) for k in ("mode", "nch", "nsrv", "wr", "mask", "f", "served", "total", "srv_min", "srv_max", "units",
                                                     "warm", "pkh_m", "npc", "makespan", "ppc", "first_min", "grid")}
            st = c.st if c.st is not None else c.fin_box[0]
            outs[spec] = (c.out.clone(), st.clone())
            if truth is not None:
                rec["prec"] = REF.precision(torch, c.out, st, truth)
            calls[spec] = c
        except Exception as ex:  # noqa: BLE001
            rec["error"] = f"{type(ex).__name__}: {ex}"[:400]
        rec["build_s"] = round(time.time() - t0, 1)
        emit(fo, rec)
    ref = outs.get("route:k8")
    gated = a.phase in ("full", "stress")
    if gated:
        if ref is not None and "route:k8" in calls:
            c = calls["route:k8"]
            c()
            torch.cuda.synchronize()
            st = c.st if c.st is not None else c.fin_box[0]
            emit(fo, dict(base, kind="gate", gate="k8_determinism", ok=bool(torch.equal(c.out, ref[0]) and torch.equal(st, ref[1]))))
        kp = None
        for spec, (o, st) in outs.items():
            g = dict(base, kind="gate", spec=spec)
            if ref is not None and spec != "route:k8":
                g.update(gate="bitwise_vs_k8", o=bool(torch.equal(o, ref[0])), s=bool(torch.equal(st, ref[1])))
                g["ok"] = g["o"] and g["s"]
                if "rah" in spec:          # an RA arm (reassociated chain) is not bitwise k8 by design: information only, FP64 decides
                    g.update(ok=None, expect="RA: not bitwise by design (fp64_vs_k8 gate decides)")
                if not (g["o"] and g["s"]):
                    d = (o.float() - ref[0].float()).abs()
                    g.update(o_maxdiff=float(d.max()), o_nbad=int((d > 0).sum()), s_maxdiff=float((st - ref[1]).abs().max()))
                emit(fo, g)
            rr = ra_ref(spec)
            if rr is not None:             # pkh4: PKH-RAH == the unpacked RA arm (same records and chain math), the decisive gate
                g = dict(base, kind="gate", spec=spec, gate="bitwise_vs_ra", ref=rr)
                if rr not in outs:
                    g.update(ok=False, error=f"reference {rr} missing (not in the row or failed)")
                elif mode_of.get(rr) != "v2":     # pkh4b: the unpacked RA arm fell back to k8 (too few servers): FP64 decides
                    g.update(ok=None, o=bool(torch.equal(o, outs[rr][0])), expect=f"{rr} did not route (k8 fallback): not bitwise by "
                             "design; fp64_vs_k8 decides")
                else:
                    g.update(o=bool(torch.equal(o, outs[rr][0])), s=bool(torch.equal(st, outs[rr][1])))
                    g["ok"] = g["o"] and g["s"]
                    if not g["ok"]:
                        d = (o.float() - outs[rr][0].float()).abs()
                        g.update(o_maxdiff=float(d.max()), o_nbad=int((d > 0).sum()), s_maxdiff=float((st - outs[rr][1]).abs().max()))
                emit(fo, g)
            if truth is not None:
                pr = REF.precision(torch, o, st, truth)
                if spec == "route:k8":
                    kp = pr
                elif kp:
                    rr = {k: pr[k] / kp[k] for k in ("o_med", "o_max", "s_med", "s_max") if kp.get(k)}
                    ok = rr.get("o_max", 9) <= 1.5 and rr.get("o_med", 9) <= 1.5 and rr.get("s_max", 9) <= 4 and rr.get("s_med", 9) <= 4 \
                        and pr.get("finite", True) is not False
                    emit(fo, dict(base, kind="gate", gate="fp64_vs_k8", spec=spec, ratios={k: round(v, 4) for k, v in rr.items()}, ok=ok))
    graphs = {}
    for spec, c in calls.items():
        emit(fo, dict(base, kind="stage", stage="capture", spec=spec))
        try:
            graphs[spec] = AB.capture(c, S)
            st = c.st if c.st is not None else c.fin_box[0]
            if gated and spec in outs:
                emit(fo, dict(base, kind="gate", gate="graph_eq_eager", spec=spec,
                              ok=bool(torch.equal(c.out, outs[spec][0]) and torch.equal(st, outs[spec][1]))))
        except Exception as ex:  # noqa: BLE001
            emit(fo, dict(base, kind="gate", gate="capture", spec=spec, ok=False, error=f"{type(ex).__name__}: {ex}"[:400]))
    emit(fo, dict(base, kind="stage", stage="time", arms=list(graphs)))
    res = AB.rounds(list(graphs.items()), S, clock) if a.phase != "stress" else {}
    for spec, (us, per, ghz) in res.items():
        emit(fo, dict(base, kind="time", spec=spec, us=round(us, 3), rounds_us=[round(x, 3) for x in per], ghz=ghz))
    if gated and a.stress > 0:
        for spec, c in calls.items():
            if not ("pkh" in spec or (spec.startswith("route:x") and spec in graphs)):
                continue
            if (ra_ref(spec) and ra_ref(spec) not in outs and spec not in outs) or (not ra_ref(spec) and ref is None):
                continue                   # no bitwise reference in this row (pkh4a1 / pkh4a2: k8 only on the FP64 row)
            emit(fo, dict(base, kind="stage", stage="stress", spec=spec, n=a.stress))
            # a call object that took part in graph capture cannot run eagerly (flashinfer's prefill workspace): the eager half runs on
            # a fresh call object (same plan entry and workspace buffer: host header rewrite + counter zeroing per call), the graph
            # half replays the captured graph (kernel-end counter reset), alternating
            ce = kda_b200.make_call(*inp[:7], None if h0 == "absent" else st0, spec=spec, cu_seqlens=lens, h0=h0 != "absent")
            bad, t0 = 0, time.time()
            sref = outs.get(ra_ref(spec), ref) if ra_ref(spec) else ref      # pkh4: a PKH-RAH arm against the unpacked RA arm
            if ra_ref(spec) and mode_of.get(ra_ref(spec)) != "v2":
                sref = outs[spec]                    # pkh4b: no routed RA reference -> the arm's own first eager output
            for i in range(a.stress):
                x = c if (i % 2 and spec in graphs) else ce
                if x is c:
                    graphs[spec].replay()
                else:
                    ce()
                torch.cuda.synchronize()
                st = x.st if x.st is not None else x.fin_box[0]
                if not (torch.equal(x.out, sref[0]) and torch.equal(st, sref[1])):
                    bad += 1
            emit(fo, dict(base, kind="gate", gate="stress", spec=spec, n=a.stress, bad=bad, ok=bad == 0, s=round(time.time() - t0, 1),
                          ref=(ra_ref(spec) if mode_of.get(ra_ref(spec)) == "v2" else "self") if ra_ref(spec) else "route:k8"))
            del ce
    emit(fo, dict(base, kind="row", s=round(time.time() - t_row, 1)))
    del graphs, calls
    torch.cuda.synchronize()
    for F in jit.loaded_forks():
        AR.reset_row(F)
    return 0


if __name__ == "__main__":
    sys.exit(main())
