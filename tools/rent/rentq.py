#!/usr/bin/env python3
"""Two-lane B200 rental queue: a Verda lane (spot first) and a vast.ai lane (allow-listed offers only).

    rentq.py check                 # offline: config, jobs, bundles, script syntax -- contacts nothing
    rentq.py run [--hours 24]      # the daemon (run it under nohup / tmux); bills
    rentq.py status                # job states from the state file -- contacts nothing
    rentq.py stop                  # touch STOP: live lanes finish and tear down, nothing new launches
    rentq.py reset TAG             # forget a job's state (and re-enable it) so it can run again

Jobs come from $KDA_RENT_HOME/jobs.json (or --jobs PATH), re-read every poll, so jobs can be appended
without a restart.  A job runs on whichever lane has capacity first (at most ONE live session per lane):
Verda through tools/rent/session.sh, vast through tools/rent/vastrun.py.  Results land in runs/<tag>/
(lane log: runs/<tag>/verda.log or vast.log; box log: runs/<tag>/remote.log).  A job that finished (done or
failed) is disabled in the jobs file; `reset` re-arms it.

Never kill this process with SIGKILL while a lane is live: the lanes are its children and tear their box down
when they finish.  `stop` is the clean way out.  If it does die, `verdarun.py down` / `vastrun.py down` clean
up exactly what this tool created, and every box has a detached reaper with a wall-clock deadline anyway.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

STATE = C.HOME / "rentq_state.json"
LOG = C.HOME / "rentq.log"
HB = C.HOME / "rentq_daemon.json"
STOP = C.HOME / "STOP"
HB_STALE = 300
# a Verda failure that waiting cannot fix: turn the Verda lane off (jobs stay pending for vast) and say why
FATAL_PAT = ("not registered", "Unauthorized", "invalid_client", "insufficient", "balance too low",
             "no ssh key", "no Verda credentials", "no price", "config verda", "refuse_if_any_live")
KILL_GRACE = 600            # SIGTERM -> SIGKILL grace for a lane past its hard limit (teardown runs in the grace)


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z] {msg}"
    print(line, flush=True)
    C.home()
    with open(LOG, "a") as f:
        f.write(line + "\n")


def jobs_path(a) -> str:
    return os.path.expanduser(a.jobs) if a.jobs else str(C.HOME / "jobs.json")


def load_jobs(p: str) -> list[dict]:
    with open(p) as f:
        jobs = json.load(f)
    if not isinstance(jobs, list):
        raise ValueError("jobs file must be a JSON list")
    return jobs


def set_enabled(p: str, tag: str, on: bool) -> None:
    try:
        jobs = load_jobs(p)
        for j in jobs:
            if j.get("tag") == tag:
                j["enabled"] = on
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(jobs, f, indent=1)
        os.replace(tmp, p)
    except Exception as ex:                                          # noqa: BLE001
        log(f"could not {'enable' if on else 'disable'} {tag} in {p}: {ex}")


def cap_of(job: dict) -> float:
    """per-rental dollar cap: the job may only tighten the config's cap_usd"""
    return min(float(job.get("cap_usd") or C.config()["cap_usd"]), float(C.config()["cap_usd"]))


def validate(job: dict) -> list[str]:
    """Offline gate: everything that can be wrong without a GPU is checked before money is spent."""
    C.check_tag(job.get("tag", ""))
    if "remote" not in job:
        raise ValueError("job has no 'remote' script")
    if not ("verda" in job or "vast" in job):
        raise ValueError("job has neither a 'verda' nor a 'vast' section")
    for s in (job["remote"], C.WRAPPER):
        if not (C.REPO / s).exists():
            raise ValueError(f"missing {s}")
        ok, err = C.bash_syntax_ok(C.REPO / s)
        if not ok:
            raise ValueError(f"bash -n {s}: {err}")
    for k, v in (job.get("env") or {}).items():
        if not str(k).isidentifier():
            raise ValueError(f"bad env key {k!r}")
    if "vast" in job and job["vast"].get("remote_min", 0) >= job["vast"].get("max_min", 0):
        raise ValueError("vast.remote_min must be below vast.max_min")
    return C.bundle_files(job)


def write_bundle_list(job: dict, files: list[str]) -> str:
    d = C.home() / "bundles"
    d.mkdir(exist_ok=True)
    p = d / f"{job['tag']}.txt"
    p.write_text("\n".join(files) + "\n")
    return str(p)


def env_args(job: dict) -> list[str]:
    return [f"{k}={v}" for k, v in (job.get("env") or {}).items()]


# ------------------------------------------------------------------ verda
def verda_avail(job: dict):
    """-> (spot, location, itype) | None.  Spot first; on-demand only if neither the config nor the job says
    spot_only; extra spot-only types (alt_spot_itypes) are tried after the main type's spot, before on-demand."""
    import verdarun as VR
    vc, jv = C.config()["verda"], job["verda"]
    spot_only = bool(jv.get("spot_only", vc.get("spot_only", True)))
    alt = tuple(jv.get("alt_spot_itypes", vc.get("alt_spot_itypes", [])))
    for spot in ((True,) if spot_only else (True, False)):
        for it in ((vc["itype"],) + alt) if spot else (vc["itype"],):
            if not (vc["prices"].get(it) or {}).get("spot" if spot else "on_demand"):
                continue                                             # no price -> never rented
            locs = VR.avail(it, spot)
            if locs:
                return spot, locs[0], it
    return None


def verda_budget(job: dict, spot: bool, it: str) -> tuple[float, float]:
    """-> (budget_usd, price).  Budgets are written for spot at the main type; on-demand keeps the same minutes
    (budget x on_demand/spot) and an alt type uses alt_budget -- both clamped to the per-rental cap."""
    import verdarun as VR
    jv, vc = job["verda"], C.config()["verda"]
    p = VR.price(it, spot)
    b = float(jv.get("budget", cap_of(job)))
    if it != vc["itype"]:
        b = float(jv.get("alt_budget", b))
    elif not spot:
        b *= p / VR.price(it, True)
    return min(b, cap_of(job)), p


def launch_verda(job: dict, files: list[str], spot: bool, it: str):
    budget, p = verda_budget(job, spot, it)
    jv = job["verda"]
    env = dict(os.environ, BUDGET_USD=f"{budget:.2f}", RENT_SCRIPT=job["remote"],
               RENT_BUNDLE_LIST=write_bundle_list(job, files), RENT_VERDA_ITYPE=it,
               RENT_VERDA_SPOT="1" if spot else "0", PULL_TIMEOUT=str(jv.get("pull_timeout", 400)))
    wait = int(jv.get("wait_min", 10))
    f = open(C.run_dir(job["tag"]) / "verda.log", "a")
    f.write(f"\n===== rentq verda {'spot' if spot else 'ON-DEMAND'} {it} ${p}/h budget ${budget:.2f} "
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} =====\n")
    f.flush()
    pr = subprocess.Popen(["bash", str(C.RENT / "session.sh"), job["tag"], str(wait)] + env_args(job),
                          cwd=str(C.REPO), env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    limit = (wait + budget / p * 60 + 3 + 25) * 60                    # wait + rental + reaper grace + teardown
    return pr, limit


def tail(path, n: int) -> str:
    try:
        with open(path, errors="replace") as f:
            return "\n".join(f.read().splitlines()[-n:])
    except OSError:
        return ""


def fresh_done(job: dict, since: float) -> bool:
    p = C.REPO / "runs" / job["tag"] / "remote.log"
    return p.exists() and p.stat().st_mtime >= since - 5 and "REMOTE DONE" in tail(p, 20)


def finish_verda(job: dict, rc: int, st: dict, since: float) -> str:
    """-> done | failed | pending | fatal"""
    t = tail(C.REPO / "runs" / job["tag"] / "verda.log", 25)
    if any(x in t for x in FATAL_PAT):
        return "fatal"
    if rc == 3:
        return "pending"                                             # no capacity: try again later
    if "box unreachable" in t and not fresh_done(job, since):
        st["reclaims"] = st.get("reclaims", 0) + 1                   # spot reclaim
        return "pending" if st["reclaims"] < 3 else "failed"
    return "done" if rc == 0 else "failed"


# ------------------------------------------------------------------- vast
def cap_minutes(remote_min: int, max_min: int, dph: float, cap_usd: float) -> tuple[int, int]:
    """keep one rental <= cap_usd: a pricier box gets fewer billed minutes (remote budget shrinks with it)"""
    cap = int(60 * cap_usd / dph)
    if max_min <= cap:
        return remote_min, max_min
    return max(3, min(remote_min, cap - 2)), cap


def vast_offer(job: dict, bad: set):
    import vastrun as VA
    jv = job["vast"]
    avoid = frozenset(jv.get("avoid_machines", []))
    for o in VA.search(None, avoid, jv.get("max_usd_per_hour")):
        if o["id"] not in bad:
            return o
    return None


def launch_vast(job: dict, files: list[str], offer: dict):
    jv = job["vast"]
    rmin, mmin = cap_minutes(int(jv["remote_min"]), int(jv["max_min"]), offer["dph_total"], cap_of(job))
    if mmin < 5 or rmin >= mmin:
        raise ValueError(f"cap ${cap_of(job)} buys only {mmin} min at ${offer['dph_total']}/h")
    f = open(C.run_dir(job["tag"]) / "vast.log", "a")
    f.write(f"\n===== rentq vast offer {offer['id']} machine {offer.get('machine_id')} ${offer['dph_total']:.3f}/h "
            f"{mmin} min (remote {rmin}) {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} =====\n")
    f.flush()
    cmd = ["timeout", str(mmin * 60 + 600), sys.executable, str(C.RENT / "vastrun.py"), "all",
           "--tag", job["tag"], "--remote", job["remote"], "--bundle-list", write_bundle_list(job, files),
           "--offer", str(offer["id"]), "--max-minutes", str(mmin), "--remote-minutes", str(rmin),
           "--max-spend", f"{cap_of(job):.2f}", "--ssh-retries", "0"]
    if jv.get("avoid_machines"):
        cmd += ["--avoid"] + [str(m) for m in jv["avoid_machines"]]
    if jv.get("max_usd_per_hour"):
        cmd += ["--max-dph", str(jv["max_usd_per_hour"])]
    cmd += env_args(job)
    pr = subprocess.Popen(cmd, cwd=str(C.REPO), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    return pr, (mmin + 15) * 60


def finish_vast(job: dict, rc: int, st: dict, offer_id, bad: set, since: float) -> str:
    import vastrun as VA
    if rc in (VA.OFFER_FAIL,):
        bad.add(offer_id)
        st["offer_fails"] = st.get("offer_fails", 0) + 1
        return "pending" if st["offer_fails"] < 5 else "failed"
    if rc == VA.GUARD:
        return "pending"
    if fresh_done(job, since):
        return "done"
    st["vast_tries"] = st.get("vast_tries", 0) + 1
    return "pending" if st["vast_tries"] < 2 else "failed"


# ------------------------------------------------------------- heartbeat
def heartbeat(first: bool = False) -> None:
    """single daemon per $KDA_RENT_HOME: a second (or revived) daemon must never double-rent"""
    me = {"host": socket.gethostname(), "pid": os.getpid()}
    cur = C.load_json(HB, None)
    if cur and (cur.get("host"), cur.get("pid")) != (me["host"], me["pid"]) and time.time() - cur.get("t", 0) < HB_STALE:
        log(f"rentq exit: another daemon owns the heartbeat ({cur.get('host')} pid {cur.get('pid')}, "
            f"{time.time() - cur.get('t', 0):.0f} s old){' at start' if first else ''}")
        sys.exit(0)
    C.save_json(HB, dict(me, t=time.time()))


def police(lane: str, cur: dict) -> None:
    """per-lane hard limit: SIGTERM the lane's process group (its trap / signal handler tears the box down),
    SIGKILL it KILL_GRACE s later.  The box's own reaper is the last backstop."""
    age = time.time() - cur["t"]
    pgid = cur["proc"].pid
    try:
        if age > cur["limit"] and not cur.get("termed"):
            log(f"!! {cur['tag']} on {lane}: past its hard limit ({cur['limit'] / 60:.0f} min) -- SIGTERM group {pgid}")
            os.killpg(pgid, signal.SIGTERM)
            cur["termed"] = time.time()
        elif cur.get("termed") and time.time() - cur["termed"] > KILL_GRACE:
            log(f"!! {cur['tag']} on {lane}: still alive {KILL_GRACE}s after SIGTERM -- SIGKILL group {pgid}; "
                f"run `{lane}run.py down`")
            os.killpg(pgid, signal.SIGKILL)
            cur["termed"] = time.time() + 1e9
    except ProcessLookupError:
        pass


# ------------------------------------------------------------------- run
def cmd_run(a) -> int:
    C.home()
    cfg = C.config()
    jp = jobs_path(a)
    if STOP.exists():
        log(f"STOP file present ({STOP}) -- delete it to start the daemon")
        return 1
    heartbeat(first=True)                                            # before touching the state file
    end = time.time() + a.hours * 3600
    S = C.load_json(STATE, {})
    for t, st in S.items():                                          # a previous daemon died mid-run
        if st.get("status") == "running":
            st["status"] = "pending"
            log(f"{t}: was 'running' in the state file -- pending again (check `*run.py status` for leftovers)")
    C.save_json(STATE, S)
    lanes: dict = {"verda": None, "vast": None}
    bad: set = set()
    verda_dead = not cfg["verda"].get("enabled", True)
    vast_on = cfg["vast"].get("enabled", True)
    log(f"rentq start: window {a.hours} h, jobs {jp}, cap ${cfg['cap_usd']}/rental, "
        f"lanes verda={'on' if not verda_dead else 'off'} vast={'on' if vast_on else 'off'}")
    while True:
        heartbeat()
        for lane, cur in list(lanes.items()):
            if cur is None:
                continue
            rc = cur["proc"].poll()
            if rc is None:
                police(lane, cur)
                continue
            job, tag = cur["job"], cur["tag"]
            st = S.setdefault(tag, {})
            if lane == "verda":
                res = finish_verda(job, rc, st, cur["t"])
                if res == "fatal":
                    verda_dead = True
                    log(f"FATAL {tag}: verda failed for a non-capacity reason (credentials / key / balance) -- "
                        f"verda lane off; see runs/{tag}/verda.log")
                    res = "pending"
            else:
                res = finish_vast(job, rc, st, cur.get("offer"), bad, cur["t"])
            st["status"] = res
            st.setdefault("runs", []).append({"lane": lane, "rc": rc, "start": cur["t"], "end": time.time()})
            C.save_json(STATE, S)
            log(f"{ {'done': 'DONE', 'failed': 'FAILED'}.get(res, 'RETRY') } {tag} on {lane} rc={rc}")
            if res in ("done", "failed"):
                set_enabled(jp, tag, False)
            lanes[lane] = None
        stopping = STOP.exists() or time.time() > end
        if stopping and all(v is None for v in lanes.values()):
            log("rentq stop: " + ("STOP file" if STOP.exists() else "window over"))
            HB.unlink(missing_ok=True)
            return 0
        if not stopping:
            try:
                jobs = load_jobs(jp)
            except Exception as ex:                                  # noqa: BLE001  half-written file: next loop
                log(f"jobs file unreadable ({ex}); retry")
                jobs = []
            running = {cur["tag"] for cur in lanes.values() if cur}
            ready = [j for j in jobs if j.get("enabled", True) and j.get("tag") not in running
                     and S.get(j.get("tag"), {}).get("status") not in ("done", "failed", "invalid")
                     and all(S.get(d, {}).get("status") == "done" for d in j.get("after", []))]
            for lane in ("verda", "vast"):
                if lanes[lane] is not None or (lane == "verda" and verda_dead) or (lane == "vast" and not vast_on):
                    continue
                for j in [j for j in ready if lane in j and j["tag"] not in running]:
                    try:
                        files = validate(j)
                    except Exception as ex:                          # noqa: BLE001
                        S.setdefault(j.get("tag", "?"), {}).update(status="invalid", error=str(ex)[:300])
                        C.save_json(STATE, S)
                        log(f"INVALID {j.get('tag')}: {ex} -- fix it, then `rentq.py reset {j.get('tag')}`")
                        continue
                    try:
                        if lane == "verda":
                            av = verda_avail(j)
                            if not av:
                                break
                            spot, loc, it = av
                            log(f"LAUNCH {j['tag']} on verda {'spot' if spot else 'ON-DEMAND'} ({loc}, {it})")
                            pr, limit = launch_verda(j, files, spot, it)
                            lanes[lane] = {"tag": j["tag"], "job": j, "proc": pr, "t": time.time(), "limit": limit}
                        else:
                            o = vast_offer(j, bad)
                            if not o:
                                continue
                            log(f"LAUNCH {j['tag']} on vast offer {o['id']} machine {o.get('machine_id')} "
                                f"${o['dph_total']:.3f}/h")
                            pr, limit = launch_vast(j, files, o)
                            lanes[lane] = {"tag": j["tag"], "job": j, "proc": pr, "t": time.time(), "limit": limit,
                                           "offer": o["id"]}
                    except Exception as ex:                          # noqa: BLE001
                        log(f"{lane} poll error {type(ex).__name__}: {str(ex)[:160]}")
                        break
                    S.setdefault(j["tag"], {})["status"] = "running"
                    C.save_json(STATE, S)
                    running.add(j["tag"])
                    break
        time.sleep(a.poll)


def cmd_check(a) -> int:
    cfg = C.config()
    print(f"config: {C.config_path()}   state dir: {C.HOME}   cap ${cfg['cap_usd']}/rental")
    vc, xc = cfg["verda"], cfg["vast"]
    if vc.get("enabled", True):
        miss = [t for t in [vc["itype"]] + list(vc.get("alt_spot_itypes", [])) if not vc["prices"].get(t)]
        print(f"verda: itype {vc['itype']} prices {vc['prices']}" + (f"  !! no price for {miss}" if miss else ""))
        if not vc.get("image"):
            print("verda: !! image is empty")
    if xc.get("enabled", True):
        print(f"vast: hosts {xc['allowed_hosts']} machines {xc['allowed_machines']} avoid {xc['avoid_machines']} "
              f"any_host {xc['allow_any_host']} <= ${xc['max_usd_per_hour']}/h")
        if not (xc["allowed_hosts"] or xc["allowed_machines"] or xc["allow_any_host"]):
            print("vast: !! nothing is allow-listed -- the vast lane will never rent")
    creds = {"verda": bool(os.environ.get("VERDA_CLIENT_ID")) or (C.HOME / "verda.env").exists(),
             "vast": bool(os.environ.get("VAST_API_KEY")) or (C.HOME / "vast_api_key").exists(),
             "verda ssh key": (C.HOME / "verda_id_ed25519").exists()}
    print("credentials present (not read): " + ", ".join(f"{k}={'yes' if v else 'NO'}" for k, v in creds.items()))
    jp = jobs_path(a)
    bad = 0
    for j in load_jobs(jp):
        try:
            files = validate(j)
            mb = sum(q.stat().st_size for f in files for q in ([C.REPO / f] if (C.REPO / f).is_file()
                     else (C.REPO / f).rglob("*")) if q.is_file()) / 2 ** 20
            print(f"job {j['tag']}: OK  {len(files)} paths, {mb:.1f} MB, cap ${cap_of(j):.2f}, "
                  f"lanes {[k for k in ('verda', 'vast') if k in j]}, enabled {j.get('enabled', True)}")
        except Exception as ex:                                      # noqa: BLE001
            bad += 1
            print(f"job {j.get('tag')}: INVALID  {ex}")
    return 1 if bad else 0


def cmd_status(a) -> int:
    S = C.load_json(STATE, {})
    hb = C.load_json(HB, None)
    if hb:
        print(f"daemon: {hb.get('host')} pid {hb.get('pid')}, heartbeat {time.time() - hb.get('t', 0):.0f} s ago")
    print(f"STOP file: {'present' if STOP.exists() else 'absent'}")
    for t, st in S.items():
        last = (st.get("runs") or [{}])[-1]
        print(f"{t:<24} {st.get('status', '?'):<8} runs {len(st.get('runs', []))}  last lane {last.get('lane')} "
              f"rc {last.get('rc')}  {st.get('error', '')}")
    return 0


def cmd_stop(a) -> int:
    C.home()
    STOP.touch()
    print(f"touched {STOP}: live lanes finish and tear down, nothing new launches; delete it before the next `run`")
    return 0


def cmd_reset(a) -> int:
    S = C.load_json(STATE, {})
    S.pop(a.tag, None)
    C.save_json(STATE, S)
    set_enabled(jobs_path(a), a.tag, True)
    print(f"{a.tag}: state cleared and re-enabled")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", default=None, help="jobs file (default $KDA_RENT_HOME/jobs.json)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run", help="the daemon (bills)")
    s.add_argument("--hours", type=float, default=24, help="launch nothing new after this window")
    s.add_argument("--poll", type=int, default=60, help="seconds between polls")
    sub.add_parser("check", help="offline validation of config + jobs")
    sub.add_parser("status", help="job states (offline)")
    sub.add_parser("stop", help="touch the STOP file")
    s = sub.add_parser("reset", help="clear a job's state and re-enable it")
    s.add_argument("tag")
    a = ap.parse_args()
    return globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())
