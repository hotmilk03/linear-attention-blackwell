#!/usr/bin/env python3
"""Verda (ex-DataCrunch) driver: rent ONE B200 VM, push the bundle, launch, pull, destroy.

    verdarun.py keygen                     # once: make the ssh key, then register the .pub in the Verda console
    verdarun.py avail | price | status     # read-only
    verdarun.py up --max-minutes M --max-spend USD
    verdarun.py push --bundle-list FILE
    verdarun.py launch --script tools/rent/examples/remote_e2e.sh --deadline-epoch T [K=V ...]
    verdarun.py probe                      # rc 0 remote done, 1 still running, 2 unreachable
    verdarun.py pull --dest runs/<tag>
    verdarun.py down                       # delete OUR instances (+ their OS volumes), verify, stand the reaper down

tools/rent/session.sh strings these together with a teardown trap.  Safety contract:
  * every rental arms a detached REAPER (delete_permanently at a wall-clock deadline) before boot is awaited;
  * minutes are clamped to --max-spend at the configured $/h (no price in the config -> refuse to rent);
  * POST /instances is never retried; an ambiguous failure adopts the box by its unique hostname;
  * `down` touches only instances this tool created (verda_owned.json) and is not believed until
    GET /instances no longer lists them; orphaned OS volumes are deleted only if this tool named them
    and they are not in config verda.protected_volumes.
Tokens are minted per call (TTL 600 s): the call that must never fail on a stale token is `down`.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

BASE = "https://api.verda.com/v1"
STATE = C.HOME / "verda_state.json"
OWNED = C.HOME / "verda_owned.json"          # {"instances": [...], "volumes": [names]}
KEY = C.HOME / "verda_id_ed25519"
GONE = ("discontinued", "deleted")
log, die = C.log, C.die


def cfg() -> dict:
    return C.config()["verda"]


def itype() -> str:
    return os.environ.get("RENT_VERDA_ITYPE") or cfg()["itype"]


def spot() -> bool:
    return os.environ.get("RENT_VERDA_SPOT", "1" if cfg().get("spot_first", True) else "0") == "1"


def price(it: str | None = None, is_spot: bool | None = None) -> float:
    """$/h for (itype, spot) from config verda.prices.  A wrong price silently rescales every
    dollar budget downstream, so a missing row is an error, never a guess."""
    it = it or itype()
    is_spot = spot() if is_spot is None else is_spot
    row = cfg()["prices"].get(it) or {}
    p = row.get("spot" if is_spot else "on_demand")
    if not p:
        die(f"no {'spot' if is_spot else 'on_demand'} price for {it} in config verda.prices")
    return float(p)


# --------------------------------------------------------------------- api
def token() -> str:
    cid, sec = C.verda_creds()
    body = json.dumps({"grant_type": "client_credentials", "client_id": cid, "client_secret": sec}).encode()
    req = urllib.request.Request(f"{BASE}/oauth2/token", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["access_token"]


def api(method: str, path: str, body=None, tries: int = 5):
    # POST /instances is NOT idempotent: a retry after a transport error once rented a second
    # box (the 503s that followed were the capacity the first call had just taken).
    if method == "POST" and path == "/instances":
        tries = 1
    last = None
    for i in range(tries):
        try:
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(f"{BASE}{path}", data=data, method=method,
                                         headers={"Authorization": f"Bearer {token()}",
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read().decode()
            if not raw.strip():
                return {}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw.strip()       # POST /instances answers with a BARE uuid (not JSON)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code} {e.read().decode()[:300]}"
            if e.code < 500 and e.code != 429:
                raise RuntimeError(last) from None
        except Exception as e:                                       # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"{method} {path} failed after {tries}: {last}")


# ------------------------------------------------------------------- state
def load() -> dict:
    return C.load_json(STATE, {})


def save(**kw) -> None:
    d = load()
    d.update(kw)
    C.save_json(STATE, d)


def owned() -> dict:
    d = C.load_json(OWNED, {})
    return {"instances": list(d.get("instances", [])), "volumes": list(d.get("volumes", []))}


def own(instance: str | None = None, volume: str | None = None) -> None:
    d = owned()
    if instance and instance not in d["instances"]:
        d["instances"].append(instance)
    if volume and volume not in d["volumes"]:
        d["volumes"].append(volume)
    C.save_json(OWNED, d)


def disown(instances=(), volumes=()) -> None:
    d = owned()
    d["instances"] = [x for x in d["instances"] if x not in set(instances)]
    d["volumes"] = [x for x in d["volumes"] if x not in set(volumes)]
    C.save_json(OWNED, d)


def live_instances() -> list[dict]:
    return [i for i in api("GET", "/instances") if i.get("status") not in GONE]


# ------------------------------------------------------------------ reaper
REAPER = r'''
import json,os,sys,time,urllib.request
base="https://api.verda.com/v1"; iid=sys.argv[1]; deadline=float(sys.argv[2])
cid=os.environ["VERDA_CLIENT_ID"]; sec=os.environ["VERDA_CLIENT_SECRET"]
def tok():
    b=json.dumps({"grant_type":"client_credentials","client_id":cid,"client_secret":sec}).encode()
    r=urllib.request.Request(base+"/oauth2/token",data=b,headers={"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=30))["access_token"]
while time.time()<deadline:
    time.sleep(min(30,max(1,deadline-time.time())))
# past the deadline: delete, and keep trying -- a reaper that gives up is no reaper
for attempt in range(40):
    try:
        b=json.dumps({"action":"delete","id":[iid],"delete_permanently":True}).encode()
        r=urllib.request.Request(base+"/instances",data=b,method="PUT",
            headers={"Authorization":"Bearer "+tok(),"Content-Type":"application/json"})
        urllib.request.urlopen(r,timeout=60).read()
        r2=urllib.request.Request(base+"/instances",headers={"Authorization":"Bearer "+tok()})
        live=[x for x in json.load(urllib.request.urlopen(r2,timeout=60))
              if x.get("id")==iid and x.get("status") not in ("discontinued","deleted")]
        print(time.strftime("%H:%M:%S"),"delete attempt",attempt,"live",len(live),flush=True)
        if not live: break
    except Exception as e:
        print(time.strftime("%H:%M:%S"),"reaper error",type(e).__name__,flush=True)
    time.sleep(15)
'''


def arm_reaper(iid: str, minutes: float) -> None:
    """Detached hard kill that outlives this process (and session.sh).  Credentials reach it
    through its environment, never through argv or a file in the repo."""
    script = C.home() / "verda_reaper.py"
    script.write_text(REAPER)
    deadline = time.time() + minutes * 60
    cid, sec = C.verda_creds()
    p = subprocess.Popen([sys.executable, str(script), iid, str(deadline)],
                         env=dict(os.environ, VERDA_CLIENT_ID=cid, VERDA_CLIENT_SECRET=sec),
                         stdout=open(C.HOME / f"verda_reaper_{iid[:8]}.log", "w"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    save(reaper_pid=p.pid, reaper_deadline=deadline)
    log(f"reaper armed: instance {iid} is deleted in {minutes:.0f} min even if this process dies (pid {p.pid})")


def stand_down_reaper(pid: int | None) -> None:
    if not pid:
        return
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            if b"verda_reaper" not in f.read():
                return                                    # pid reused by something else: leave it
    except OSError:
        pass
    try:
        os.kill(pid, 15)
        log(f"reaper {pid} stood down")
    except ProcessLookupError:
        pass


# -------------------------------------------------------------- operations
def avail(it: str, is_spot: bool) -> list[str]:
    """Locations with `it` in stock.  Spot is a DIFFERENT inventory, not a price on the same one."""
    locs = cfg().get("location_codes") or []
    out = []
    for loc in api("GET", "/instance-availability" + ("?is_spot=true" if is_spot else "")):
        if it in loc.get("availabilities", []) and (not locs or loc["location_code"] in locs):
            out.append(loc["location_code"])
    return out


def cmd_avail(a) -> int:
    it, sp = itype(), spot()
    got = avail(it, sp)
    print(f"{it} {'spot' if sp else 'on-demand'}: {', '.join(got) if got else 'not available'}")
    bal = api("GET", "/balance")
    print(f"balance: {bal.get('amount')} {bal.get('currency')}   price {price()}/h")
    return 0 if got else 3


def cmd_price(a) -> int:
    print(price())
    return 0


def cmd_state(a) -> int:
    v = load().get(a.field)
    if v is None:
        return 1
    print(int(v) if isinstance(v, float) else v)
    return 0


def cmd_status(a) -> int:
    ids = set(owned()["instances"])
    allv = api("GET", "/instances")
    mine = [i for i in allv if i.get("id") in ids]
    print(f"# {len(allv)} instance(s) on the account, {len(mine)} created by this tool (others are never touched)")
    print(json.dumps([{k: i.get(k) for k in ("id", "hostname", "instance_type", "status", "ip", "location",
                                             "price_per_hour", "created_at")} for i in mine], indent=2))
    return 0


def cmd_keygen(a) -> int:
    C.home()
    if not KEY.exists():
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-q", "-C", "kda-b200-rent", "-f", str(KEY)],
                       check=True)
        KEY.chmod(0o600)
    print(f"public key ({KEY}.pub) -- register it in the Verda console (SSH keys):")
    print((C.HOME / "verda_id_ed25519.pub").read_text().strip())
    return 0


def key_ids() -> list[str]:
    if cfg().get("ssh_key_ids"):
        return list(cfg()["ssh_key_ids"])
    pubp = C.HOME / "verda_id_ed25519.pub"
    if not pubp.exists():
        die("no ssh key: run `verdarun.py keygen` and register the .pub on the Verda account")
    pub = pubp.read_text().split()
    for k in api("GET", "/ssh-keys"):
        if str(k.get("key", "")).split()[1:2] == pub[1:2]:
            return [k["id"]]
    die(f"{pubp} is not registered on the Verda account (not registered)")
    return []


CAPACITY = ("service_unavailable", "No capacity available", "Not enough resources")


def cmd_up(a) -> int:
    if not cfg().get("enabled", True):
        die("verda lane disabled in config")
    if not cfg().get("image"):
        die("config verda.image is empty")
    p = price()
    if not KEY.exists():
        die("no ssh key: run `verdarun.py keygen` first")
    live = live_instances()
    mine = [i["id"] for i in live if i["id"] in owned()["instances"]]
    if mine and not a.force:
        die(f"instance(s) created by this tool still live -- `down` first: {mine}")
    if live and cfg().get("refuse_if_any_live", True) and not a.force:
        die(f"{len(live)} live instance(s) on the account (verda.refuse_if_any_live) -- not renting")
    it, sp = itype(), spot()
    locs = avail(it, sp)
    if not locs:
        log(f"{it} ({'spot' if sp else 'on-demand'}) is not available right now")
        return 3
    minutes = a.max_minutes
    cap = a.max_spend / p * 60
    if minutes > cap:
        log(f"max-minutes {minutes} would cost ${minutes / 60 * p:.2f} > ${a.max_spend}; clamping to {cap:.0f} min")
        minutes = int(cap)
    if minutes < 3:
        die(f"budget buys only {minutes} min at ${p}/h -- not renting")
    label = C.config()["instance_label"]
    host = f"{label}-{int(time.time())}"                 # unique per rental: lets an ambiguous deploy be adopted
    vol = f"{host}-os"
    if vol in cfg().get("protected_volumes", []):
        die(f"volume name {vol} is protected")
    body = {"instance_type": it, "image": cfg()["image"], "location_code": locs[0],
            "hostname": host, "description": f"{label} rent tool", "ssh_key_ids": key_ids(),
            "is_spot": sp, "contract": "PAY_AS_YOU_GO", "pricing": "FIXED_PRICE",
            "os_volume": {"name": vol, "size": int(cfg().get("disk_gb", 60))}}
    log(f"deploying {it} {'spot' if sp else 'ON-DEMAND'} in {locs[0]} at ${p}/h, cap {minutes} min "
        f"(${minutes / 60 * p:.2f})")
    if a.dry_run:
        print(json.dumps(body, indent=2))
        return 0
    own(volume=vol)                                       # before POST: a reclaim orphan is still ours
    save(hostname=host, volume=vol, price=p, itype=it, spot=sp)
    try:
        res = api("POST", "/instances", body)
        iid = res if isinstance(res, str) else (res.get("id") or res.get("instance_id"))
    except RuntimeError as e:
        time.sleep(5)
        adopted = [i["id"] for i in api("GET", "/instances") if i.get("hostname") == host]
        for x in adopted:                                 # created despite the error: ours, kill on schedule
            own(instance=x)
            arm_reaper(x, minutes)
            save(iid=x, started=time.time(), minutes=minutes)
        if adopted:
            die(f"deploy errored ({str(e)[:120]}) but created {adopted} -- adopted; `down` will delete it")
        if any(s in str(e) for s in CAPACITY):
            log(f"capacity error with no instance created -- wait path ({str(e)[:120]})")
            return 3
        die(f"deploy failed: {str(e)[:300]}")
        return 1
    if not iid:
        die(f"deploy returned no id: {json.dumps(res)[:300]}")
    own(instance=iid)
    log(f"instance {iid}")
    arm_reaper(iid, minutes)                              # BEFORE waiting for boot: a box that never boots still bills
    save(iid=iid, started=time.time(), minutes=minutes)

    ip, seen = "", ""
    deadline = time.time() + a.boot_timeout
    while time.time() < deadline:
        cur = next((i for i in api("GET", "/instances") if i["id"] == iid), None)
        if cur:
            st = cur.get("status", "?")
            if st != seen:
                log(f"status: {st}")
                seen = st
            ip = cur.get("ip") or ""
            if st == "running" and ip:
                break
            if st in ("error",) + GONE:
                die(f"instance entered {st}")
        time.sleep(10)
    else:
        die(f"not running after {a.boot_timeout}s -- reaper still armed")
    log(f"running at {ip}")
    save(ip=ip)
    sdl = time.time() + 300                               # ssh comes up a little after "running"
    while time.time() < sdl:
        try:
            r = subprocess.run(ssh_cmd(ip, "echo ok && nvidia-smi --query-gpu=name --format=csv,noheader"),
                               capture_output=True, text=True, timeout=60)
            if r.returncode == 0 and "ok" in r.stdout:
                log(f"ssh ready -- {r.stdout.strip().splitlines()[-1]}")
                return 0
        except subprocess.TimeoutExpired:
            pass
        time.sleep(10)
    die("ssh never came up -- reaper still armed")
    return 1


SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
            "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15"]


def ssh_cmd(ip: str, remote: str) -> list[str]:
    return ["ssh", "-i", str(KEY), *SSH_OPTS, f"root@{ip}", remote]


def ip_or_die() -> str:
    return load().get("ip") or die("no ip in state (is a box up?)")


def cmd_ssh(a) -> int:
    return subprocess.run(ssh_cmd(ip_or_die(), a.remote)).returncode


def cmd_push(a) -> int:
    ip = ip_or_die()
    tar = C.make_tar(C.read_list(a.bundle_list), C.home() / "verda_code.tar.gz")
    log(f"bundle {tar.stat().st_size / 1024:.0f} KB")
    subprocess.run(["scp", "-i", str(KEY), *SSH_OPTS, str(tar), f"root@{ip}:/root/code.tar.gz"],
                   check=True, timeout=600)
    return subprocess.run(ssh_cmd(ip, f"mkdir -p {C.BOX_ROOT} && rm -rf {C.BOX_REPO} && "
                                      f"tar xzf /root/code.tar.gz -C {C.BOX_ROOT} && echo unpacked"),
                          timeout=300).returncode


def cmd_launch(a) -> int:
    """Start the wrapper DETACHED (setsid -f): an ssh that holds the pipe would die with us."""
    ip = ip_or_die()
    for kv in a.env:
        if "=" not in kv or not kv.split("=", 1)[0].isidentifier():
            die(f"bad env {kv!r}: use KEY=VALUE")
    env = " ".join(shlex.quote(kv) for kv in
                   [f"RENT_SCRIPT={a.script}", f"DEADLINE_EPOCH={a.deadline_epoch}"] + list(a.env))
    remote = (f"cd {C.BOX_ROOT} && rm -f {C.BOX_LOG} && setsid -f env {env} bash {C.BOX_REPO}/{C.WRAPPER} "
              f"> {C.BOX_LOG} 2>&1 < /dev/null; sleep 4; "
              f"if pgrep -f remote_compat.sh >/dev/null || grep -q 'REMOTE DONE' {C.BOX_LOG}; "
              f"then echo LAUNCHED; else echo 'NOT RUNNING'; fi")
    try:
        r = subprocess.run(ssh_cmd(ip, remote), capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log("!! launch ssh timed out")
        return 5
    print(r.stdout.strip())
    if "LAUNCHED" not in r.stdout:
        log(f"!! remote payload is not running ({r.stderr.strip()[-160:]})")
        return 5
    return 0


def cmd_probe(a) -> int:
    ip = load().get("ip")
    if not ip:
        return 2                                          # no box in state counts as unreachable, never as running
    try:
        if subprocess.run(ssh_cmd(ip, f"grep -q 'REMOTE DONE' {C.BOX_LOG}"), timeout=40,
                          capture_output=True).returncode == 0:
            return 0
        if subprocess.run(ssh_cmd(ip, "true"), timeout=25, capture_output=True).returncode == 0:
            return 1
    except subprocess.TimeoutExpired:
        pass
    return 2


def cmd_pull(a) -> int:
    ip = ip_or_die()
    dest = C.REPO / a.dest
    dest.mkdir(parents=True, exist_ok=True)
    ssh = " ".join(shlex.quote(x) for x in ["ssh", "-i", str(KEY), *SSH_OPTS])
    r = subprocess.run(["rsync", "-az", "--timeout=120", "-e", ssh, f"root@{ip}:{C.BOX_OUT}/", str(dest) + "/"])
    subprocess.run(["scp", "-i", str(KEY), *SSH_OPTS, f"root@{ip}:{C.BOX_LOG}", str(dest / "remote.log")],
                   timeout=60, capture_output=True)
    log(f"pulled into {dest.relative_to(C.REPO)} (rsync rc={r.returncode})")
    return r.returncode


def cmd_down(a) -> int:
    ids = set(owned()["instances"])
    inst = api("GET", "/instances")
    live = [i["id"] for i in inst if i.get("id") in ids and i.get("status") not in GONE]
    others = [i for i in inst if i.get("id") not in ids and i.get("status") not in GONE]
    if others:
        log(f"{len(others)} other live instance(s) on the account -- not ours, not touched")
    if not live:
        log("no instances of ours to delete")
    else:
        log(f"deleting {live} (delete_permanently -- their OS volumes go too)")
        api("PUT", "/instances", {"action": "delete", "id": live, "delete_permanently": True})
    for _ in range(40):
        left = [i["id"] for i in api("GET", "/instances") if i.get("id") in ids and i.get("status") not in GONE]
        if not left:
            if live:
                log("verified: none of our instances remain")
            break
        time.sleep(10)
    else:
        die(f"our instance(s) still present after delete: {left} -- CHECK THE CONSOLE", 2)
    disown(instances=[x for x in ids])
    # A spot reclaim removes the instance before delete_permanently reaches it and leaves the OS volume
    # detached -- and billed.  Delete detached volumes THIS tool named; never a protected one; report the rest.
    names = set(owned()["volumes"])
    protected = set(cfg().get("protected_volumes", []))
    vols = [v for v in api("GET", "/volumes") if v.get("status") not in ("deleted",)]
    orphans, present = [], set()
    for v in vols:
        nm = str(v.get("name", ""))
        if nm in names:
            present.add(nm)
        if nm in names and nm not in protected and v.get("status") == "detached" and not v.get("instance_id"):
            orphans.append(v["id"])
            log(f"orphaned OS volume of ours: {v['id']} {nm} {v.get('size')}GB -> deleting")
        elif nm in names:
            log(f"~~ our volume {nm} still {v.get('status')} (deleted with its instance; re-run `down` if it stays)")
    if orphans:
        api("PUT", "/volumes", {"action": "delete", "id": orphans, "is_permanent": True})
        for _ in range(12):
            time.sleep(10)
            left = [v["id"] for v in api("GET", "/volumes") if v["id"] in orphans and v.get("status") != "deleted"]
            if not left:
                log(f"verified: orphaned volume(s) deleted: {[o[:8] for o in orphans]}")
                break
        else:
            log(f"!! orphaned volume(s) still present: {left} -- CHECK THE CONSOLE")
    disown(volumes=[n for n in names if n not in present])
    st = load()
    if st.get("started"):
        mins = (time.time() - st["started"]) / 60
        log(f"total wall {mins:.1f} min, ~${mins / 60 * st.get('price', 0):.2f}")
    stand_down_reaper(st.get("reaper_pid"))
    try:
        bal = api("GET", "/balance")
        log(f"balance now {bal.get('amount')} {bal.get('currency')}")
    except RuntimeError:
        pass
    STATE.unlink(missing_ok=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("avail", "price", "status", "keygen", "probe", "down"):
        sub.add_parser(n)
    s = sub.add_parser("state", help="print one field of the session state (ip, started, iid, ...)")
    s.add_argument("field")
    s = sub.add_parser("up", help="rent one box (bills)")
    s.add_argument("--max-minutes", type=int, default=30)
    s.add_argument("--max-spend", type=float, default=None, help="default and ceiling: config cap_usd")
    s.add_argument("--boot-timeout", type=int, default=None)
    s.add_argument("--dry-run", action="store_true", help="print the deploy body; create nothing")
    s.add_argument("--force", action="store_true", help="skip the live-instance guards")
    s = sub.add_parser("push")
    s.add_argument("--bundle-list", required=True, help="file of repo-relative paths")
    s = sub.add_parser("launch")
    s.add_argument("--script", required=True, help="repo-relative job script")
    s.add_argument("--deadline-epoch", type=int, required=True)
    s.add_argument("env", nargs="*", help="KEY=VALUE passed to the job script")
    s = sub.add_parser("pull")
    s.add_argument("--dest", required=True, help="repo-relative destination, e.g. runs/<tag>")
    s = sub.add_parser("ssh")
    s.add_argument("remote", nargs="?", default="nvidia-smi")
    a = ap.parse_args()
    if a.cmd == "up":
        a.max_spend = min(a.max_spend or C.config()["cap_usd"], C.config()["cap_usd"])
        a.boot_timeout = a.boot_timeout or int(cfg().get("boot_timeout_s", 480))
    return globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())
