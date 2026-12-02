#!/usr/bin/env python3
"""vast.ai driver: rent ONE allow-listed B200, push the bundle, run a job script, pull, destroy.

    vastrun.py search                       # read-only: offers the config allows, best first
    vastrun.py status | keys                # read-only: OUR instances / the account's ssh keys
    vastrun.py all --tag T --remote tools/rent/examples/remote_e2e.sh --bundle-list FILE \
                   [--offer ID] [--max-minutes 13 --remote-minutes 11 --max-spend 2.0] [--dry-run] [K=V ...]
    vastrun.py down                         # panic button: destroy every instance THIS tool created

Billing-safety contract (the account may be shared):
  * only offers the config allows are rented: vast.allowed_machines / vast.allowed_hosts (or allow_any_host),
    never vast.avoid_machines, gpu in vast.gpu_names, <= vast.max_usd_per_hour, worst case <= --max-spend;
  * every instance id is recorded in vast_owned.json the moment it exists; status/down/watchdog/reaper act on
    those ids only -- never on anyone else's instances;
  * a detached REAPER (own process session, key passed via its environment) destroys the box at
    --max-minutes + 2 even if this process is OOM-killed; an in-process watchdog does it at --max-minutes;
    destroy also runs in `finally` and on SIGINT/SIGTERM, and is VERIFIED by listing instances again;
  * a temporary ssh key is registered for the run and removed afterwards (only ids this tool recorded).
Exit codes: remote rc (0 = ok), 10 = offer unusable / box never opened ssh (try another offer),
11 = a live instance of ours already exists, 1 = other.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

BASE = "/api/v0"
KEY = C.HOME / "vast_id_ed25519"
OWNED = C.HOME / "vast_owned.json"
TEMP_KEYS = C.HOME / "vast_temp_keys.json"
RRC = "/root/fq/remote.rc"
T0 = time.time()
log, die = C.log, C.die
OFFER_FAIL, GUARD = 10, 11


def cfg() -> dict:
    return C.config()["vast"]


# --------------------------------------------------------------------- api
def api(method: str, path: str, body=None, tries: int = 6, _base: str = BASE):
    """One call.  Endpoints are migrating v0 -> v1; a deprecated one answers 410 naming its
    replacement, so follow it once.  429 = polled too fast: honour retry_after (losing a fresh box
    to a rate limit misread as 'never came up' has happened)."""
    url = "https://console.vast.ai" + _base + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": "Bearer " + C.vast_key(),
                                          "Content-Type": "application/json"})
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read().decode()
            return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:400]
            if e.code == 410 and "deprecated" in detail:
                m = re.search(r"Use (/api/v\d+)" + re.escape(path), detail)
                nb = m.group(1) if m else ("/api/v1" if _base == "/api/v0" else None)
                if nb and nb != _base:
                    log(f"api: {path} moved {_base} -> {nb}")
                    return api(method, path, body, tries, _base=nb)
            last = f"HTTP {e.code} {method} {path}: {detail}"
            if e.code == 429:
                try:
                    wait = float(json.loads(detail).get("retry_after", 5))
                except Exception:                                    # noqa: BLE001
                    wait = 5.0
                time.sleep(wait + 1)
                continue
            if 400 <= e.code < 500:
                break
        except Exception as e:                                       # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (i + 1))
    raise RuntimeError(last)


# ------------------------------------------------------------------ offers
X86 = ("amd64", "x86_64")


def offer_allowed(o: dict, avoid=frozenset(), max_dph: float | None = None) -> tuple[bool, str]:
    c = cfg()
    mid, hid = o.get("machine_id"), o.get("host_id")
    if o.get("gpu_name") not in c["gpu_names"]:
        return False, f"gpu {o.get('gpu_name')}"
    lim = min(float(c["max_usd_per_hour"]), max_dph or 1e9)
    if float(o.get("dph_total", 1e9)) > lim:
        return False, f"${o.get('dph_total')}/h > {lim}"
    if mid in set(c["avoid_machines"]) | set(avoid):
        return False, f"machine {mid} avoided"
    arch = o.get("cpu_arch")
    if mid in set(c["allowed_machines"]):
        ok = not (c["require_x86"] and arch and arch not in X86)        # pinned machine: reject only a known non-x86
    elif hid in set(c["allowed_hosts"]) or c["allow_any_host"]:
        ok = not c["require_x86"] or arch in X86                         # any machine of a host: x86 must be stated
    else:
        return False, f"host {hid} / machine {mid} not allow-listed"
    return (True, "") if ok else (False, f"cpu_arch {arch}")


def search(only_offer: int | None = None, avoid=frozenset(), max_dph: float | None = None) -> list[dict]:
    c = cfg()
    base = {"rentable": {"eq": True}, "num_gpus": {"eq": 1}, "gpu_name": {"in": list(c["gpu_names"])},
            "cuda_max_good": {"gte": float(c["min_cuda"])}, "disk_space": {"gte": int(c["disk_gb"])},
            # a slow link turns the whole rental into pip traffic (14 of 15.5 billed minutes, once)
            "inet_down": {"gte": int(c["min_inet_down_mbps"])},
            "reliability2": {"gte": float(c["min_reliability"])},
            "direct_port_count": {"gte": int(c["min_direct_ports"])},
            "dph_total": {"lte": min(float(c["max_usd_per_hour"]), max_dph or 1e9)},
            "order": [["dph_total", "asc"]], "type": "on-demand", "limit": 20}
    if c["require_verified"]:
        base["verified"] = {"eq": True}
    if only_offer is not None:
        scopes = [{"ask_contract_id": {"eq": int(only_offer)}}]
    else:
        scopes = ([{"host_id": {"eq": int(h)}} for h in c["allowed_hosts"]]
                  + [{"machine_id": {"eq": int(m)}} for m in c["allowed_machines"]]
                  + ([{}] if c["allow_any_host"] else []))
    offs = {}
    for sc in scopes:
        try:
            for o in api("PUT", "/search/asks/", {"q": dict(base, **sc)}).get("offers", []):
                offs[o["id"]] = o
        except Exception as ex:                                      # noqa: BLE001
            log(f"vast search {sc}: {type(ex).__name__} {str(ex)[:100]}")
    pref = set(c["preferred_machines"])
    out = [o for o in offs.values() if (only_offer is None or o["id"] == int(only_offer))
           and offer_allowed(o, avoid, max_dph)[0]]
    return sorted(out, key=lambda o: (o.get("machine_id") not in pref, round(o["dph_total"], 2),
                                      -o.get("dlperf", 0)))


def show_offers(offers: list[dict]) -> None:
    for o in offers:
        print(f"  offer {o['id']:>10}  host {o.get('host_id')} machine {o.get('machine_id')}  {o['gpu_name']:<6} "
              f"${o['dph_total']:.3f}/h  cuda {o.get('cuda_max_good')}  disk {round(o.get('disk_space', 0))}G  "
              f"down {round(o.get('inet_down', 0))}Mb  rel {o.get('reliability2', 0):.3f}  {o.get('geolocation')}")


# ---------------------------------------------------------------- ssh keys
def ensure_key() -> str:
    C.home()
    if not KEY.exists():
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-q", "-C", "kda-b200-rent", "-f", str(KEY)],
                       check=True)
        KEY.chmod(0o600)
        log(f"generated {KEY}")
    return (C.HOME / "vast_id_ed25519.pub").read_text().strip()


def _keys_rec(ids=None):
    if ids is None:
        return [str(x) for x in C.load_json(TEMP_KEYS, [])]
    C.save_json(TEMP_KEYS, ids)
    return ids


def register_key(pub: str) -> str | None:
    for k in api("GET", "/ssh/"):
        if k.get("public_key", "").strip().split()[:2] == pub.split()[:2]:
            log(f"ssh key already on the account (id {k['id']}) -- kept, not deleted later")
            return None
    api("POST", "/ssh/", {"ssh_key": pub})
    for k in api("GET", "/ssh/"):
        if k.get("public_key", "").strip().split()[:2] == pub.split()[:2]:
            kid = str(k["id"])
            _keys_rec(list(dict.fromkeys(_keys_rec() + [kid])))
            log(f"registered temporary ssh key id {kid}")
            return kid
    return None


def unregister_key(kid: str | None) -> None:
    if not kid or kid not in _keys_rec():
        return                                                         # only keys THIS tool registered
    try:
        api("DELETE", f"/ssh/{kid}/")
        log(f"removed temporary ssh key {kid}")
        _keys_rec([x for x in _keys_rec() if x != kid])
    except Exception as e:                                           # noqa: BLE001
        log(f"WARNING: could not remove ssh key {kid}: {e}")


def prune_keys() -> None:
    ids = _keys_rec()
    if not ids:
        return
    live = {str(k["id"]) for k in (api("GET", "/ssh/") or [])}
    for kid in ids:
        if kid in live:
            unregister_key(kid)
        else:
            _keys_rec([x for x in _keys_rec() if x != kid])


# -------------------------------------------------------------- instances
def instances() -> list[dict]:
    return api("GET", "/instances/").get("instances", [])


def owned_ids() -> set[int]:
    return {int(x) for x in C.load_json(OWNED, [])}


def own(iid: int) -> None:
    C.save_json(OWNED, sorted(owned_ids() | {int(iid)}))


def mine() -> list[dict]:
    ids = owned_ids()
    return [i for i in instances() if i.get("id") in ids]


def destroy(iid: int) -> None:
    if int(iid) not in owned_ids():
        log(f"REFUSING to destroy {iid}: not created by this tool")
        return
    try:
        api("DELETE", f"/instances/{iid}/", {})
        log(f"destroy requested for instance {iid}")
    except Exception as e:                                           # noqa: BLE001
        log(f"WARNING: destroy {iid} failed: {e}")


def destroy_verified(ids: set[int]) -> bool:
    ids = {int(x) for x in ids if x}
    if not ids:
        log("no instances of ours to destroy")
        return True
    for iid in sorted(ids):
        destroy(iid)
    for k in range(24):
        time.sleep(5)
        try:
            left = [i["id"] for i in instances() if i.get("id") in ids]
        except Exception as e:                                       # noqa: BLE001
            log(f"listing failed ({e}); retrying")
            continue
        if not left:
            log(f"verified: instance(s) {sorted(ids)} gone")
            return True
        if k % 6 == 5:
            for iid in left:
                destroy(iid)
    log(f"!! instance(s) still listed: {sorted(ids)} -- CHECK THE CONSOLE (reaper still armed)")
    return False


REAPER = r'''
import json,os,sys,time,urllib.request
iid=int(sys.argv[1]); kid=sys.argv[2]; time.sleep(float(sys.argv[3]))
key=os.environ["VAST_API_KEY"]
def call(m,p,b=None):
    for base in ("/api/v0","/api/v1"):
        r=urllib.request.Request("https://console.vast.ai"+base+p,data=(json.dumps(b).encode() if b is not None else None),
            headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"},method=m)
        try:
            return json.loads(urllib.request.urlopen(r,timeout=30).read() or "{}")
        except Exception:
            continue
for attempt in range(20):
    call("DELETE","/instances/%d/"%iid,{})
    time.sleep(15)
    st=call("GET","/instances/")
    if st is not None and not [i for i in st.get("instances",[]) if i.get("id")==iid]:
        print(time.strftime("%H:%M:%S"),"reaper: instance",iid,"gone",flush=True); break
    print(time.strftime("%H:%M:%S"),"reaper: still listed, attempt",attempt,flush=True)
if kid != "-":
    call("DELETE","/ssh/%s/"%kid)
'''


def arm_reaper(iid: int, kid: str | None, minutes: float) -> None:
    """Detached process (own session) that destroys the box after `minutes`, even if this process
    is OOM-killed.  Idempotent: destroying a destroyed instance is a no-op."""
    script = C.home() / "vast_reaper.py"
    script.write_text(REAPER)
    subprocess.Popen([sys.executable, str(script), str(iid), kid or "-", str(int(minutes * 60))],
                     env=dict(os.environ, VAST_API_KEY=C.vast_key()), start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=open(C.HOME / f"vast_reaper_{iid}.log", "a"),
                     stderr=subprocess.STDOUT)
    log(f"reaper armed: instance {iid} dies in {minutes:.0f} min even if this process does not survive")


def create(offer_id: int, label: str, pub: str) -> int:
    """onstart writes the key into authorized_keys too: account-key propagation alone once never opened ssh."""
    c = cfg()
    onstart = ("mkdir -p /root/.ssh && chmod 700 /root/.ssh\n"
               f"grep -qxF '{pub}' /root/.ssh/authorized_keys 2>/dev/null || echo '{pub}' >> /root/.ssh/authorized_keys\n"
               "chmod 600 /root/.ssh/authorized_keys\n")
    try:
        r = api("PUT", f"/asks/{offer_id}/", {"client_id": "me", "image": c["image"], "disk": int(c["disk_gb"]),
                                               "label": label, "runtype": "ssh", "onstart": onstart}, tries=1)
    except RuntimeError as e:
        # ambiguous failure: adopt anything carrying this run's unique label so it is destroyed, not leaked
        time.sleep(5)
        for i in instances():
            if i.get("label") == label and i.get("id") not in owned_ids():
                own(i["id"])
                log(f"create errored but instance {i['id']} carries our label -- adopted (will be destroyed)")
                destroy_verified({i["id"]})
        raise RuntimeError(f"create failed: {str(e)[:300]}") from None
    if not r.get("success") or not r.get("new_contract"):
        raise RuntimeError(f"create failed: {str(r)[:300]}")
    iid = int(r["new_contract"])
    own(iid)
    log(f"created instance {iid} from offer {offer_id} (label {label})")
    return iid


def endpoints(inst: dict) -> list[tuple[str, int, str]]:
    """(host, port, label): the direct port first (plain sshd, no proxy key propagation), then vast's proxy."""
    out = []
    ip = (inst.get("public_ipaddr") or "").strip()
    hp = ((inst.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
    if ip and hp:
        out.append((ip, int(hp), "direct"))
    if inst.get("ssh_host") and inst.get("ssh_port"):
        out.append((inst["ssh_host"], int(inst["ssh_port"]), "proxy"))
    return out


def wait_running(iid: int, timeout_s: int) -> dict:
    t, seen = time.time(), None
    while time.time() - t < timeout_s:
        for i in instances():
            if i["id"] == iid:
                st = (i.get("actual_status"), i.get("intended_status"), i.get("status_msg"))
                if st != seen:
                    log(f"instance {iid}: {st}")
                    seen = st
                if i.get("actual_status") == "running" and endpoints(i):
                    return i
        time.sleep(10)
    raise TimeoutError(f"instance {iid} never reached running in {timeout_s}s")


SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
            "-o", "IdentitiesOnly=yes", "-o", "PreferredAuthentications=publickey",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", "ConnectTimeout=15"]
KEY_REJECT_S = 70        # "Permission denied (publickey)" never fixes itself: give up on that box early


def ssh_base(inst: dict) -> list[str]:
    host, port, _ = inst["_ep"]
    return ["ssh", "-i", str(KEY), "-p", str(port), *SSH_OPTS, f"root@{host}"]


def ssh_ready(inst: dict, timeout_s: int) -> None:
    eps = endpoints(inst)
    if not eps:
        raise RuntimeError("no ssh endpoint on the instance record")
    t, last = time.time(), ""
    while time.time() - t < timeout_s:
        for ep in eps:
            inst["_ep"] = ep
            try:
                p = subprocess.run(ssh_base(inst) + ["echo ok"], capture_output=True, text=True, timeout=40)
            except subprocess.TimeoutExpired:
                last = f"{ep[2]}: client timeout"
                continue
            if p.returncode == 0 and "ok" in p.stdout:
                log(f"ssh is up via {ep[2]} ({ep[0]}:{ep[1]})")
                return
            last = f"{ep[2]}: rc={p.returncode} {(p.stderr or p.stdout).strip()[:160]}"
        log(f"ssh not yet: {last}")
        if "publickey" in last and time.time() - t > KEY_REJECT_S:
            raise TimeoutError(f"ssh key rejected for {KEY_REJECT_S}s ({last})")
        time.sleep(15)
    raise TimeoutError(f"ssh never came up ({last})")


FOLLOW = ("f={log}; n={off}; while :; do sz=$(stat -c %s $f 2>/dev/null || echo 0); "
          "if [ $sz -gt $n ]; then tail -c +$((n+1)) $f | head -c $((sz-n)); n=$sz; fi; "
          "if [ -s {rc} ]; then sz=$(stat -c %s $f); [ $sz -gt $n ] && tail -c +$((n+1)) $f | head -c $((sz-n)); "
          "echo; echo __RC__=$(cat {rc}); exit 0; fi; sleep 2; done")


def follow(inst: dict, timeout_s: int, max_drops: int = 12) -> int:
    """Stream the detached remote log, reconnecting after dropped ssh sessions; remote rc,
    124 on our deadline, 255 if ssh stays down max_drops times."""
    deadline, off, drops = time.time() + timeout_s, 0, 0
    while time.time() < deadline:
        p = subprocess.Popen(ssh_base(inst) + [FOLLOW.format(log=C.BOX_LOG, rc=RRC, off=off)],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        got, rrc = False, None
        for raw in p.stdout:                                         # type: ignore[union-attr]
            line = raw.decode(errors="replace").rstrip("\n")
            if line.startswith("__RC__="):
                rrc = int(line[7:].strip() or 1)
                continue
            off += len(raw)
            got = True
            print(f"[{(time.time() - T0) / 60:5.1f}m] B200| {line}", flush=True)
            if time.time() > deadline:
                p.kill()
                return 124
        p.wait()
        if rrc is not None:
            return rrc
        drops = 0 if got else drops + 1
        log(f"log follow dropped (ssh rc={p.returncode}); reconnecting ({drops}/{max_drops})")
        if drops >= max_drops:
            return 255
        time.sleep(10)
    return 124


# -------------------------------------------------------------------- all
def cmd_all(a) -> int:
    C.check_tag(a.tag)
    for kv in a.env:
        if "=" not in kv or not kv.split("=", 1)[0].isidentifier():
            die(f"bad env {kv!r}: use KEY=VALUE")
    files = C.read_list(a.bundle_list)
    for s in (a.remote, C.WRAPPER):
        ok, err = C.bash_syntax_ok(C.REPO / s)
        if not ok:
            die(f"bash -n {s}: {err}")
        if s not in files:
            die(f"{s} is not in the bundle list")
    cap = float(C.config()["cap_usd"])
    if a.max_spend > cap:
        die(f"--max-spend {a.max_spend} > config cap_usd {cap}")
    offers = search(a.offer, frozenset(a.avoid), a.max_dph)
    offers = [o for o in offers if o["id"] not in set(a.exclude)]
    if not offers:
        log(("offer %s is gone or not allowed by the config" % a.offer) if a.offer else "no allowed offer")
        return OFFER_FAIL
    show_offers(offers[:3])
    tar = C.make_tar(files, C.home() / f"vast_code_{a.tag}.tar.gz")
    log(f"bundle {tar.stat().st_size / 1024:.0f} KB, {len(files)} paths")
    pub = ensure_key()
    if a.dry_run:
        log("DRY RUN: would register a temp key, create the first offer above, push, run, pull, destroy")
        return 0
    live = [i["id"] for i in mine() if i.get("intended_status") != "stopped"]
    if live and not a.force:
        log(f"instance(s) of ours already live: {live} -- run `vastrun.py down` first (or --force)")
        return GUARD
    kid = register_key(pub)
    label = f"{C.config()['instance_label']}-{a.tag}-{int(T0)}"
    state = {"iid": None}
    stop = threading.Event()

    def teardown():
        destroy_verified({state["iid"]} if state["iid"] else set())
        unregister_key(kid)

    def watchdog():
        if stop.wait(a.max_minutes * 60):
            return
        log(f"WATCHDOG: {a.max_minutes} min reached -- destroying and exiting")
        teardown()
        os._exit(124)

    threading.Thread(target=watchdog, daemon=True).start()

    def bail(signum, _frame):
        log(f"signal {signum} -- destroying")
        teardown()
        os._exit(130)

    signal.signal(signal.SIGINT, bail)
    signal.signal(signal.SIGTERM, bail)
    rc, pick, inst, attempts = 1, None, None, 0
    try:
        for cand in offers:
            if cand["dph_total"] * a.max_minutes / 60 > a.max_spend:
                log(f"offer {cand['id']}: worst case ${cand['dph_total'] * a.max_minutes / 60:.2f} > "
                    f"--max-spend {a.max_spend}; stopping")
                break
            try:
                state["iid"] = create(cand["id"], label, pub)
            except Exception as ce:                                  # noqa: BLE001
                log(f"offer {cand['id']} unavailable ({str(ce)[-120:]}), next")
                continue
            pick = cand
            arm_reaper(state["iid"], kid, a.max_minutes + 2)
            try:
                ci = wait_running(state["iid"], a.boot_timeout)
                ssh_ready(ci, a.ssh_timeout)
                inst = ci
                break
            except (TimeoutError, RuntimeError) as se:
                attempts += 1
                log(f"offer {cand['id']} is a dead box ({se}); destroying it")
                destroy_verified({state["iid"]})
                state["iid"] = None
                if attempts > a.ssh_retries:
                    break
        if inst is None:
            log("no offer could be brought up")
            rc = OFFER_FAIL
            return rc
        log(f"picked offer {pick['id']} machine {pick.get('machine_id')} at ${pick['dph_total']:.3f}/h")
        host, port, _ = inst["_ep"]
        if subprocess.run(["scp", "-i", str(KEY), "-P", str(port), *SSH_OPTS, str(tar),
                           f"root@{host}:/root/code.tar.gz"], timeout=600).returncode != 0:
            raise RuntimeError("scp of the code bundle failed")
        env = " ".join(shlex.quote(kv) for kv in [f"RENT_SCRIPT={a.remote}"] + list(a.env))
        inner = (f"REMOTE_BUDGET={a.remote_minutes * 60} {env} bash {C.BOX_REPO}/{C.WRAPPER} "
                 f"> {C.BOX_LOG} 2>&1; echo $? > {RRC}")
        # idempotent detached launch: /root/remote.started makes a retry after a hung-but-delivered ssh a no-op
        launch = ("if [ -e /root/remote.started ]; then echo started; else "
                  f"touch /root/remote.started && mkdir -p {C.BOX_ROOT} && tar xzf /root/code.tar.gz -C {C.BOX_ROOT} && "
                  f"rm -f {C.BOX_LOG} {RRC} && touch {C.BOX_LOG} && "
                  f"{{ setsid nohup bash -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null & }} ; echo started; fi")
        started = False
        for attempt in range(4):
            try:
                r = subprocess.run(ssh_base(inst) + [launch], timeout=90, capture_output=True, text=True)
                if r.returncode == 0 and "started" in r.stdout:
                    started = True
                    break
                log(f"launch attempt {attempt + 1}: rc={r.returncode} {r.stderr.strip()[-120:]}")
            except subprocess.TimeoutExpired:
                log(f"launch attempt {attempt + 1}: ssh timed out -- retrying")
            time.sleep(10)
        if not started:
            raise RuntimeError("could not start the remote script")
        rc = follow(inst, timeout_s=a.remote_minutes * 60 + 120)
        log(f"remote rc={rc}")
        dest = C.run_dir(a.tag)
        ssh = " ".join(shlex.quote(c) for c in ["ssh", "-i", str(KEY), "-p", str(port), *SSH_OPTS])
        pr = subprocess.run(["rsync", "-az", "--timeout=120", "-e", ssh, f"root@{host}:{C.BOX_OUT}/", str(dest) + "/"],
                            timeout=900)
        subprocess.run(["scp", "-i", str(KEY), "-P", str(port), *SSH_OPTS, f"root@{host}:{C.BOX_LOG}",
                        str(dest / "remote.log")], timeout=120, capture_output=True)
        log(f"results pulled into {dest.relative_to(C.REPO)}" if pr.returncode == 0
            else "WARNING: rsync of results failed -- the streamed log is the record")
    except Exception as e:                                           # noqa: BLE001
        log(f"ERROR: {type(e).__name__}: {e}")
        rc = rc if rc not in (0,) else 1
    finally:
        stop.set()
        teardown()
        if pick:
            log(f"total wall {(time.time() - T0) / 60:.1f} min, ~${pick['dph_total'] * (time.time() - T0) / 3600:.2f}")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="read-only: allowed offers, best first")
    s.add_argument("--offer", type=int, default=None)
    for n in ("status", "keys", "down"):
        sub.add_parser(n)
    s = sub.add_parser("all", help="rent, run, pull, destroy (bills)")
    s.add_argument("--tag", required=True)
    s.add_argument("--remote", required=True, help="repo-relative job script")
    s.add_argument("--bundle-list", required=True, help="file of repo-relative paths (rentq writes it)")
    s.add_argument("--offer", type=int, default=None, help="rent only this offer id (must pass the config policy)")
    s.add_argument("--exclude", type=int, nargs="*", default=[], help="offer ids to skip")
    s.add_argument("--avoid", type=int, nargs="*", default=[], help="extra machine ids to avoid")
    s.add_argument("--max-dph", type=float, default=None, help="tighter $/h limit than the config")
    s.add_argument("--max-minutes", type=int, default=15, help="hard wall clock on the whole rental")
    s.add_argument("--remote-minutes", type=int, default=12, help="budget handed to the job script")
    s.add_argument("--max-spend", type=float, default=None, help="default and ceiling: config cap_usd")
    s.add_argument("--boot-timeout", type=int, default=900)
    s.add_argument("--ssh-timeout", type=int, default=210)
    s.add_argument("--ssh-retries", type=int, default=0, help="how many more boxes to try if ssh never opens")
    s.add_argument("--dry-run", action="store_true", help="search + bundle only; create nothing")
    s.add_argument("--force", action="store_true")
    s.add_argument("env", nargs="*", help="KEY=VALUE passed to the job script")
    a = ap.parse_args()
    if a.cmd == "search":
        show_offers(search(a.offer))
        return 0
    if a.cmd == "status":
        allv = instances()
        live = [i for i in allv if i.get("id") in owned_ids()]
        print(f"# {len(allv)} instance(s) on the account, {len(live)} created by this tool (others are never touched)")
        print(json.dumps([{k: i.get(k) for k in ("id", "label", "actual_status", "gpu_name", "dph_total",
                                                 "machine_id", "duration")} for i in live], indent=2))
        return 0
    if a.cmd == "keys":
        rec = set(_keys_rec())
        for k in api("GET", "/ssh/"):
            print(k["id"], "(temp, ours)" if str(k["id"]) in rec else "", k.get("public_key", "")[:60])
        return 0
    if a.cmd == "down":
        ok = destroy_verified({i["id"] for i in mine()})
        prune_keys()
        return 0 if ok else 2
    if a.max_spend is None:
        a.max_spend = float(C.config()["cap_usd"])
    if a.remote_minutes >= a.max_minutes:
        die("--remote-minutes must be below --max-minutes (the pull and teardown need time)")
    return cmd_all(a)


if __name__ == "__main__":
    sys.exit(main())
