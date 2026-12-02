"""Shared paths, account config, credentials and code bundling for tools/rent.

Everything account-specific (credentials, ssh keys, config, state, logs, the list of
instances this tool created) lives OUTSIDE the repo in $KDA_RENT_HOME
(default ~/.kda-b200-rent).  Nothing here talks to a provider.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import time

RENT = pathlib.Path(__file__).resolve().parent          # tools/rent
REPO = RENT.parents[1]                                  # repo root
HOME = pathlib.Path(os.environ.get("KDA_RENT_HOME", "~/.kda-b200-rent")).expanduser()

# Box layout, shared by both lanes and by tools/remote_b200.sh.
BOX_ROOT = "/root/fq"
BOX_NAME = "kda-b200"                                   # the repo is unpacked as /root/fq/kda-b200
BOX_REPO = f"{BOX_ROOT}/{BOX_NAME}"
BOX_OUT = f"{BOX_ROOT}/out"                             # pulled back to runs/<tag>/
BOX_LOG = f"{BOX_ROOT}/remote.log"                      # wrapper log, pulled as runs/<tag>/remote.log
WRAPPER = "tools/rent/remote_compat.sh"                 # repo-relative, always shipped

DEFAULTS = {
    "instance_label": "kda-b200",
    "cap_usd": 2.0,
    "verda": {
        "enabled": True,
        "itype": "1B200.30V",
        "prices": {},
        "spot_first": True,
        "spot_only": True,
        "alt_spot_itypes": [],
        "image": "",
        "disk_gb": 60,
        "location_codes": [],
        "ssh_key_ids": [],
        "protected_volumes": [],
        "refuse_if_any_live": True,
        "boot_timeout_s": 480,
    },
    "vast": {
        "enabled": True,
        "gpu_names": ["B200"],
        "allowed_hosts": [],
        "allowed_machines": [],
        "preferred_machines": [],
        "avoid_machines": [],
        "allow_any_host": False,
        "require_x86": True,
        "max_usd_per_hour": 9.0,
        "image": "pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel",
        "disk_gb": 60,
        "min_cuda": 12.8,
        "min_inet_down_mbps": 2000,
        "min_reliability": 0.98,
        "require_verified": True,
        "min_direct_ports": 2,
    },
}

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} {(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def die(msg: str, code: int = 1):
    log(f"!! {msg}")
    sys.exit(code)


def home() -> pathlib.Path:
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    return HOME


# ------------------------------------------------------------------ config
def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def config_path() -> pathlib.Path | None:
    for p in (HOME / "config.json", RENT / "config.json"):
        if p.exists():
            return p
    return None


_CFG = None


def config() -> dict:
    global _CFG
    if _CFG is None:
        p = config_path()
        if p is None:
            die(f"no config: copy tools/rent/config.example.json to {HOME}/config.json and edit it")
        _CFG = _merge(DEFAULTS, _strip(json.loads(p.read_text())))
    return _CFG


# ------------------------------------------------------------- credentials
def _warn_perms(p: pathlib.Path) -> None:
    try:
        if p.stat().st_mode & 0o077:
            log(f"WARNING: {p} is readable by group/others -- chmod 600 it")
    except OSError:
        pass


def verda_creds() -> tuple[str, str]:
    cid, sec = os.environ.get("VERDA_CLIENT_ID"), os.environ.get("VERDA_CLIENT_SECRET")
    if cid and sec:
        return cid.strip(), sec.strip()
    p = HOME / "verda.env"
    if not p.exists():
        die(f"no Verda credentials: set VERDA_CLIENT_ID / VERDA_CLIENT_SECRET or write them to {p}")
    _warn_perms(p)
    env = {}
    for line in p.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    try:
        return env["VERDA_CLIENT_ID"], env["VERDA_CLIENT_SECRET"]
    except KeyError:
        die(f"{p} must define VERDA_CLIENT_ID and VERDA_CLIENT_SECRET")
        raise


def vast_key() -> str:
    k = os.environ.get("VAST_API_KEY")
    if k:
        return k.strip()
    p = HOME / "vast_api_key"
    if not p.exists():
        die(f"no vast.ai key: set VAST_API_KEY or write it to {p}")
    _warn_perms(p)
    txt = p.read_text()
    m = re.search(r"\b[0-9a-f]{64}\b", txt)
    return m.group(0) if m else txt.strip()


# ------------------------------------------------------------------ owned
def load_json(p: pathlib.Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def save_json(p: pathlib.Path, obj) -> None:
    home()
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


# ------------------------------------------------------------------ bundle
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def check_tag(tag: str) -> str:
    if not TAG_RE.match(tag or ""):
        die(f"bad tag {tag!r}: use letters, digits, . _ - (max 64)")
    return tag


def run_dir(tag: str) -> pathlib.Path:
    d = REPO / "runs" / check_tag(tag)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _repo_rel(x: str) -> str:
    p = (REPO / x).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        raise ValueError(f"bundle path outside the repo: {x}") from None


def git_files() -> list[str]:
    r = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], capture_output=True)
    if r.returncode != 0:
        raise ValueError(f"git ls-files failed (is {REPO} a git checkout?): {r.stderr.decode()[:200]}")
    return [f for f in r.stdout.decode().split("\0") if f and (REPO / f).exists()]   # skip deleted-in-worktree


def bundle_files(job: dict) -> list[str]:
    """Repo-relative files to ship: bundle ("git" = tracked files, or a list file of
    whitespace-separated repo-relative paths) + bundle_extra + the job script + the wrapper.
    Raises ValueError on anything missing, so a bad bundle never reaches a paid box."""
    b = job.get("bundle", "git")
    if b == "git":
        files = git_files()
    else:
        lp = pathlib.Path(b).expanduser()
        lp = lp if lp.is_absolute() else REPO / lp
        if not lp.exists():
            raise ValueError(f"bundle list {b} not found")
        files = lp.read_text().split()
    extra = list(job.get("bundle_extra", [])) + [job["remote"], WRAPPER]
    for x in files + extra:
        if not (REPO / x).exists():
            raise ValueError(f"bundle file missing: {x}")
    return list(dict.fromkeys(_repo_rel(x) for x in files + extra))


def _skip(ti: tarfile.TarInfo):
    n = ti.name
    if "/__pycache__" in n or n.endswith(".pyc") or ".bak" in n.rsplit("/", 1)[-1]:
        return None
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = "root"
    return ti


def make_tar(files: list[str], out: pathlib.Path) -> pathlib.Path:
    """gzip tar with every file under kda-b200/ (unpacked into /root/fq on the box)."""
    with tarfile.open(out, "w:gz") as t:
        for f in files:
            t.add(str(REPO / f), arcname=f"{BOX_NAME}/{f}", recursive=True, filter=_skip)
    return out


def read_list(p: str) -> list[str]:
    return pathlib.Path(p).read_text().split()


def bash_syntax_ok(path: pathlib.Path) -> tuple[bool, str]:
    r = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    return r.returncode == 0, r.stderr.strip()[:200]
