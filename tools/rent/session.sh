#!/usr/bin/env bash
# One complete unattended Verda rental: wait for capacity -> take it -> push -> run -> pull -> DESTROY.
#
#   RENT_SCRIPT=tools/rent/examples/remote_e2e.sh RENT_BUNDLE_LIST=<file> BUDGET_USD=1.9 \
#       tools/rent/session.sh <tag> <wait-min> [KEY=VAL ...]
#
# rentq.py is the normal caller.  Env:
#   RENT_SCRIPT       repo-relative job script (run on the box from /root/fq/kda-b200 by tools/rent/remote_compat.sh)
#   RENT_BUNDLE_LIST  file with the repo-relative paths to ship
#   BUDGET_USD        dollars for the whole rental (default 0.50); converted to wall seconds at the configured price
#   RENT_VERDA_ITYPE / RENT_VERDA_SPOT   instance type and spot flag (defaults from the config)
#   PULL_TIMEOUT (400 s), TEARDOWN_RESERVE (75 s), SSH_FAIL_LIMIT (4)
# Exit: 0 ran (results in runs/<tag>/), 3 no capacity within <wait-min>, 5 push/launch failed, 1 other.
#
# THE BUDGET IS IN DOLLARS, not minutes: the payload deadline, the reaper and the poll loop all come off one
# number (price x meter start).  Any exit -- success, failure, signal -- runs `verdarun.py down`; the detached
# reaper armed inside `up` is the backstop if this shell itself is killed with SIGKILL.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO" || exit 1
VR=(python3 "$HERE/verdarun.py")
TAG=${1:?tag}; WAIT_MIN=${2:?wait-min}; shift 2
: "${RENT_SCRIPT:?RENT_SCRIPT}"; : "${RENT_BUNDLE_LIST:?RENT_BUNDLE_LIST}"
OUT="runs/$TAG"; mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
PRICE=$("${VR[@]}" price) || { log "no price for this instance type in the config -- not renting"; exit 1; }
BUDGET_USD=${BUDGET_USD:-0.50}
TEARDOWN_RESERVE=${TEARDOWN_RESERVE:-75}      # pull + delete round-trip after DONE: billed, so inside the budget
BUDGET_SEC=$(awk -v b="$BUDGET_USD" -v p="$PRICE" 'BEGIN{printf "%d", b/p*3600}')
log "budget \$$BUDGET_USD at \$$PRICE/h = ${BUDGET_SEC}s billed wall, of which ${TEARDOWN_RESERVE}s is teardown"
[ "$BUDGET_SEC" -gt $(( TEARDOWN_RESERVE + 180 )) ] || { log "budget too small"; exit 1; }

cleanup() {
    log "cleanup: destroying our instance (if any)"
    timeout 600 "${VR[@]}" down 2>&1 | tail -8 || true
}
trap cleanup EXIT
trap 'log "signal -- tearing down"; exit 130' INT TERM       # exit runs the EXIT trap exactly once

# Reaper = budget + 3 min grace, so it never fires on a healthy run; verdarun clamps it to config cap_usd.
MAX_MINUTES=$(( BUDGET_SEC / 60 + 3 ))
MAX_SPEND=$(awk -v b="$BUDGET_USD" 'BEGIN{printf "%.2f", b*1.5}')

# ---- grab: capacity comes and goes inside a minute, so acquisition + launch are one step
WAIT_END=$(( $(date +%s) + WAIT_MIN * 60 ))
got=0
while [ "$(date +%s)" -lt "$WAIT_END" ]; do
    timeout 900 "${VR[@]}" up --max-minutes "$MAX_MINUTES" --max-spend "$MAX_SPEND"
    rc=$?
    if [ $rc -eq 0 ]; then got=1; break; fi
    if [ $rc -eq 3 ]; then sleep 45; continue; fi     # no capacity / 503 with nothing created: the wait path
    log "!! up failed (rc=$rc) -- tearing down anything it adopted"
    exit 1
done
[ $got = 1 ] || { log "no capacity within ${WAIT_MIN} min"; exit 3; }
log "=== GOT IT -- launching payload ==="

T0=$("${VR[@]}" state started) || { log "no meter start in state"; exit 1; }
DEADLINE=$(( T0 + BUDGET_SEC - TEARDOWN_RESERVE ))
"${VR[@]}" push --bundle-list "$RENT_BUNDLE_LIST" || { log "!! push failed -- payload NOT launched"; exit 5; }
"${VR[@]}" launch --script "$RENT_SCRIPT" --deadline-epoch "$DEADLINE" "$@" || { log "!! launch failed"; exit 5; }
log "payload must finish by $(date -u -d @"$DEADLINE" +%H:%M:%S)Z ($(( DEADLINE - $(date +%s) ))s from now)"

# ---- wait.  probe: 0 done, 1 running, 2 unreachable.  N consecutive unreachable = spot reclaim: abandon now
# instead of paying to the deadline.
SSH_FAILS=0; SSH_FAIL_LIMIT=${SSH_FAIL_LIMIT:-4}
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    "${VR[@]}" probe; prc=$?
    if [ $prc -eq 0 ]; then log "remote finished with $(( DEADLINE - $(date +%s) ))s of budget to spare"; break; fi
    if [ $prc -eq 1 ]; then SSH_FAILS=0; else
        SSH_FAILS=$(( SSH_FAILS + 1 )); log "ssh unreachable ($SSH_FAILS/$SSH_FAIL_LIMIT)"
        if [ "$SSH_FAILS" -ge "$SSH_FAIL_LIMIT" ]; then
            log "!! box unreachable ${SSH_FAILS}x -- abandoning now instead of paying to the deadline"; break
        fi
    fi
    sleep 10
done
[ "$(date +%s)" -ge "$DEADLINE" ] && log "!! budget deadline reached -- pulling whatever exists"

log "pulling results into $OUT"
timeout "${PULL_TIMEOUT:-400}" "${VR[@]}" pull --dest "$OUT" 2>&1 | tail -2 || true
log "done; trap will destroy"
