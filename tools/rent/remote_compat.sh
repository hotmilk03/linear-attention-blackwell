#!/bin/bash
# Box-side wrapper, identical on both lanes.  The bundle is unpacked at /root/fq/kda-b200; the job script writes
# its outputs to /root/fq/out (pulled back to runs/<tag>/); this wrapper's own log is /root/fq/remote.log.
# Env: RENT_SCRIPT     repo-relative job script (required)
#      DEADLINE_EPOCH  when the money runs out (Verda: set by session.sh from the meter start), or
#      REMOTE_BUDGET   seconds (vast: set by vastrun.py; 60 s of it are kept for the pull)
# Job scripts should cut their phases against DEADLINE_EPOCH; the `timeout` below is only the backstop
# (it signals the script's whole process group) so a wedged script cannot keep the box busy.
set -u
: "${RENT_SCRIPT:?RENT_SCRIPT}"
mkdir -p /root/fq/out
if [ -z "${DEADLINE_EPOCH:-}" ]; then
    DEADLINE_EPOCH=$(( $(date +%s) + ${REMOTE_BUDGET:-1200} - 60 ))
fi
export DEADLINE_EPOCH
LEFT=$(( DEADLINE_EPOCH - $(date +%s) ))
echo "rent wrapper: $RENT_SCRIPT (deadline in ${LEFT}s)"
cd /root/fq/kda-b200 || { echo "rent wrapper: no /root/fq/kda-b200"; echo "REMOTE DONE"; exit 1; }
timeout -k 30 $(( LEFT > 0 ? LEFT + 30 : 30 )) bash "$RENT_SCRIPT"
rc=$?
echo "rent wrapper: script rc=$rc"
echo "REMOTE DONE"
exit $rc
