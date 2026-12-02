# tools/rent: rent a B200, run a job script, pull results, tear down

A small rental queue for running this repo on a rented NVIDIA B200, using your own provider accounts:

- **Verda** (ex-DataCrunch) lane, spot first: `session.sh` + `verdarun.py`
- **vast.ai** lane, allow-listed offers only: `vastrun.py`
- **`rentq.py`** is the daemon. It reads a jobs file, starts each job on whichever lane has capacity
  first (at most one live box per lane), and writes the results to `runs/<tag>/` (gitignored).

On the box the repo is unpacked at `/root/fq/kda-b200`. `remote_compat.sh` runs the job script from
there with `DEADLINE_EPOCH` set. Outputs written to `/root/fq/out` are pulled back. This is the layout
`tools/remote_b200.sh` expects.

## Setup

Everything account-specific lives outside the repo, in `$KDA_RENT_HOME` (default `~/.kda-b200-rent/`,
created with mode 700).

1. **Credentials.** The tool reads environment variables first, then files in `$KDA_RENT_HOME`
   (run `chmod 600` on them):
   - Verda: `VERDA_CLIENT_ID`, `VERDA_CLIENT_SECRET`, or `verda.env` containing those two `KEY=VALUE` lines.
   - vast.ai: `VAST_API_KEY`, or a file named `vast_api_key`.
2. **Config.** Copy `config.example.json` to `$KDA_RENT_HOME/config.json` (or to
   `tools/rent/config.json`, which is gitignored). Then set:
   - `cap_usd`
   - the Verda price table and image
   - your `protected_volumes`
   - on vast: `allowed_hosts` / `allowed_machines`, `avoid_machines` and `max_usd_per_hour`.

   With nothing allow-listed, the vast lane never rents.
3. **SSH keys.**
   - Verda: run `python3 tools/rent/verdarun.py keygen` and register the printed public key in the
     Verda console (SSH keys). The tool finds it by its public half, or you can list ids in
     `verda.ssh_key_ids`.
   - vast: nothing to do. Each run generates and registers a temporary key and removes it afterwards.
4. **Jobs.** Copy `jobs.example.json` to `$KDA_RENT_HOME/jobs.json`. Each job has these fields:
   - `remote`: a repo-relative script.
   - `bundle`: `"git"` (tracked files) or a list file of repo-relative paths.
   - `bundle_extra`: extra paths, such as `stage/kda_b200_cache.tgz` from `tools/precompile.py`.
   - `env`: environment variables passed to the script.
   - `cap_usd`, `after` (tags that must be done first), a `verda` section and/or a `vast` section.

   The bundle is built from the **working tree**: untracked files are only shipped if they are
   listed in `bundle_extra`.

## Commands

```bash
python3 tools/rent/rentq.py check                  # offline: config, jobs, bundle, bash -n
nohup python3 tools/rent/rentq.py run --hours 24 > ~/.kda-b200-rent/rentq.out 2>&1 &
python3 tools/rent/rentq.py status                 # offline
python3 tools/rent/rentq.py stop                   # graceful: live lanes finish and tear down
python3 tools/rent/rentq.py reset <tag>            # run a finished job again
python3 tools/rent/rentq.py --jobs other.json run  # another jobs file

python3 tools/rent/verdarun.py avail | status | down   # read-only / cleanup of OUR Verda instances
python3 tools/rent/vastrun.py search | status | down   # read-only / cleanup of OUR vast instances
```

Logs:
- daemon: `$KDA_RENT_HOME/rentq.log`
- each lane: `runs/<tag>/verda.log` or `runs/<tag>/vast.log`
- the box: `runs/<tag>/remote.log`

## Cost and safety

- Budgets are in dollars and become wall-clock limits at the configured $/h. A lane whose price is
  missing from the config never rents. `cap_usd` is a hard ceiling per rental.
- Every box gets a **detached reaper**: a separate process with a wall-clock deadline that destroys
  the box even if everything else dies. Verda uses `delete_permanently`, so the OS volume goes too.
  The Verda payload stops at the budget deadline, and the reaper fires 3 minutes after the budget.
- `down` only acts on instances this tool created (`verda_owned.json` / `vast_owned.json`). It is
  verified by listing instances until those ids are gone. A detached Verda OS volume left behind by
  a spot reclaim is deleted only if this tool named it and it is not listed in `protected_volumes`.
  Nothing else on the account is ever touched.
- The Verda deploy call is never retried. If it fails ambiguously, the box is adopted by its unique
  hostname and destroyed. The same applies on vast, using the instance's unique label.
- `rentq` takes a single-daemon heartbeat per `$KDA_RENT_HOME`. It honours a STOP file and disables
  a job once it is done or failed. Each lane has a hard limit: past it, its process group gets
  SIGTERM (which triggers teardown), then SIGKILL 10 minutes later.
- Never `kill -9` the daemon or a lane while a box is live. If it happens anyway, run
  `verdarun.py down` and `vastrun.py down`. The reapers are the last line of defence.

## Differences from the internal tool this was ported from

These were dropped because the end-to-end flow does not need them:
- H100-era profiling paths (ncu / bring-up scripts, tilelang compile-cache sync)
- the setmaxnreg / dynamic-smem preflight gates, which were TileLang-specific
- vast stop/reuse of warm boxes (`--stop`, `--reuse`, `--keep`)
- multi-job batching onto one vast box
- the rental lock file read by other tooling

Verda `down` used to delete every instance on the account. It now deletes only instances it created.
