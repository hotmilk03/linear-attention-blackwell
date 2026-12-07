#!/bin/bash
# phc2 (U2b candidate c, 12-05): the PH back end back=cp2 / cp2m (kda_b200/ph_cp2.py: CP-H's cp_compose2 on the PH layout + a
#   correction-only r5a_fused3x) vs the fused3 back end and the CP-H routes at H4 2K / 4K (ksc/plan/unify/U2B_C.md, section
#   "candidate (c) implementation"; PREREG results/phc2/PREREG_PHC2.md).  = e2e/remote_phc.sh with PHC_ROWS=bench/phc2.json and
#   PHC_TAG=phc2: (i) prof (11 arms: per-node device times of eager + graph replays, full / pass / back graphs in the same rounds)
#   -> /root/fq/out/phc2_prof.jsonl, (ii) ablation (2 rows, 13 steps, FP64 + --vs-den) -> /root/fq/out/phc2_A.jsonl.
#   Host-only change: the kernels are the phc cache's (stage/kda_b200_phc_cache.tgz, its source shas = this commit's generator files).
#   Box: PHC_REPO (default /root/fq/kda-phc2) = a copy of e2e-kda at this commit; deadline DEADLINE_EPOCH (default now + 360 s);
#   ~1.5 min as a phase after another one on a box with /root/vl.
# $0 (RTX 5090): PHC_MODE=dry PHC_PY=<venv python> bash e2e/remote_phc2.sh
export PHC_ROWS=${PHC_ROWS:-bench/phc2.json} PHC_TAG=${PHC_TAG:-phc2} PHC_REPO=${PHC_REPO:-/root/fq/kda-phc2}
exec bash "$(dirname "$0")/remote_phc.sh" "$@"
