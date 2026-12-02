#!/bin/bash
# Example job script: the full end-to-end B200 check (tools/remote_b200.sh): A timing + digest, B FP64
# precision (PREC=1), S same-box SOTA comparison (SOTA=1).  Needs stage/kda_b200_cache.tgz in the bundle
# (tools/precompile.py with CUTE_DSL_ARCH=sm_100a).  Outputs land in /root/fq/out -> runs/<tag>/.
export PREC=${PREC:-1} SOTA=${SOTA:-1}
exec bash /root/fq/kda-b200/tools/remote_b200.sh
