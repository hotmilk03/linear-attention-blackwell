"""RA-hybrid fork of flashinfer.kda_kernels.persistent (rah/pk49rh_fork.py; ra/pk48ra + P40_ RAH: servers make u / w).

FROZEN (U3, 12-06; ksc/plan/unify/U3_BUILD_NOTES.md section 4d, UNIFY_PLAN.md): no new levers here -- levers go into persistent/gen
(the one generator).  Never routed: routes.json / routes_old.json / the batch router never return an arm of this generator
(tests/test_router_arms.py section 3).  Loaded lazily: only a cph / cph0 world arm or a '<key>@cph' alias imports it (jit.generator;
tests/test_no_cph_import.py).  It stays because the P41_ word (CPMAP-SF / CPMAP-HF, O16, DEDUP: the CP-H worlds' load-balancing levers)
exists only here; full retirement waits for the P41_ port into persistent (U2b-A, ~160 template sites after U4; the user's decision).
Do not edit forward.py / kernel.py: their bytes key every precompiled kernel cache."""
