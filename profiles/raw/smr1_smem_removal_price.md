# smr1 report

**Valid:** True  
**Gates:** V1 ok, V2 ok, V3 ok, V4 FAIL, V5 ok

**Structural path (primary pooled smem removal price): PARTIAL**  

## 8192:32:SA:SQ

Ladder rel tau vs the group's own j0 arm (same kernel), %; SE in ( ); j0 vs base = the probe's fixed overhead.

| group | j1 | j2 | j4 | d_full | p_wf C/wf | x H-INJ | pred j4 H-INJ | call | linear | j0 vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| DC | -0.51 (+0.12) | -1.88 (+0.13) | -3.79 (+0.14) | -3.67 | 0.270 ± 0.009 | 0.54 | -6.84 | BETWEEN | False | +2.11 |
| UW | -0.01 (+0.16) | -0.99 (+0.15) | -1.24 (+0.22) | -1.39 | 0.143 ± 0.017 | 0.32 | -4.28 | BETWEEN | True | +2.86 |
| RS | -0.42 (+0.16) | -1.34 (+0.18) | -2.50 (+0.21) | -2.47 | 0.281 ± 0.020 | 0.56 | -4.38 | BETWEEN | True | +3.66 |
| SC | +0.10 (+0.19) | -0.73 (+0.17) | -1.27 (+0.15) | -1.25 | 0.160 ± 0.017 | 0.63 | -1.98 | BETWEEN | False | +2.04 |

pooled p_wf = 0.220 ± 0.008 C / wf -> **PARTIAL**

A/A +0.09 % (+0.16) ok True

SPIN: SPN: +0.14 % (+0.13) pred -1.93 -> MODEL-HIT; SPL: -0.12 % (+0.10) pred -0.30 -> MODEL-HIT; SPB: -0.09 % (+0.13) pred -2.23 -> MODEL-HIT

## 8192:16c:SA:CP

Ladder rel tau vs the group's own j0 arm (same kernel), %; SE in ( ); j0 vs base = the probe's fixed overhead.

| group | j1 | j2 | j4 | d_full | p_wf C/wf | x H-INJ | pred j4 H-INJ | call | linear | j0 vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| DC | -0.37 (+0.22) | -0.91 (+0.21) | -2.33 (+0.27) | -2.13 | 0.168 ± 0.017 | 0.33 | -6.41 | BETWEEN | True | +1.33 |
| UW | -0.65 (+0.19) | -1.01 (+0.18) | -3.07 (+0.20) | -2.82 | 0.310 ± 0.019 | 0.70 | -4.01 | BETWEEN | False | +1.20 |
| RS | -0.79 (+0.24) | -0.82 (+0.20) | -2.12 (+0.24) | -2.05 | 0.248 ± 0.025 | 0.50 | -4.10 | BETWEEN | True | +2.41 |
| SC | -0.73 (+0.27) | -1.35 (+0.27) | -1.24 (+0.23) | -1.51 | 0.208 ± 0.028 | 0.87 | -1.73 | H-INJ | False | +1.15 |

pooled p_wf = 0.228 ± 0.011 C / wf -> **PARTIAL**

A/A +0.22 % (+0.19) ok True

SPIN: SPN: -0.20 % (+0.21) pred -1.40 -> MODEL-HIT; SPL: +0.68 % (+0.20) pred -0.22 -> MODEL-HIT; SPB: -0.55 % (+0.26) pred -1.61 -> MODEL-HIT

## 8192:32:SA:SQ#2

Ladder rel tau vs the group's own j0 arm (same kernel), %; SE in ( ); j0 vs base = the probe's fixed overhead.

| group | j1 | j2 | j4 | d_full | p_wf C/wf | x H-INJ | pred j4 H-INJ | call | linear | j0 vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| DC | -1.37 (+0.10) | -2.03 (+0.13) | -3.71 (+0.17) | -3.99 | 0.293 ± 0.010 | 0.58 | -6.84 | BETWEEN | False | +2.15 |
| UW | -0.72 (+0.18) | -1.28 (+0.18) | -1.79 (+0.20) | -2.02 | 0.208 ± 0.017 | 0.47 | -4.28 | BETWEEN | True | +3.23 |
| RS | -1.07 (+0.13) | -1.59 (+0.14) | -3.05 (+0.17) | -3.16 | 0.359 ± 0.016 | 0.72 | -4.38 | BETWEEN | False | +3.44 |
| SC | -0.69 (+0.16) | -0.87 (+0.18) | -1.59 (+0.14) | -1.65 | 0.213 ± 0.017 | 0.83 | -1.98 | H-INJ | True | +2.15 |

pooled p_wf = 0.271 ± 0.007 C / wf -> **LIVE**

A/A +0.29 % (+0.16) ok True

SPIN: SPN: +0.08 % (+0.14) pred -1.93 -> MODEL-HIT; SPL: -0.34 % (+0.14) pred -0.30 -> MODEL-HIT; SPB: -0.40 % (+0.14) pred -2.23 -> MODEL-HIT

## Correctness (R rows)

- 8192:32:R:SQ: bitwise {'SPN': True, 'SPL': True, 'SPB': True}, self {'': True, 'SPN': True, 'SPL': True, 'SPB': True, 'k8': True}, vs k8 base: O 1.013/1.019 S 0.945/0.935, SPN: O 1.013/1.019 S 0.945/0.935, SPL: O 1.013/1.019 S 0.945/0.935, SPB: O 1.013/1.019 S 0.945/0.935
- 8192:16c:R:CP: bitwise {'SPN': True, 'SPL': True, 'SPB': True}, self {'': True, 'SPN': True, 'SPL': True, 'SPB': True, 'k8': True}, vs k8 base: O 1.003/1.024 S 0.923/0.961, SPN: O 1.003/1.024 S 0.923/0.961, SPL: O 1.003/1.024 S 0.923/0.961, SPB: O 1.003/1.024 S 0.923/0.961

## Run level: SPB vs base (gap 150 primary)

| cell | r150 | r0 | pred | A/A 150 / 0 | bitwise |
|---|---:|---:|---:|---|---|
| tp:8192:32 | 0.99697 | 0.99386 | 0.9955 | 1.00001 / 1.0 | True |
| tp:8192:16c | 0.99595 | 0.99595 | 0.9952 | 1.00803 / 1.00408 | True |
| tp:2048:32 | 1.00423 | 0.99145 | 0.9955 | None / None | True |
| tp:32768:32 | 0.99785 | 0.99758 | 0.9955 | None / None | True |
| tp:16384:16c | 0.99768 | 0.99882 | 0.9952 | None / None | True |
| tp:16384:32 | 0.99735 | 0.99832 | 0.9955 | None / None | True |

**run geomean 0.9983346762082707 over 6 cells, worst 1.00423 -> KEEP**  
blocked bits []
