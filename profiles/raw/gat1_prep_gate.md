# gat1 report

**Reading:** INCONCLUSIVE (primary row missing / invalid)  
**Next lever:** none until the primary row is valid  
**d-slope (SA SQ):** 0.6210114285714281 -> GATE ON THE k=5 CRITICAL CYCLE (slope >= 0.6): early RFREE / gate removal is worth pricing as a build

## 8192:16c:R:CP (cp2SJ full run) valid True, rule class None, nearest Bp, model miss False
gates: V1 ok, V2 ok, V3 ok, V4 ok, V5 ok, V6 ok
| point | tau cyc | tau / K5 | C cyc / rec / SM | wall / twin | GHz |
|---|---:|---:|---:|---:|---:|
| K5 | 17965 | 1.000 | 3595 | 0.9985 | 1.700 |
| S1 | 9123 | 0.508 | 9123 | 1.9441 | 1.810 |
| D1000 | 17959 | 1.000 | 3583 | 1.0040 | 1.702 |
| S3 | 16321 | 0.908 | 4970 | 1.2411 | 1.752 |
| S2 | 13093 | 0.729 | 6270 | 1.4372 | 1.778 |
| D2000 | 17950 | 0.999 | 3608 | 1.0259 | 1.702 |
| D500 | 18012 | 1.003 | 3592 | 0.9944 | 1.701 |
| S4 | 20677 | 1.151 | 4703 | 1.1874 | 1.742 |
stats: {"S1_over_K5": 0.5078, "d_slope_tau": -0.0161}
predicted: {"A": {"rms_z": 5.463, "G1_rel": 0.202, "S1_over_K5": 0.74, "H1_over_K5": 0.616, "d_slope": 0.085}, "B": {"rms_z": 4.425, "G1_rel": 0.076, "S1_over_K5": 0.706, "H1_over_K5": 0.657, "d_slope": 0.483}, "Bp": {"rms_z": 2.83, "G1_rel": 0.004, "S1_over_K5": 0.636, "H1_over_K5": 0.633, "d_slope": 0.4}}

## 8192:16c:SA:CP (cp2SJ server-alone (SRQH copy 2, CP binds on prep)) valid False, rule class Bp, nearest Bp, model miss False
gates: V1 FAIL, V2 ok, V3 ok, V4 ok, V5 ok, V6 ok
| point | tau cyc | tau / K5 | C cyc / rec / SM | wall / twin | GHz |
|---|---:|---:|---:|---:|---:|
| K5 | 17510 | 1.000 | 3514 | 0.9996 | 1.785 |
| S1 | 8894 | 0.508 | 8894 | 2.0197 | 1.839 |
| H1 | 8868 | 0.506 | 8868 | 2.0127 | 1.839 |
| D1000 | 17516 | 1.000 | 3518 | 1.0255 | 1.776 |
| S3 | 16044 | 0.916 | 4883 | 1.2853 | 1.806 |
| S2 | 12898 | 0.737 | 6179 | 1.5056 | 1.826 |
| H2 | 12745 | 0.728 | 6100 | 1.4796 | 1.823 |
| D2000 | 17831 | 1.018 | 3585 | 1.0494 | 1.781 |
| D500 | 17537 | 1.002 | 3512 | 1.0108 | 1.776 |
| S4 | 20196 | 1.153 | 4613 | 1.2192 | 1.802 |
stats: {"G1_rel": 0.0029, "G1": 25.9, "S1_over_K5": 0.508, "H1_over_K5": 0.5065, "d_slope_tau": 0.161}
predicted: {"A": {"rms_z": 5.22, "G1_rel": 0.202, "S1_over_K5": 0.74, "H1_over_K5": 0.616, "d_slope": 0.085}, "B": {"rms_z": 4.2, "G1_rel": 0.076, "S1_over_K5": 0.706, "H1_over_K5": 0.657, "d_slope": 0.483}, "Bp": {"rms_z": 2.795, "G1_rel": 0.004, "S1_over_K5": 0.636, "H1_over_K5": 0.633, "d_slope": 0.4}}

## 8192:32:R:DX (H32 full run, copy 1) valid True, rule class None, nearest Bp, model miss False
gates: V1 ok, V2 ok, V3 ok, V4 ok, V5 ok, V6 ok
| point | tau cyc | tau / K5 | C cyc / rec / SM | wall / twin | GHz |
|---|---:|---:|---:|---:|---:|
| K5 | 18243 | 1.000 | 3663 | 1.0091 | 1.715 |
| S1 | 10228 | 0.561 | 10228 | 2.4091 | 1.822 |
| D1000 | 18982 | 1.041 | 3810 | 1.0296 | 1.722 |
| S3 | 18453 | 1.012 | 5556 | 1.3989 | 1.773 |
| S2 | 14501 | 0.795 | 6962 | 1.6849 | 1.796 |
| D2000 | 19480 | 1.068 | 3903 | 1.0560 | 1.722 |
| D500 | 18627 | 1.021 | 3720 | 1.0200 | 1.719 |
| S4 | 23673 | 1.298 | 5462 | 1.3472 | 1.764 |
stats: {"S1_over_K5": 0.5606, "d_slope_tau": 0.6126}
predicted: {"A": {"rms_z": 3.646, "G1_rel": 0.176, "S1_over_K5": 0.74, "H1_over_K5": 0.629, "d_slope": 0.536}, "B": {"rms_z": 2.688, "G1_rel": 0.063, "S1_over_K5": 0.711, "H1_over_K5": 0.669, "d_slope": 0.397}, "Bp": {"rms_z": 1.897, "G1_rel": 0.002, "S1_over_K5": 0.647, "H1_over_K5": 0.645, "d_slope": 0.318}}

## 8192:32:R:SQ (H32 full run, SRQH route) valid True, rule class None, nearest Bp, model miss False
gates: V1 ok, V2 ok, V3 ok, V4 ok, V5 ok, V6 ok
| point | tau cyc | tau / K5 | C cyc / rec / SM | wall / twin | GHz |
|---|---:|---:|---:|---:|---:|
| K5 | 17912 | 1.000 | 3630 | 0.9926 | 1.711 |
| S1 | 9155 | 0.511 | 9155 | 2.2429 | 1.815 |
| D1000 | 17815 | 0.995 | 3588 | 0.9951 | 1.712 |
| S3 | 16764 | 0.936 | 5032 | 1.3343 | 1.760 |
| S2 | 13248 | 0.740 | 6359 | 1.5902 | 1.784 |
| D2000 | 17937 | 1.001 | 3610 | 1.0216 | 1.715 |
| D500 | 17754 | 0.991 | 3587 | 0.9930 | 1.710 |
| S4 | 21202 | 1.184 | 4883 | 1.2629 | 1.755 |
stats: {"S1_over_K5": 0.5111, "d_slope_tau": 0.0346}
predicted: {"A": {"rms_z": 5.123, "G1_rel": 0.202, "S1_over_K5": 0.74, "H1_over_K5": 0.616, "d_slope": 0.085}, "B": {"rms_z": 4.083, "G1_rel": 0.076, "S1_over_K5": 0.706, "H1_over_K5": 0.657, "d_slope": 0.483}, "Bp": {"rms_z": 2.514, "G1_rel": 0.004, "S1_over_K5": 0.636, "H1_over_K5": 0.633, "d_slope": 0.4}}

## 8192:32:SA:DX (H32 server-alone, copy 1 (ilp1's calibration program)) valid False, rule class Bp, nearest Bp, model miss False
gates: V1 FAIL, V2 ok, V3 ok, V4 ok, V5 ok, V6 ok
| point | tau cyc | tau / K5 | C cyc / rec / SM | wall / twin | GHz |
|---|---:|---:|---:|---:|---:|
| K5 | 17876 | 1.000 | 3584 | 1.0040 | 1.771 |
| S1 | 10173 | 0.569 | 10173 | 2.5045 | 1.840 |
| H1 | 10085 | 0.564 | 10085 | 2.4932 | 1.840 |
| D1000 | 18508 | 1.035 | 3721 | 1.0210 | 1.771 |
| S3 | 18539 | 1.037 | 5595 | 1.4361 | 1.811 |
| S2 | 14502 | 0.811 | 6967 | 1.7185 | 1.823 |
| H2 | 14400 | 0.806 | 6918 | 1.7035 | 1.825 |
| D2000 | 18979 | 1.062 | 3815 | 1.0471 | 1.777 |
| D500 | 18326 | 1.025 | 3677 | 1.0196 | 1.772 |
| S4 | 23591 | 1.320 | 5453 | 1.3652 | 1.804 |
stats: {"G1_rel": 0.0087, "G1": 88.0, "S1_over_K5": 0.5691, "H1_over_K5": 0.5642, "d_slope_tau": 0.5267}
predicted: {"A": {"rms_z": 3.405, "G1_rel": 0.176, "S1_over_K5": 0.74, "H1_over_K5": 0.629, "d_slope": 0.536}, "B": {"rms_z": 2.44, "G1_rel": 0.063, "S1_over_K5": 0.711, "H1_over_K5": 0.669, "d_slope": 0.397}, "Bp": {"rms_z": 1.79, "G1_rel": 0.002, "S1_over_K5": 0.647, "H1_over_K5": 0.645, "d_slope": 0.318}}

## 8192:32:SA:SQ (H32 server-alone, SRQH (the live H32 route's program)) valid False, rule class Bp, nearest Bp, model miss False
gates: V1 FAIL, V2 ok, V3 ok, V4 ok, V5 ok, V6 ok
| point | tau cyc | tau / K5 | C cyc / rec / SM | wall / twin | GHz |
|---|---:|---:|---:|---:|---:|
| K5 | 16289 | 1.000 | 3292 | 1.0086 | 1.760 |
| S1 | 8929 | 0.548 | 8929 | 2.4026 | 1.838 |
| H1 | 8883 | 0.545 | 8883 | 2.3983 | 1.839 |
| D1000 | 16972 | 1.042 | 3410 | 1.0326 | 1.768 |
| S3 | 16415 | 1.008 | 4924 | 1.4219 | 1.808 |
| S2 | 12961 | 0.796 | 6224 | 1.6950 | 1.819 |
| H2 | 12874 | 0.790 | 6186 | 1.6810 | 1.819 |
| D2000 | 17556 | 1.078 | 3548 | 1.0677 | 1.769 |
| D500 | 16693 | 1.025 | 3366 | 1.0208 | 1.765 |
| S4 | 20710 | 1.271 | 4770 | 1.3205 | 1.801 |
stats: {"G1_rel": 0.0052, "G1": 45.9, "S1_over_K5": 0.5482, "H1_over_K5": 0.5453, "d_slope_tau": 0.621}
predicted: {"A": {"rms_z": 4.009, "G1_rel": 0.202, "S1_over_K5": 0.74, "H1_over_K5": 0.616, "d_slope": 0.085}, "B": {"rms_z": 2.747, "G1_rel": 0.076, "S1_over_K5": 0.706, "H1_over_K5": 0.657, "d_slope": 0.483}, "Bp": {"rms_z": 1.582, "G1_rel": 0.004, "S1_over_K5": 0.636, "H1_over_K5": 0.633, "d_slope": 0.4}}

