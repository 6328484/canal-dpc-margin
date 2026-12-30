# Confirmation run: protocol fixed before the runs

Written and pushed on 30 December 2026, before any run with the seeds below was started.

**Reason.** The predictive controllers were tuned again, and the 1% equivalence limit was chosen, after the results on test seeds 11-30 were known.
This run repeats the comparison with everything frozen.

**Weeks.** Seeds 41-60, start days 120, 190 and 240 (60 weeks), roughness n0 = 0.030 and 0.038. None of these seeds has been used before.

**Controllers.** No network is trained again and no setting is changed.

| Pump flow | Controllers |
|---|---|
| continuous | policies `op_c*`, `arx06_c*`, `arx_c*`, `int03_c*`, `int_c*` (three training seeds each); `MPC_TOU@0.09@0.05`, `MPC_ARX@0.09@0.1`, `MPC2@0.12@0.1`; water balance `WB@6@0.05` |
| whole units | policies `op_u*`, `arx06_u*`, `arx_u*`, `int09_u*`, `int_u*`; `MPC2_ARX_rg@0.09@0.05`, `MPC2_TOU_r@0.09@0.02`; water balance `WB_u@3@0.1` |

The water-balance baseline (feedforward, observer, proportional level correction, no network, no tariff) is new. Its two parameters were chosen on tuning seeds 31 and 32 from
time constants of 2-32 h and observer gains of 0.02-0.25, and it is also run on seeds 11-30.

**Analysis.** As in `dpc/statistics_tables.py`: unit = seed, mean of three seasons and three training seeds, exact sign-flip test, Holm correction within each table,
95% t-interval, two one-sided tests with a limit of 1% of the operator policy's cost.

**Statements to be checked.**
1. Continuous flow: the operator policy has a lower mean cost than every other controller.
2. Whole units: operator policy and linear policy with a 6 cm margin are equivalent within 1%.
3. Whole units: rounded MPC on the linear model is not worse than the operator policy.
4. n0 = 0.038, continuous flow: MPC on the linear model has a lower mean cost than the operator policy.

All results are reported, whatever they are.
