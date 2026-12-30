# Training-model accuracy and safety margin in differentiable predictive control of a pumped irrigation canal

Simulator, training code, trained networks, configurations, seeds and **all single-run results** for the paper by Z. A. Abdujabborov and A. J. Seytov (submitted to *Archives of Control Sciences*).

A feedback policy for a pumped canal with four pools is trained offline through three models of different accuracy (integrator, identified linear model, causal neural operator) and tested in closed loop on a Saint-Venant simulator against several predictive controllers.

> The canal is a **simulated** plant of Amu-Zang type. Several parameters are assumptions (see [MODEL.md](MODEL.md)) and the model is not calibrated on field records. The results compare controllers on this plant; they do not predict the behaviour of the real canal and give no guarantee that level limits are kept.

## Reproduce the tables and tests (one minute, no training)

```bash
pip install -r requirements.txt
export PYTHONPATH=simulator:dpc
python3 dpc/statistics_tables.py     # all means, intervals, permutation tests, Holm correction, equivalence tests
python3 dpc/make_tables.py           # LaTeX tables   -> results/tables/
python3 dpc/make_figures.py          # figures        -> results/figures/
```

These scripts read only `results/`.

## Results

| File | Content |
|:--|:--|
| `results/runs.csv` | one line per controller, training seed, test week and roughness: cost J and its parts, energy bill, shortage, spill, level RMS, share of time outside the 12 cm band and the 15 cm limit, largest deviation, pump starts |
| `results/convergence.csv` | the same for other grids and time steps |
| `results/replay.json`, `results/replay_quantiles.json` | prediction error of each training model on the commands of its own policy |
| `results/closed_loop_error.json` | error between the training model and the plant when the same policy runs in closed loop on each (Table 2) |
| `results/numerical_checks.json` | level differences between grids, mass balance of the scheme, costs without sediment |
| `results/week.npz` | the week shown in Fig. 3 |

`week_set` is `tuning` (seeds 31, 32: choice of margins and observer gains), `test` (seeds 11-30) or `confirmation` (seeds 41-60, frozen settings, see [PROTOCOL.md](PROTOCOL.md)). Seeds 11-16 belong to the first version of the study; seeds 17-30 were added after the policies and their margins had been fixed. The predictive controllers were tuned again later, on the tuning weeks only (`MPC2_*`, and gains below 0.25 for `MPC_TOU`). The three weeks of one seed share random numbers, so the statistics use the **seed** as the independent unit.

### Controller names

| Name | Meaning |
|:--|:--|
| `op_c0`, `op_u0` | policy trained through the operator, margin 0; `c` continuous flow, `u` whole units; last digit = training seed (0, 1, 2) |
| `arx06_c0` | policy trained through the linear model with the band narrowed to 6 cm (margin 6 cm); `arx_` = margin 0, `09` = 3 cm, `03` = 9 cm |
| `int03_c0` | policy trained through the integrator, margin 9 cm |
| `opN_`, `arx06N_` | the same trained **without** random deviations of demand from the plan |
| `op300_`, `op1500_`, `opS1_`, `opS2_` | operator trained on 300 or 1500 trajectories, or with network seed 1 or 2 |
| `MPC_TOU@0.12@0.25` | MPC on the integrator: planning band 0.12 m (12 cm minus the margin), observer gain 0.25 |
| `MPC_ARX@...`, `MPC_OP@...` | MPC on the linear model, on the operator |
| `MPC_ARX_int` | integer-aware MPC on the linear model |
| `MPC2_*` | the same with the pump ramp limit over the whole horizon; `_r`: pump flow rounded before the observer uses it, `_rg`: and gate flows optimised again |
| `WB@tau@L`, `WB_u@tau@L` | water-balance feedforward, observer and proportional level correction, no network (`_u`: whole units); used: `WB@6@0.05`, `WB_u@3@0.1` |
| **MPC used in the paper** | `MPC_TOU@0.09@0.05`, `MPC_ARX@0.09@0.1`, `MPC2@0.12@0.1` (flat tariff), `MPC2_TOU_r@0.09@0.02`, `MPC2_ARX_rg@0.09@0.05` |
| `MPC`, `MPC_r`, `MPC_ARX_r` | earlier versions, kept for the record; the rounded ones gave the unrounded flow to the observer |
| `P`, `P_r` | local proportional control |

## Configuration

`config/config.json` lists all settings in one place: canal, pump, sediment, demand, tariff, cost weights, training of the operator and the policies, margin and files of every policy, settings of all predictive controllers, seeds, grids and statistics. It is written from the code by `python3 dpc/make_config.py`; `--check` tests that file and code agree. Sources of the physical values are in `MODEL.md`.

## Run the simulations again

```bash
export PYTHONPATH=simulator:dpc OMP_NUM_THREADS=1
# closed loop: <first seed>:<number of seeds> <controllers> <Manning n0>; writes res/*.json
python3 dpc/closed_loop.py 11:20 op_c0,op_c1,op_c2,MPC_TOU@0.09@0.05 0.03
python3 dpc/convergence.py           # other grids and time steps, writes conv/*.json
python3 dpc/collect.py               # res/, conv/ -> results/*.csv (replaces them by what is in res/ and conv/)
```

A policy week takes about 2 s, an MPC week 5-10 s, an integer-aware MPC week about 15 min on one core. The time limit of the integer-aware MPC depends on the speed of the machine, so its results are not exactly repeatable.

## Train again

```bash
python3 dpc/gen_flow.py 1 4000 data/f_a.npz ; python3 dpc/gen_flow.py 2 4000 data/f_b.npz
SEED=0 python3 dpc/train_operator.py data 7000 0 60               # operator
python3 dpc/linear_model.py                                       # least-squares linear model
python3 dpc/train_policy.py op  1 0 1000 0.12 networks/fnet_data16.pt op      # model, units, seed, iterations, band, weights, name
python3 dpc/train_policy.py arx 1 0 1000 0.06 - arx06
python3 dpc/on_policy_error.py                                    # Table 1, Fig. 1
python3 dpc/closed_loop_error.py                                  # Table 2
python3 dpc/numerical_checks.py                                   # level convergence, mass balance, sediment switched off
```

## Folders

`simulator/` Saint-Venant canal, sediment, pumps, demand, local control, integrator MPC · `dpc/` operator, policies, training, other MPC variants, evaluation, statistics · `networks/` trained operators (`fnet_*`), policies (`pol_*`) and the linear model (`arx.npz`) · `results/`

The simulator was developed for [canal-sediment-learning](https://github.com/6328484/canal-sediment-learning) and is copied here so that this repository is complete.

## Licence and citation

MIT (code), CC BY 4.0 (results and documentation). See `CITATION.cff`.
