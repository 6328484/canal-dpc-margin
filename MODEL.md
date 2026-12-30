# Specification of the simulated canal

Status codes: **S** published or official source; **D** derived from such values; **A** assumption; **N** numerical choice.
The plant is synthetic. It is not calibrated on field records of the Amu-Zang canal.

## Equations

* Flow: Saint-Venant equations for a trapezium, Preissmann scheme (time weight 0.65, space weight 1/2), Newton iteration with analytic Jacobian, residual 1e-8 (`simulator/canal.py`).
* Head: `Q = Q_pump`. Gates: `Q = mu min(a, h_up) W sqrt(2 g dY)`. Tail gate, free outflow: `Q = mu min(a, h) W_t sqrt(2 g h)`.
* **Flow command to opening** (once per hour): the gate equation is inverted with the head difference of that moment and `mu = 0.65`, while the plant uses 0.676. Openings change by at most 0.4 m per hour; limits 5 m (gates) and 4 m (tail gate).
* Offtake: `q = s min(1, sqrt(H/3 m))`, `H` = head over a sill 1 m above the bed. Seepage: rate times wetted perimeter.
* Pump: head `71 + (Y0 - 5) + 6e-4 Q^2` m; efficiency `0.88 (1 - 0.25 (Q/90 - 1)^2)`; power `rho g Q H / eta` (`simulator/pump.py`). Policies and MPC assume a constant efficiency of 0.88 in their cost.
* Sediment: advected suspended load with first-order exchange, Engelund-Hansen equilibrium, Exner equation; only deposits can erode (`simulator/sediment.py`).
* Start: 72 h of operation at the first plan. Measurements: end-of-pool levels with a random error of 2 cm.

## 1. Canal, hydraulics and numerics (code: `canal.py`, `gvf.py`)

| Symbol | Meaning | Value | Status | Basis / comment |
|:--|:--|:--|:-:|:--|
| L | Canal length | 56.6 km | S | Samiev et al. (2024), E3S Web Conf. 508, 07006 |
| b, B, h_ref | Bottom width, top width, depth | 17 m, 34 m, 5 m | S | same |
| m | Side slope (horizontal : vertical) | 1.7 | D | (B - b) / (2 h_ref) |
| S_0 | Bed slope | 6e-5 | S | same |
| n_0 | Manning roughness, clean bed | 0.030 s m^-1/3 | D | uniform flow of 75 m3/s, depth 5 m, slope 6e-5 gives v = 0.59 m/s, the reported v of about 0.6 m/s |
| Q_design | Design discharge of the canal | 120 m3/s | S | same; the steady capacity of the model canal at the freeboard of 0.5 m is Q_s(0) = 124.0 m3/s |
| h_bank | Bank height above the original bed | 7 m | A | not published |
| e_f | Freeboard used in the capacity indicators | 0.5 m | A | indicator definition, not a measured value |
| Checks | Three gated check structures (four pools) | 14.2, 28.3, 42.5 km | A | equal pool lengths assumed; positions not published |
| B_g, B_t | Gate width, tail-gate width | 30 m, 10 m | A | not published |
| C_d,plant, C_d,model | Gate discharge coefficients | 0.676, 0.65 | A | controllers use a coefficient 4 % below the plant to create a realistic model error |
| Offtakes | Positions (km) | 10, 22, 35, 44, 50, tail | A | not published; the large offtake at 35 km is a structural assumption of the study |
| sigma_j | Offtake shares | 0.04, 0.05, 0.50, 0.12, 0.24, 0.05 | A | not published |
| H_min | Head over the sill for full offtake discharge | 3 m | A | not published |
| kappa_s | Seepage rate | 3e-6 m/s (about 6 m3/s in total) | A | order of magnitude only |
| N, dx | Number of reaches, reach length | 114, 497 m | N | see `results/convergence.csv` |
| dt, theta | Time step, Preissmann weighting | 1800 s, 0.65 | N | see `results/convergence.csv` |

## 2. Sediment (code: `sediment.py`)

| Symbol | Meaning | Value | Status | Basis / comment |
|:--|:--|:--|:-:|:--|
| d | Grain size of the bed-material fraction | 0.05 mm | A | Samiev et al. (2024) used 0.05 mm in their formula comparison; no measurement of the bed material |
| f_b | Bed-material fraction of the turbidity | 0.12 | A | no measurement |
| tau | Fraction trapped in the approach basin | 0.27 | D | Samiev et al. (2024): concentration falls from 1.470 to 1.067 kg/m3 |
| p, rho_s | Porosity, sediment density | 0.4, 2650 kg/m3 | A | textbook values |
| kappa_n | Roughness growth with aggradation | 0.5 | A | no data |
| mu | Capacity multiplier on Engelund-Hansen | 1 | A | Engelund-Hansen used without correction |

## 3. Pump station (code: `pump.py`)

| Symbol | Meaning | Value | Status | Basis / comment |
|:--|:--|:--|:-:|:--|
| H_total | Total pump head at design flow | 77 m (33 + 44) | S | Asian Development Bank project completion report for the pumping stations |
| k_f | Friction head coefficient | 6 m at 100 m3/s | A | |
| eta_0, Q_bep, k_q | Best efficiency, best-efficiency discharge, droop | 0.88, 90 m3/s, 0.25 | A | efficiency between the specified 86 % and the measured 92 % reported in the ADB documents |
| Q_max | Maximum pump discharge | 105 m3/s | A | |
| Price | Electricity price | 0.03 USD/kWh | S | economic price in ADB documents (2003); the present tariff is unknown |
| k_w | Wear coefficient | 0 | - | not calibrated; no wear result is reported |

## 4. Demand, turbidity, measurements (code: `sim.py`)

| Item | Value | Status | Basis / comment |
|:--|:--|:-:|:--|
| Monthly pumping profile (Jan..Dec) | 6, 12, 38, 50, 52, 57, 77, 72, 53, 43, 30, 10 m3/s | S | read from a figure in Ikramova et al. (2019); reading uncertainty about +-3 m3/s |
| Daily schedule | steps at 06:00 | A | |
| Demand anomaly | AR(1), coefficient 0.7, standard deviation of the innovation 0.04 | A | |
| Offtake noise | 4 % | A | |
| Unscheduled changes | probability 0.15 per offtake and day, factor 1 + 0.2(2u - 1) from a random hour | A | |
| Turbidity | seasonal bump (peak at day 180, width 45 d) times AR(1) lognormal noise (0.85, 0.25), scale 1 | A | synthetic; the level is of the order reported by Samiev et al. (2024) |
| Level measurement noise | 0.02 m | A | |
| Turbidity measurement noise | 10 % lognormal | A | |
| Season | 245 days from day 60, 72 h warm start | P | |


## Controller and training settings

| Item | Value |
|:--|:--|
| Control step, horizon | 1 h, 24 h |
| Weights | w_y = 5000, w_b = 2e5, w_t = 300 (30 for the MPC with a flat tariff), w_du = 4, shortage 1000 (training only), start of a unit 100 |
| Permitted band | 0.12 m |
| Tariff factors | 0.6 (22-06 h), 1.6 (18-22 h), 1 otherwise |
| Policy | 2 x 128 tanh units, output scaling 15, 10, 10, 10, 3 m3/s |
| Policy training | 1000 Adam iterations, learning rate 1e-3 with cosine decay, batch 128, gradient norm clipped at 1; whole units: 1000 more |
| Deviations from the plan in training | probability 0.3 per offtake and day, up to 20 % (closed-loop tests: 0.15) |
| Operator | GRU with 384 states, 128 basis functions, 60 epochs, one-cycle rate up to 1e-3, batch 64 |
| Seeds | policies 0, 1, 2; operator 0 (1, 2 for the check); data 1, 2; tuning weeks 31, 32; test weeks 11-30 |
