# Koopman-RIC Simulation

## Requirements

Python 3.9+ with `numpy`, `scipy`, `matplotlib`.

## Run everything

```bash
cd code4paper_submission
python run_all.py          # 17 steps, about 6 minutes, single core
```

`run_all.py` pins `OMP / MKL / OPENBLAS / NUMEXPR` to one thread so the
nanometre-level numbers are reproducible across machines.

## Run step by step

```bash
python data_collect.py                          # 1  identification data
python Koopman_ident.py                         # 2  Koopman model
python lin_invHyste_ident.py                    # 3  inverse-hysteresis + ARX model

python Koopman_RICComp_multiSin_verify.py       # 4  proposed,  no disturbance
python Koopman_preComp_multiSin_verify.py       # 5  prediction-only
python lin_invHyste_RIC_multiSin_verify.py      # 6  inverse hysteresis + RIC
python OfflineILC_multiSin_verify.py            # 7  offline ILC

python Koopman_RICComp_multiSin_dis_verify.py   # 8  proposed,  random force
python Koopman_preComp_multiSin_dis_verify.py   # 9
python lin_invHyste_RIC_multiSin_dis_verify.py  # 10
python OfflineILC_multiSin_dis_verify.py        # 11

python Koopman_RICComp_multiSin_SinDis_verify.py   # 12 proposed,  two-tone force
python Koopman_preComp_multiSin_SinDis_verify.py   # 13
python lin_invHyste_RIC_multiSin_SinDis_verify.py  # 14
python OfflineILC_multiSin_SinDis_verify.py        # 15

python make_summary.py                          # 16 RMS table
python calc_stats.py                            # 17 RMS and peak table
```

Steps 4-7, 8-11 and 12-15 are the same four controllers run under three
disturbance cases: none, uniform random force, and two-tone force.

## Scripts

### Core

| File | Function |
|---|---|
| `config.py` | Plant, controller and trajectory settings. |
| `plant.py` | Four-state Duffing + Bouc-Wen actuator, RK4 integration at 50 kHz, 10 nm position quantisation. |
| `controller.py` | Position-form PID at 5 kHz and loop-shape report. |
| `koopman_ric_core.py` | 43-dimension lifting dictionary, multi-step predictor, closed-form sensitivity, and the shared closed-loop driver. |

### Identification

| File | Function |
|---|---|
| `data_collect.py` | Runs five closed-loop segments (1/5/11/15/20 Hz) with a 20 µm reference dither and writes `data/koopman_data.npz`. |
| `Koopman_ident.py` | Fits the lifting dictionary by weighted ridge regression and writes `models/koopman_model.npz`. |
| `lin_invHyste_ident.py` | Identifies the inverse-hysteresis lookup table and an ARX(16,8) predictor; writes `models/inv_ff_model.npz` and `models/lin_arx_model.npz`. |

### Controllers

Each controller exists in three variants, `<name>_multiSin_verify.py`,
`<name>_multiSin_dis_verify.py` and `<name>_multiSin_SinDis_verify.py`,
differing only in the applied disturbance.

| File | Function |
|---|---|
| `Koopman_RICComp_multiSin*` | Proposed Koopman-RIC: reference correction from the multi-step prediction divided by the state-dependent sensitivity. |
| `Koopman_preComp_multiSin*` | Prediction-only feedforward, reference corrected by the predicted error. |
| `lin_invHyste_RIC_multiSin*` | Inverse-hysteresis feedforward combined with an ARX-predictor RIC. |
| `OfflineILC_multiSin*` | P-type iterative learning control with a 100 Hz zero-phase Q filter. |

The plain PID baseline is not a separate script; every controller script also
runs the uncompensated loop and stores it alongside its own result.

### Aggregation

| File | Function |
|---|---|
| `make_summary.py` | Collects the RMS tracking error of every run into `results/summary.csv`. |
| `calc_stats.py` | Recomputes RMS and peak error from the exported `.mat` files into `results/stats_rms_max.csv`. |

### Entry point

| File | Function |
|---|---|
| `run_all.py` | Runs the 17 steps above in order. |

## Outputs

| Directory | Content |
|---|---|
| `data/` | Identification data and the learned ILC command. |
| `models/` | Koopman model, inverse-hysteresis feedforward model, ARX model. |
| `paper_data/` | One `.mat` per controller and disturbance case. |
| `results/` | Figures, per-script logs, `summary.csv`, `stats_rms_max.csv`. |
