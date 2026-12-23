# TAKEO-UHA Hybrid — Sensor-Input Practical Package

Apache-2.0. A practical front-end that lets the TAKEO-UHA Hybrid v2
physical-AI predictor (869,754 parameters, 11-member horizon-decay
ensemble + cubic corrector) run on **real sensor streams** instead of
clean simulation windows.

Clean-input reference (v2, synthetic 5 systems): test RMSE 0.0000074,
rollout-10 0.00340. That number assumes exact state windows. Sensors
deliver noise, dropouts, spikes and calibration error — this package
handles those before the model sees the data.

## What the sensor layer does (`sensor.py`)

- **Calibration** — per-channel affine map from raw sensor units to
  model units. `Calibrator.fit(raw, reference)` learns gain/offset
  from paired samples (e.g. a short bench calibration run).
- **Missing data** — NaN channels and dropped frames (`push(None)`,
  or timestamp gaps) are interpolated in the window and masked for
  the robust model.
- **Outliers** — two-stage spike removal (rolling median with a
  dynamics-scaled threshold, then neighbour-interpolation deviation)
  before the exact path; the robust model also sees the raw mask.
- **Noise** — two-stage spike removal + Savitzky-Golay smoothing for
  the exact path, and a **robust direct model** (`robust.py`, trained
  with per-batch corruption augmentation) that takes over as the
  estimated noise level rises. The cubic corrector is near-exact on
  clean synthetic dynamics but amplifies noise, so it is blended out.
- **Dead-channel snapping** — state dims that stay ~0 are snapped to
  exactly 0 so pattern gating survives sensor noise.
- **Streaming API** — one sample at a time, with quality score and
  flags (missing / outlier channels) on every step.

```python
from sensor import SensorStreamPredictor, Calibrator

predictor = SensorStreamPredictor()   # identity calibration
# predictor = SensorStreamPredictor(calibrator=Calibrator.fit(raw, ref))
out = predictor.push(sample, timestamp=t)   # sample: (4,) or None
if out["ready"]:
    next_state = out["prediction"]    # (4,)
    quality = out["quality"]          # 0..1
rollout = predictor.rollout(10)       # (10, 4) from current window
```

Input contract: 4-channel state at the model step (dt = 0.025 s
nominal; timestamps only count dropped frames). Other sensors /
state layouts need a mapping into this 4-d state first — that mapping
is application-specific and not included.

## Measured results

See `metrics.json` (regenerate with `python evaluate.py`). Protocol:
250 trajectories, seed 999, window 16, stride-4 subsample
(9,000 windows), RMSE vs the **clean** next state. `raw_v2` = hybrid directly on
corrupted windows (NaN→0); `practical` = this package.

| scenario | raw v2 | practical | persistence |
|---|---|---|---|
| clean | 0.000008 | 0.008908 | 0.068031 |
| noise_0.01 | 0.069499 | 0.012912 | 0.068774 |
| noise_0.03 | 0.150235 | 0.014720 | 0.074399 |
| noise_0.05 | 0.240979 | 0.019314 | 0.084520 |
| noise03_missing_outlier_drop | 1.555634 | 0.385420 | 0.564088 |
| calib_error_uncalibrated | 0.169160 | 0.107350 | 0.147627 |
| calib_error_calibrated | 0.169160 | 0.012978 | 0.147627 |
| param_shift_noise02 | 1.301442 | 0.257531 | 0.344022 |
| param_shift_clean | 0.040453 | 0.071357 | 0.064114 |

## Honest limits

- The predictor itself has no action input; control is the separate
  pendulum MPC below. No safety certification anywhere.
  `PhysAI_Safety.lean` (force saturation proof) is included from v2;
  the MPC hard-saturates torque to [-3, 3] in the same spirit, but
  that is not a proof about the closed loop.
- Evaluation is corrupted **simulation**, plus parameter-shifted
  dynamics as a proxy for a system whose constants differ from the
  simulator. No real sensor dataset was available locally, so
  real-world accuracy is **unmeasured**. Expect degradation beyond
  the table on real hardware (bias drift, quantization, correlated
  noise, timing jitter are only partly modelled).
- The cubic corrector partly identifies the synthetic benchmark
  dynamics; under noise it is damped automatically, which trades the
  clean-input headline RMSE for robustness.
- Single seed, CPU only (GPU auto-switch inherited, unmeasured).
- Calibration assumes a static affine error; drift needs periodic
  re-fitting.

## Control (`control.py`)

Action-conditioned model (state, torque) -> next state for a torque
pendulum q'' = -sin(q) - 0.1 q' + u, |u| <= 3, dt = 0.025 s
(17,538 params; one-step RMSE 0.000359,
25-step rollout RMSE 0.0061 on held-out
excitation data), plus MPPI sampling MPC (512 candidates, horizon 25,
warm-started) and a sensor-fed variant (alpha-beta filter with outlier
gating). PD baseline gains grid-tuned on validation cases
(kp=4.5, kd=2.6). Test: 10 initial
state/target cases, 200 steps, cost = sum (q-target)^2 + 0.05 dq^2 +
0.01 u^2 on true state. Sensor corruption: sigma 0.03, 5% dropped
frames, 5% missing channels, 2% spikes. Regenerate with
`python evaluate_control.py` (see `metrics_control.json`).

| controller | cost | settle err | success | rate |
|---|---|---|---|---|
| zero | 271.85 | 0.816 | 0% | — |
| pd_clean | 60.04 | 0.106 | 0% | — |
| mpc_clean | 60.41 | 0.006 | 100% | 22.2 Hz |
| pd_sensor_raw | 61.07 | 0.115 | 0% | — |
| pd_sensor_filtered | 62.45 | 0.108 | 0% | — |
| mpc_sensor_filtered | 67.82 | 0.006 | 100% | 23.0 Hz |

Reading: MPC cost is about equal to tuned PD (transient-dominated),
but settle error is ~0.006 vs PD's ~0.11 — PD has gravity steady-state
error, MPC compensates it, including through corrupted sensors.
MPC runs at ~23 Hz on this CPU, below the 40 Hz step rate: for
real-time use, cut candidates/horizon or use a GPU. Single synthetic
pendulum only; not validated on any real robot.

## Files

- `sensor.py` — calibration, cleaning, streaming API
- `robust.py`, `robust_weights.pt`, `train_robust.py` — noise-robust direct model
- `control.py`, `control_weights.pt`, `evaluate_control.py`, `metrics_control.json` — action-conditioned MPC vs PD
- `hybrid.py` + `*_model.py` + `*_weights.pt` + `v2_params.json` — v2 model
- `physics.py` — synthetic systems (evaluation / example)
- `evaluate.py`, `metrics.json` — corruption benchmark
- `example_stream.py` — runnable streaming demo
- `tests/test_sensor.py` — unit tests
- `LICENSE`, `NOTICE` — Apache-2.0
