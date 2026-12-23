# TAKEO-UHA Hybrid v2 (local improved version, 2026-12-23)


## What changed from v1
1. Pattern-gated per-dimension family weights: windows are classified by
   zero-dimension pattern of the last state (dims 2,3 zero / dim 3 zero /
   full), with separate simplex-QP weights per pattern and output
   dimension over 4 families (Unified, Symplectic, UHA, ACM-TY snapshots).
   Unified members are back in (11 members, 869,754 params).
2. Cubic polynomial residual corrector (per-pattern ridge regression,
   lambda 1e-6) on top of the gated blend. Features: last state,
   first/second differences, quadratic/cubic terms and cross terms,
   plus family disagreement features. Applied at every rollout step.
3. Horizon decay of kernel (UHA/ACM) weights (0.05^step) retained.

Fitting protocol: candidate selection on validation seed 1234 with
corrector/weights fitted on fresh seed 555; final v2 refit on
seeds 555+1234; test seed 999 evaluated once.

## Measured test results (same protocol as v1)
250 trajectories, seed 999, window 16, 36,000 windows.

| model | test RMSE (1-step) | rollout-10 | rollout-10 multi-start |
|---|---|---|---|
| v1 (published) | 0.000115 | 0.0194 | 0.0179 |
| gated weights only | 0.000112 | 0.0210 | 0.0188 |
| gated + quadratic corrector | 0.000073 | 0.0142 | 0.0088 |
| **v2 gated + cubic corrector** | **0.0000074** | **0.00340** | **0.00297** |

Validation (seed 1234, corrector fitted on seed 555 only) agreed:
v1 RMSE 0.000102 / rollout-10 0.0176; cubic corrector RMSE 0.0000078 /
rollout-10 0.0042. Quadratic corrector: RMSE 0.000062 / rollout 0.0104.

## Honest limits — read before publishing
- The cubic corrector largely **identifies the synthetic benchmark
  dynamics**: the 5 systems are polynomial (or near-polynomial) ODEs
  integrated with RK4, so a cubic polynomial in the state can almost
  reproduce the exact one-step map. A direct cubic polynomial with no
  neural members at all reached validation RMSE 0.0000074 and
  rollout-10 0.00022 — i.e. the benchmark is saturated by system
  identification, and the neural hybrid is no longer the binding
  constraint on this test.
- Therefore the v2 gains (RMSE ~15x, rollout ~5.7x vs v1) should be
  expected to transfer poorly to real-world, noisy, or
  out-of-distribution dynamics, where no exact low-degree polynomial
  map exists. The quadratic-corrector variant is a more conservative
  improvement (RMSE 0.000073, rollout 0.0142) but has the same
  qualitative caveat.
- Gated weights alone did not help test rollout (0.0210 vs 0.0194),
  despite a small validation gain.
- Still a predictor, not a controller; no action-conditioned or
  real-world validation. GPU unmeasured (CPU/GPU auto-switch, FP32).
- Pattern classification assumes exact zero dimensions in the input
  window (true for this benchmark's pendulum/oscillator/Lorenz
  encodings); in rollout the pattern is fixed from the initial window.

## Files
hybrid.py (v2 model), v2_params.json (gated weights + corrector
coefficients), unified/symplectic/uha/acm model code and weights,
physics.py, PhysAI_Safety.lean, metrics_v2_test.json, LICENSE.


## Practical sensor / control (sensor/)

Practical sensor version is in [`sensor/`](sensor/) (`sensor.py`, `robust.py`, `control.py`, `metrics.json`, `metrics_control.json`, `README.md`, and `takeo-uha-sensor.zip`). See [`sensor/README.md`](sensor/README.md) for details.

- Sensor (synthetic only): at noise 0.03, RMSE **0.0147** vs raw **0.150**.
- Control (synthetic only): MPC success **100%**, steady-state error **0.006** vs PD **0.106**.

These sensor/control results are synthetic only and are not validated on real hardware.

## Energy-saving AI (energy/)

Discrete-complex energy AI in both physical and generative forms is in
`energy/` (see `energy/README.md`). No attention: a diagonal complex
recurrence with discrete phases (multiples of 2*pi/16) gives O(d) work
per token. Measured on CPU vs a d_model=128 3-layer Transformer baseline:
physical RMSE **0.001997** vs 0.002114 with **9.0x fewer MACs/token**;
generative val loss **1.453** vs 1.692 with **4.1x fewer MACs/token**.
Joules are not measured; MACs and latency are. Synthetic/small-scale only.
