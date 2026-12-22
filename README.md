# TAKEO-UHA Hybrid Physical AI

A horizon-decay weighted ensemble combining **TAKEO Symplectic AI** with
two models built from the author's computation kernels:
**UHA-PhysAI** (UltraCore HyperAlgebra) and **ACM-TY** (Abstract
Computation Model — Takeo Yamamoto, rollout-corrected snapshot ensemble).
Open weights, Apache-2.0, single-GPU size, CPU/CUDA auto-switch, FP32.

The computation kernels supply accuracy; TAKEO Symplectic supplies
rollout stability. Initial weights are
[Symplectic 0.02, UHA 0.49, ACM-TY 0.49]; during rollout the kernel
(UHA/ACM) weights are multiplied by 0.05^step and renormalised, so
step 0 is kernel-dominated (accurate 1-step prediction) and later steps
are Symplectic-dominated (stable rollout). 9 members, 614,090 parameters.
Weights/decay were selected on validation data (250 trajectories,
seed 1234); the test set was evaluated once for the selected form.
No retraining: existing weights are blended at prediction time.

## Results (measured, synthetic systems)

Same protocol as TAKEO Unified: 5 synthetic systems, held-out test
250 trajectories, seed 999, window 16, 36,000 windows.

| model | test RMSE (1-step) | rollout-10 | rollout-10 multi-start |
|---|---|---|---|
| TAKEO Unified | 0.000664 | 0.0458 | 0.0322 |
| TAKEO Symplectic | 0.000615 | 0.0428 | 0.0308 |
| UHA-PhysAI | 0.000136 | 0.0777 | 0.0436 |
| ACM-TY (rollout-corrected) | 0.000155 | 0.1055 | 0.0561 |
| **TAKEO-UHA hybrid (this repo)** | **0.000115** | **0.0194** | **0.0179** |

The hybrid beats every component on both metrics on this test set:
1-step RMSE about 15% below UHA-PhysAI, rollout-10 less than half of
TAKEO Symplectic. Validation agreed (RMSE 0.000102, rollout-10 0.0176).
Full numbers in `metrics.json`.

## Usage

```python
from hybrid import HybridPhysicalAI
model = HybridPhysicalAI()            # CPU/CUDA auto-switch
pred = model.predict(window)          # window: (batch, 16, 4) -> (batch, 4)
roll = model.rollout(window, 10)      # (batch, 10, 4)
```

`python hybrid.py` runs a smoke demo. `python -m pytest tests/ -q` runs tests.

## Files

- `hybrid.py` — horizon-decay ensemble (this work)
- `symplectic_model.py` / `symplectic_weights.pt` — TAKEO Symplectic AI
- `uha_model.py` / `uha_weights.pt` — UHA-PhysAI (learned hyperalgebra product)
- `acm_model.py` / `acm_weights.pt` — ACM-TY (GIFE/DIFD/BSCM/UHA, 6 snapshots)
- `PhysAI_Safety.lean` — Lean 4 safety layer: for any raw policy output,
  the applied force stays within actuator limits (proved, no sorry;
  compiled with Lean 4.37.1). The position bound is not proved there.
- `physics.py` — the 5 synthetic systems used for evaluation
- `metrics.json` — measured results

## Honest limits

- Synthetic 5 systems only; **no real-world, out-of-distribution, or
  action-conditioned control validation**. This is a predictor, not a
  controller.
- The decay schedule is tuned on validation rollout; horizons beyond
  10 steps are unmeasured.
- Larger ensemble (614k parameters, 9 members) than any single seed.
- Component weaknesses remain: quadratic kernels favour polynomial
  dynamics such as Lorenz; modular U64 arithmetic in the Lean blueprints
  is relaxed to reals in the trainable models (not differentiable).
- GPU figures are not measured here; CPU inference was about
  270 samples/sec at batch 512 with all families loaded.

## License

Apache-2.0. Copyright 2026 Takeo Yamamoto.
