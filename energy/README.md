# TAKEO Discrete-Complex Energy AI (energy/)

Energy-saving AI in both forms — **physical AI** and **generative (language) AI** —
built on discrete complex linear algebra instead of attention. This is the
opposite direction from inference-time scaling: instead of spending more
compute per answer, the mechanism itself uses less compute per token.
Aligned with SDG 7 / SDG 13 (energy and climate) in intent; see honest
limits below for what is and is not measured.

Author: Takeo Yamamoto (GitHub: Takeo140). License: Apache-2.0 (see LICENSE/NOTICE).

## Mechanism

- No attention. Sequence mixing is a diagonal complex linear recurrence
  `h_t = a * h_{t-1} + u_t`, `a = r * exp(i*theta)`: **O(d) work per token
  and O(d) streaming state**, versus a Transformer's O(L*d + d^2) per token
  with a growing KV cache.
- Discrete complex algebra: `theta` is quantized to multiples of `2*pi/16`
  (16th roots of unity, straight-through estimator), so the state rotation
  is by a discrete phase.
- Training uses the exact FFT-convolution form of the recurrence
  (kernel `k_t = a^t`); inference runs recurrently one step at a time with
  identical results (unit-tested).

## Measured results (this CPU, FP32)

Baseline: standard causal Transformer, d_model=128, 3 layers, 4 heads
(same size class as tiny-english-transformer / tiny-physical-transformer),
trained on the same data.

Reliability of the numbers: parameter counts and MACs/token are deterministic
counts. RMSE and validation loss are measured values for the published weights
on the stated data (single seed for the final models). Latency is measured on
this CPU and will vary by machine and implementation. Energy in joules is
not measured.

### Physical AI (5 synthetic systems, window 16, 11,500 test windows, seed 999)

| model | params | MACs/token | test RMSE | latency batch32 |
| --- | ---: | ---: | ---: | ---: |
| **DCE physical (2L, d_complex=64)** | **68,100** | **67,072** | **0.001997** | **6.1 ms** |
| Transformer baseline | 612,356 | 603,136 | 0.002114 | 20.2 ms |
| persistence | — | — | 0.015345 | — |

In this single-seed final run: **9.0x fewer MACs, 9.0x fewer parameters,
lower RMSE, ~3.3x lower latency.** The final DCE model was trained for
3,600 steps versus 600 steps for the Transformer baseline, so this is an
inference-cost comparison at the achieved performance, not an equal-training
comparison.

### Generative AI (character-level, 81-char vocab, corpus-v2 2.67M chars, seq 64)

| model | params | MACs/token | val loss | latency |
| --- | ---: | ---: | ---: | ---: |
| **DCE generative (3L, d_complex=96)** | **170,865** | **158,976** | **1.453** | **0.63 ms/token recurrent (batch32)** |
| Transformer baseline | 632,017 | 649,344 | 1.692 | 1.83 ms/token amortized (batch32) |

In this single-seed final run: **4.1x fewer MACs, 3.7x fewer parameters,
lower val loss, ~2.9x lower per-token latency in recurrent mode.** The final
DCE model was trained for 6,000 steps versus 800 steps for the Transformer
baseline, so this is an inference-cost comparison at the achieved
performance, not an equal-training comparison.

Sample (temperature 0.7, prompt "The music"):

```text
The music of delightful the head of the politions of seemed to rather
gentleman; but he touthles. My daress with his manner, and the strange
that did not incidere it. I believe my room.

"My daughter than the
```

Equal-step and equal-wall-clock comparisons are also in `metrics.json`.
After equal-step tuning, a paired three-seed check (seeds 0, 1, 2; tuned DCE
learning rate 5e-3; configuration selected on validation data) did not beat
the Transformer: physical mean test RMSE was 0.002237 for DCE versus 0.002093
for the Transformer at 600 steps (6.9% worse, 0/3 wins, at 1/9.0 the MACs),
and generative mean held-out loss was 1.8934 versus 1.7041 at 800 steps
(11.1% worse, 0/3 wins, at 1/4.1 the MACs). The firm claim is therefore the
lower inference computation; equal-training performance superiority is not
established.

## Honest limits

- **Energy in joules is not measured** (no power meter here). MACs/token is
  an analytic count and latency is measured on this CPU; relative energy is
  expected to track MACs on comparable hardware, but that is an expectation,
  not a measurement.
- The discrete-phase rotation would be a table operation on integer/lookup
  hardware; this FP32 reference implementation does not exploit that, so the
  measured saving is algorithmic only.
- Physical results are on 5 synthetic systems only; no real-world,
  out-of-distribution, or control validation. Generative text is
  fragmentary character-level English, not fluent.
- Single seed; CPU only; GPU unmeasured.
- Final DCE models were trained for more steps than the Transformer
  baselines (physical 3,600 vs 600; generative 6,000 vs 800). The claim is
  about **inference** cost at the achieved performance, not training cost.

## Files

- `model.py` — DCE core, physical head, generative head, Transformer baseline
- `train.py`, `train_equal_time.py`, `tune.py`, `final_train.py` — training/comparison
- `physical_dce.pt`, `generative_dce.pt` — final weights
- `metrics.json` — all measured numbers
- `tests/test_energy_ai.py` — shape, recurrence=convolution, discrete-phase,
  and energy-advantage tests
