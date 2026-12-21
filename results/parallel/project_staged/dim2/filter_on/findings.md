# Held-out evaluation with the filter on

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 82.87% ± 2.58% | 49.30% ± 3.06% | 38.33% ± 4.33% |
| cbf_fixed | 10 | 80.80% ± 1.78% | 48.80% ± 2.44% | 30.94% ± 2.58% |
| cbf_adaptive | 10 | 81.21% ± 2.07% | 49.88% ± 2.55% | 36.32% ± 3.82% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 49.30% | 48.80% | -0.50 | [-2.91, +1.91] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 1.90% | 2.55% | +0.65 | [-1.14, +2.44] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 41.57% | 41.07% | -0.50 | [-2.49, +1.49] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 38.33% | 30.94% | -7.38 | [-9.21, -5.56] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 49.30% | 49.88% | +0.58 | [-1.96, +3.13] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 1.90% | 1.47% | -0.43 | [-1.35, +0.49] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 41.57% | 42.05% | +0.48 | [-1.59, +2.55] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 38.33% | 36.32% | -2.01 | [-5.05, +1.04] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 48.80% | 49.88% | +1.08 | [-0.18, +2.35] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 2.55% | 1.47% | -1.08 | [-2.72, +0.56] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 41.07% | 42.05% | +0.98 | [-0.55, +2.52] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 30.94% | 36.32% | +5.38 | [+3.37, +7.38] |
