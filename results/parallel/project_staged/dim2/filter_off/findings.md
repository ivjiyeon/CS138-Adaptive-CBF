# Held-out evaluation with the filter off

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 59.89% ± 4.01% | 34.50% ± 4.80% | 26.01% ± 5.28% |
| cbf_fixed | 10 | 53.20% ± 2.65% | 31.10% ± 1.69% | 19.18% ± 2.99% |
| cbf_adaptive | 10 | 56.14% ± 2.86% | 32.73% ± 2.40% | 22.86% ± 3.26% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 34.50% | 31.10% | -3.40 | [-7.42, +0.62] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 23.00% | 31.50% | +8.50 | [+1.97, +15.03] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 28.75% | 23.72% | -5.03 | [-10.14, +0.08] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 26.01% | 19.18% | -6.82 | [-10.60, -3.04] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 34.50% | 32.73% | -1.77 | [-6.00, +2.47] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 23.00% | 27.18% | +4.18 | [-1.98, +10.34] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 28.75% | 26.23% | -2.52 | [-6.90, +1.86] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 26.01% | 22.86% | -3.15 | [-7.60, +1.30] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 31.10% | 32.73% | +1.63 | [-0.40, +3.67] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 31.50% | 27.18% | -4.32 | [-9.26, +0.63] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 23.72% | 26.23% | +2.52 | [-1.03, +6.06] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 19.18% | 22.86% | +3.67 | [+0.39, +6.95] |
