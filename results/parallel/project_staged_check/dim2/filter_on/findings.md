# Held-out evaluation with the filter on

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 1 | 84.00% | 40.00% | 20.63% |
| cbf_fixed | 1 | 72.00% | 36.67% | 19.84% |
| cbf_adaptive | 1 | 78.00% | 30.00% | 21.43% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 1 | 40.00% | 36.67% | -3.33 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 1 | 6.67% | 3.33% | -3.33 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 1 | 50.00% | 56.67% | +6.67 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 1 | 20.63% | 19.84% | -0.79 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 1 | 40.00% | 30.00% | -10.00 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 1 | 6.67% | 3.33% | -3.33 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 1 | 50.00% | 56.67% | +6.67 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 1 | 20.63% | 21.43% | +0.79 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 1 | 36.67% | 30.00% | -6.67 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 1 | 3.33% | 3.33% | +0.00 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 1 | 56.67% | 56.67% | -0.00 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 1 | 19.84% | 21.43% | +1.59 | Unavailable |
