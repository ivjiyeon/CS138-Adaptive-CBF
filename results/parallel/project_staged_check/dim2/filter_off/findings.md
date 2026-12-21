# Held-out evaluation with the filter off

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 1 | 68.00% | 30.00% | 16.67% |
| cbf_fixed | 1 | 50.00% | 20.00% | 10.32% |
| cbf_adaptive | 1 | 52.00% | 16.67% | 17.46% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 1 | 30.00% | 20.00% | -10.00 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 1 | 16.67% | 20.00% | +3.33 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 1 | 43.33% | 46.67% | +3.33 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 1 | 16.67% | 10.32% | -6.35 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 1 | 30.00% | 16.67% | -13.33 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 1 | 16.67% | 20.00% | +3.33 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 1 | 43.33% | 46.67% | +3.33 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 1 | 16.67% | 17.46% | +0.79 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 1 | 20.00% | 16.67% | -3.33 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 1 | 20.00% | 20.00% | +0.00 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 1 | 46.67% | 46.67% | +0.00 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 1 | 10.32% | 17.46% | +7.14 | Unavailable |
