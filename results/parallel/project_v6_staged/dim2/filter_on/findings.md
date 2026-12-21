# Held-out evaluation with the filter on

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 83.54% ± 1.93% | 63.97% ± 3.51% | 45.37% ± 4.51% |
| cbf_fixed | 10 | 82.09% ± 2.29% | 65.68% ± 2.01% | 41.94% ± 6.16% |
| cbf_adaptive_v5 | 10 | 84.60% ± 1.26% | 62.07% ± 3.85% | 45.39% ± 5.52% |
| cbf_adaptive | 10 | 65.29% ± 7.33% | 42.95% ± 7.34% | 33.36% ± 6.44% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 63.97% | 65.68% | +1.72 | [-1.95, +5.38] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 1.30% | 1.68% | +0.38 | [-0.02, +0.78] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 27.00% | 24.03% | -2.97 | [-6.57, +0.63] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 45.37% | 41.94% | -3.43 | [-9.91, +3.05] |
| CBF + uniform | CBF + adaptive V5 | safe success | 10 | 63.97% | 62.07% | -1.90 | [-6.34, +2.54] |
| CBF + uniform | CBF + adaptive V5 | collision rate | 10 | 1.30% | 1.32% | +0.02 | [-0.63, +0.67] |
| CBF + uniform | CBF + adaptive V5 | timeout rate | 10 | 27.00% | 29.95% | +2.95 | [-2.23, +8.13] |
| CBF + uniform | CBF + adaptive V5 | AUC | 10 | 45.37% | 45.39% | +0.02 | [-3.75, +3.79] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 63.97% | 42.95% | -21.02 | [-26.33, -15.71] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 1.30% | 1.43% | +0.13 | [-0.53, +0.80] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 27.00% | 49.55% | +22.55 | [+16.84, +28.26] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 45.37% | 33.36% | -12.01 | [-17.58, -6.43] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | safe success | 10 | 65.68% | 62.07% | -3.62 | [-7.44, +0.20] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | collision rate | 10 | 1.68% | 1.32% | -0.37 | [-0.88, +0.14] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | timeout rate | 10 | 24.03% | 29.95% | +5.92 | [+1.93, +9.90] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | AUC | 10 | 41.94% | 45.39% | +3.45 | [-2.59, +9.48] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 65.68% | 42.95% | -22.73 | [-28.93, -16.54] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 1.68% | 1.43% | -0.25 | [-0.88, +0.38] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 24.03% | 49.55% | +25.52 | [+18.68, +32.35] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 41.94% | 33.36% | -8.58 | [-17.04, -0.12] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | safe success | 10 | 62.07% | 42.95% | -19.12 | [-25.89, -12.34] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | collision rate | 10 | 1.32% | 1.43% | +0.12 | [-0.66, +0.89] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | timeout rate | 10 | 29.95% | 49.55% | +19.60 | [+11.96, +27.24] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | AUC | 10 | 45.39% | 33.36% | -12.03 | [-19.80, -4.26] |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF + adaptive V5 used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
