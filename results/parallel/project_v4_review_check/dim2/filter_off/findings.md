# Held-out evaluation with the filter off

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 1 | 72.00% | 23.33% | 25.69% |
| cbf_fixed | 1 | 64.00% | 33.33% | 14.88% |
| cbf_adaptive | 1 | 56.00% | 16.67% | 12.30% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 1 | 23.33% | 33.33% | +10.00 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 1 | 33.33% | 16.67% | -16.67 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 1 | 36.67% | 26.67% | -10.00 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 1 | 25.69% | 14.88% | -10.81 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 1 | 23.33% | 16.67% | -6.67 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 1 | 33.33% | 23.33% | -10.00 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 1 | 36.67% | 30.00% | -6.67 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 1 | 25.69% | 12.30% | -13.39 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 1 | 33.33% | 16.67% | -16.67 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 1 | 16.67% | 23.33% | +6.67 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 1 | 26.67% | 30.00% | +3.33 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 1 | 14.88% | 12.30% | -2.58 | Unavailable |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
