# Held-out evaluation with the filter on

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 1 | 92.00% | 40.00% | 32.34% |
| cbf_fixed | 1 | 94.00% | 50.00% | 28.97% |
| cbf_adaptive | 1 | 86.00% | 40.00% | 27.88% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 1 | 40.00% | 50.00% | +10.00 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 1 | 0.00% | 3.33% | +3.33 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 1 | 60.00% | 40.00% | -20.00 | Unavailable |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 1 | 32.34% | 28.97% | -3.37 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 1 | 40.00% | 40.00% | +0.00 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 1 | 0.00% | 3.33% | +3.33 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 1 | 60.00% | 46.67% | -13.33 | Unavailable |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 1 | 32.34% | 27.88% | -4.46 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 1 | 50.00% | 40.00% | -10.00 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 1 | 3.33% | 3.33% | +0.00 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 1 | 40.00% | 46.67% | +6.67 | Unavailable |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 1 | 28.97% | 27.88% | -1.09 | Unavailable |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
