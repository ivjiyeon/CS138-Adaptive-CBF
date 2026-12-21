# Held-out evaluation with the filter on

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 82.79% ± 2.66% | 49.38% ± 2.86% | 38.25% ± 4.48% |
| cbf_fixed | 10 | 80.76% ± 1.73% | 48.82% ± 2.85% | 30.96% ± 2.69% |
| cbf_adaptive | 10 | 83.97% ± 1.81% | 47.58% ± 4.17% | 34.32% ± 4.32% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 49.38% | 48.82% | -0.57 | [-2.52, +1.39] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 1.97% | 2.83% | +0.87 | [-0.86, +2.60] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 41.65% | 40.72% | -0.93 | [-3.11, +1.25] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 38.25% | 30.96% | -7.28 | [-9.14, -5.42] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 49.38% | 47.58% | -1.80 | [-5.11, +1.51] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 1.97% | 2.20% | +0.23 | [-0.82, +1.28] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 41.65% | 43.20% | +1.55 | [-2.17, +5.27] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 38.25% | 34.32% | -3.93 | [-6.63, -1.22] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 48.82% | 47.58% | -1.23 | [-4.52, +2.05] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 2.83% | 2.20% | -0.63 | [-1.76, +0.49] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 40.72% | 43.20% | +2.48 | [-1.15, +6.12] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 30.96% | 34.32% | +3.36 | [+0.76, +5.95] |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
