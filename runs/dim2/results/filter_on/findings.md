# Held-out evaluation with the filter on

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 83.75% ± 2.48% | 63.07% ± 4.61% | 51.07% ± 5.61% |
| cbf_fixed | 10 | 81.81% ± 2.18% | 64.68% ± 3.49% | 40.39% ± 5.13% |
| cbf_adaptive | 10 | 84.33% ± 1.78% | 61.73% ± 6.30% | 47.23% ± 4.44% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 63.07% | 64.68% | +1.62 | [-2.06, +5.29] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 1.22% | 1.57% | +0.35 | [-0.78, +1.48] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 29.02% | 26.27% | -2.75 | [-6.61, +1.11] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 51.07% | 40.39% | -10.68 | [-13.21, -8.16] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 63.07% | 61.73% | -1.33 | [-7.21, +4.54] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 1.22% | 1.18% | -0.03 | [-0.64, +0.57] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 29.02% | 29.55% | +0.53 | [-6.42, +7.49] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 51.07% | 47.23% | -3.84 | [-7.42, -0.27] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 64.68% | 61.73% | -2.95 | [-7.05, +1.15] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 1.57% | 1.18% | -0.38 | [-1.25, +0.48] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 26.27% | 29.55% | +3.28 | [-1.05, +7.61] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 40.39% | 47.23% | +6.84 | [+2.78, +10.90] |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
