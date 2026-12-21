# Held-out evaluation with the filter off

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 59.31% ± 4.41% | 44.88% ± 6.04% | 36.55% ± 6.72% |
| cbf_fixed | 10 | 54.25% ± 3.07% | 44.08% ± 2.52% | 27.12% ± 4.33% |
| cbf_adaptive | 10 | 58.05% ± 1.44% | 43.33% ± 3.83% | 35.56% ± 2.72% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 44.88% | 44.08% | -0.80 | [-5.37, +3.77] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 19.72% | 27.92% | +8.20 | [+3.14, +13.26] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 21.38% | 13.83% | -7.55 | [-12.49, -2.61] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 36.55% | 27.12% | -9.43 | [-13.43, -5.43] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 44.88% | 43.33% | -1.55 | [-5.65, +2.55] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 19.72% | 24.07% | +4.35 | [-1.47, +10.17] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 21.38% | 19.73% | -1.65 | [-10.07, +6.77] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 36.55% | 35.56% | -0.99 | [-5.21, +3.23] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 44.08% | 43.33% | -0.75 | [-4.31, +2.81] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 27.92% | 24.07% | -3.85 | [-7.17, -0.53] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 13.83% | 19.73% | +5.90 | [+1.38, +10.42] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 27.12% | 35.56% | +8.44 | [+5.41, +11.46] |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
