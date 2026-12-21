# Held-out evaluation with the filter off

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 60.25% ± 4.03% | 35.08% ± 4.35% | 26.07% ± 5.26% |
| cbf_fixed | 10 | 53.10% ± 2.53% | 31.15% ± 1.58% | 19.05% ± 3.26% |
| cbf_adaptive | 10 | 58.36% ± 1.87% | 32.12% ± 2.95% | 23.91% ± 2.32% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 35.08% | 31.15% | -3.93 | [-7.40, -0.47] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 22.97% | 31.90% | +8.93 | [+1.97, +15.90] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 28.65% | 23.72% | -4.93 | [-10.37, +0.50] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 26.07% | 19.05% | -7.02 | [-10.93, -3.10] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 35.08% | 32.12% | -2.97 | [-5.35, -0.58] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 22.97% | 27.02% | +4.05 | [-2.87, +10.97] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 28.65% | 27.87% | -0.78 | [-7.94, +6.38] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 26.07% | 23.91% | -2.15 | [-5.38, +1.07] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 31.15% | 32.12% | +0.97 | [-1.92, +3.86] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 31.90% | 27.02% | -4.88 | [-11.28, +1.51] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 23.72% | 27.87% | +4.15 | [-3.46, +11.76] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 19.05% | 23.91% | +4.86 | [+2.10, +7.63] |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
