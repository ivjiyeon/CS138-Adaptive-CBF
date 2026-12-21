# Held-out evaluation with the filter off

## Method averages

Each seed has equal weight. Values show mean ± standard deviation across seeds.

| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |
|---|---:|---:|---:|---:|
| cbf | 10 | 56.64% ± 1.42% | 45.97% ± 2.22% | 34.76% ± 3.61% |
| cbf_fixed | 10 | 54.61% ± 2.27% | 47.68% ± 2.95% | 32.61% ± 3.90% |
| cbf_adaptive_v5 | 10 | 58.24% ± 1.60% | 43.68% ± 3.57% | 33.38% ± 3.90% |
| cbf_adaptive | 10 | 49.38% ± 4.60% | 34.08% ± 5.00% | 26.03% ± 4.18% |

## Paired comparisons

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF-RL + fixed curriculum | safe success | 10 | 45.97% | 47.68% | +1.72 | [-1.51, +4.94] |
| CBF + uniform | CBF-RL + fixed curriculum | collision rate | 10 | 23.17% | 24.23% | +1.07 | [-3.83, +5.97] |
| CBF + uniform | CBF-RL + fixed curriculum | timeout rate | 10 | 18.77% | 15.87% | -2.90 | [-6.54, +0.74] |
| CBF + uniform | CBF-RL + fixed curriculum | AUC | 10 | 34.76% | 32.61% | -2.15 | [-5.97, +1.67] |
| CBF + uniform | CBF + adaptive V5 | safe success | 10 | 45.97% | 43.68% | -2.28 | [-5.35, +0.79] |
| CBF + uniform | CBF + adaptive V5 | collision rate | 10 | 23.17% | 24.02% | +0.85 | [-3.56, +5.26] |
| CBF + uniform | CBF + adaptive V5 | timeout rate | 10 | 18.77% | 19.65% | +0.88 | [-3.48, +5.25] |
| CBF + uniform | CBF + adaptive V5 | AUC | 10 | 34.76% | 33.38% | -1.38 | [-5.69, +2.92] |
| CBF + uniform | CBF-RL + adaptive curriculum | safe success | 10 | 45.97% | 34.08% | -11.88 | [-15.79, -7.98] |
| CBF + uniform | CBF-RL + adaptive curriculum | collision rate | 10 | 23.17% | 23.37% | +0.20 | [-4.79, +5.19] |
| CBF + uniform | CBF-RL + adaptive curriculum | timeout rate | 10 | 18.77% | 34.62% | +15.85 | [+10.40, +21.30] |
| CBF + uniform | CBF-RL + adaptive curriculum | AUC | 10 | 34.76% | 26.03% | -8.73 | [-12.02, -5.43] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | safe success | 10 | 47.68% | 43.68% | -4.00 | [-8.26, +0.26] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | collision rate | 10 | 24.23% | 24.02% | -0.22 | [-4.62, +4.19] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | timeout rate | 10 | 15.87% | 19.65% | +3.78 | [-1.05, +8.61] |
| CBF-RL + fixed curriculum | CBF + adaptive V5 | AUC | 10 | 32.61% | 33.38% | +0.76 | [-3.17, +4.69] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | safe success | 10 | 47.68% | 34.08% | -13.60 | [-18.83, -8.37] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | collision rate | 10 | 24.23% | 23.37% | -0.87 | [-4.12, +2.39] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | timeout rate | 10 | 15.87% | 34.62% | +18.75 | [+12.88, +24.62] |
| CBF-RL + fixed curriculum | CBF-RL + adaptive curriculum | AUC | 10 | 32.61% | 26.03% | -6.58 | [-11.02, -2.14] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | safe success | 10 | 43.68% | 34.08% | -9.60 | [-13.93, -5.27] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | collision rate | 10 | 24.02% | 23.37% | -0.65 | [-4.90, +3.60] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | timeout rate | 10 | 19.65% | 34.62% | +14.97 | [+6.82, +23.11] |
| CBF + adaptive V5 | CBF-RL + adaptive curriculum | AUC | 10 | 33.38% | 26.03% | -7.34 | [-12.96, -1.73] |

CBF + uniform used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + adaptive curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF + adaptive V5 used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.

CBF-RL + fixed curriculum used an additional 1,824,000 vector environment steps per seed on average for curriculum probes. This includes padded steps. The curves use PPO steps only.
