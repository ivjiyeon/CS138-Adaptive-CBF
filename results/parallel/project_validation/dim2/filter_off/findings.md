# Held-out evaluation with the filter off

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF + continuous learnability | safe success | 10 | 28.83% | 30.33% | +1.50 | [-3.57, +6.57] |
| CBF + uniform | CBF + continuous learnability | collision rate | 10 | 21.17% | 12.00% | -9.17 | [-16.82, -1.52] |
| CBF + uniform | CBF + continuous learnability | timeout rate | 10 | 41.00% | 53.83% | +12.83 | [+2.78, +22.89] |
| CBF + uniform | CBF + continuous learnability | AUC | 10 | 20.62% | 24.38% | +3.75 | [+1.02, +6.48] |
| CBF + uniform | CBF-aware learning progress | safe success | 10 | 28.83% | 30.83% | +2.00 | [-3.92, +7.92] |
| CBF + uniform | CBF-aware learning progress | collision rate | 10 | 21.17% | 17.00% | -4.17 | [-11.03, +2.70] |
| CBF + uniform | CBF-aware learning progress | timeout rate | 10 | 41.00% | 45.33% | +4.33 | [-8.91, +17.58] |
| CBF + uniform | CBF-aware learning progress | AUC | 10 | 20.62% | 23.12% | +2.50 | [-2.15, +7.15] |
| CBF + continuous learnability | CBF-aware learning progress | safe success | 10 | 30.33% | 30.83% | +0.50 | [-3.63, +4.63] |
| CBF + continuous learnability | CBF-aware learning progress | collision rate | 10 | 12.00% | 17.00% | +5.00 | [-1.00, +11.00] |
| CBF + continuous learnability | CBF-aware learning progress | timeout rate | 10 | 53.83% | 45.33% | -8.50 | [-19.11, +2.11] |
| CBF + continuous learnability | CBF-aware learning progress | AUC | 10 | 24.38% | 23.12% | -1.25 | [-5.05, +2.55] |

CBF-aware learning progress used an additional 1,920,000 vector environment steps per seed on average for paired training probes. This includes padded steps. The curves use PPO steps only.
