# Held-out evaluation with the filter on

AUC is mean safe success over the interval from the first checkpoint to the last, weighted by training steps. Final safe success uses the separate final evaluation.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF + continuous learnability | safe success | 10 | 35.00% | 33.50% | -1.50 | [-6.15, +3.15] |
| CBF + uniform | CBF + continuous learnability | collision rate | 10 | 2.67% | 1.67% | -1.00 | [-2.80, +0.80] |
| CBF + uniform | CBF + continuous learnability | timeout rate | 10 | 53.00% | 60.17% | +7.17 | [+0.52, +13.82] |
| CBF + uniform | CBF + continuous learnability | AUC | 10 | 23.85% | 25.42% | +1.56 | [-2.16, +5.28] |
