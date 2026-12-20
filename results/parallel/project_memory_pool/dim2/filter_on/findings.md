# Held-out evaluation with the filter on

The saved checkpoints lack this filter state. Only final evaluations are available.

Changes are challenger minus reference in percentage points. Intervals are paired over training seeds and conditional on the fixed evaluation layouts.

| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| CBF + uniform | CBF + continuous learnability | safe success | 10 | 47.78% | 47.73% | -0.05 | [-3.89, +3.79] |
| CBF + uniform | CBF + continuous learnability | collision rate | 10 | 1.45% | 1.50% | +0.05 | [-0.51, +0.61] |
| CBF + uniform | CBF + continuous learnability | timeout rate | 10 | 44.57% | 43.95% | -0.62 | [-4.46, +3.23] |
