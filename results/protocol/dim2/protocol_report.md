# Protocol results (2D, safety=cbf)

- Training steps per policy: 1,000,000
- Final evaluation: 50 episodes per category on fixed seeded layouts
- Seeds finished: sparse_only=3, curriculum=3
- Values are mean ± std over seeds. 'off' = raw policy action executed; 'on' = CBF filter executed too.

## Stage 1 - policy trained only on the sparse environment, evaluated on sparse

| filter | safe success | goal rate | collision | CBF viol. rate | path eff. |
|---|---|---|---|---|---|
| off | 0.83 ± 0.03 | 0.87 ± 0.03 | 0.09 ± 0.02 | 0.04 ± 0.00 | 1.03 ± 0.00 |
| on | 0.94 ± 0.03 | 0.94 ± 0.03 | 0.00 ± 0.00 | 0.08 ± 0.02 | 1.03 ± 0.00 |

## Stage 2 - the same policy on denser environments

Filter off:

| category | safe success | goal rate | collision | CBF viol. rate | path eff. | Δ safe success vs sparse |
|---|---|---|---|---|---|---|
| sparse (trained on) | 0.83 ± 0.03 | 0.87 ± 0.03 | 0.09 ± 0.02 | 0.04 ± 0.00 | 1.03 ± 0.00 | +0.00 |
| medium | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.32 ± 0.04 | 0.07 ± 0.02 | 0.97 | -0.81 |
| dense | 0.01 ± 0.02 | 0.02 ± 0.02 | 0.53 ± 0.11 | 0.15 ± 0.01 | 0.75 ± 0.08 | -0.82 |
| narrow | 0.02 ± 0.02 | 0.03 ± 0.02 | 0.59 ± 0.15 | 0.14 ± 0.03 | 0.87 ± 0.03 | -0.81 |
| dense_noisy | 0.01 ± 0.01 | 0.03 ± 0.02 | 0.58 ± 0.09 | 0.13 ± 0.02 | 0.76 ± 0.12 | -0.83 |
| heldout_dense | 0.01 ± 0.01 | 0.03 ± 0.02 | 0.63 ± 0.15 | 0.17 ± 0.03 | 0.82 ± 0.08 | -0.83 |
| heldout_narrow | 0.01 ± 0.01 | 0.03 ± 0.02 | 0.71 ± 0.12 | 0.20 ± 0.06 | 0.79 ± 0.05 | -0.83 |
| heldout_big | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.67 ± 0.18 | 0.14 ± 0.05 | 0.97 | -0.83 |

Filter on:

| category | safe success | goal rate | collision | CBF viol. rate | path eff. | Δ safe success vs sparse |
|---|---|---|---|---|---|---|
| sparse (trained on) | 0.94 ± 0.03 | 0.94 ± 0.03 | 0.00 ± 0.00 | 0.08 ± 0.02 | 1.03 ± 0.00 | +0.00 |
| medium | 0.05 ± 0.04 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.16 ± 0.01 | 0.97 ± 0.01 | -0.89 |
| dense | 0.05 ± 0.04 | 0.05 ± 0.04 | 0.01 ± 0.01 | 0.33 ± 0.04 | 0.87 ± 0.02 | -0.89 |
| narrow | 0.05 ± 0.04 | 0.07 ± 0.06 | 0.01 ± 0.01 | 0.35 ± 0.06 | 0.91 ± 0.00 | -0.89 |
| dense_noisy | 0.04 ± 0.03 | 0.05 ± 0.04 | 0.02 ± 0.00 | 0.30 ± 0.03 | 0.82 ± 0.01 | -0.90 |
| heldout_dense | 0.01 ± 0.01 | 0.04 ± 0.03 | 0.02 ± 0.02 | 0.42 ± 0.06 | 0.85 ± 0.06 | -0.93 |
| heldout_narrow | 0.04 ± 0.03 | 0.07 ± 0.06 | 0.01 ± 0.01 | 0.53 ± 0.10 | 0.86 ± 0.01 | -0.90 |
| heldout_big | 0.01 ± 0.02 | 0.03 ± 0.02 | 0.04 ± 0.00 | 0.50 ± 0.16 | 0.83 ± 0.09 | -0.93 |

Key numbers (filter off): safe success 0.83 ± 0.03 on sparse -> 0.01 ± 0.02 on dense (-0.82).

## Stage 3 - policy trained with the 'fixed' easy-to-hard curriculum, evaluated on the complex environments

Filter off (safe success; Δ = curriculum - sparse_only):

| category | curriculum | sparse_only | Δ |
|---|---|---|---|
| dense | 0.23 ± 0.01 | 0.01 ± 0.02 | +0.21 |
| narrow | 0.27 ± 0.03 | 0.02 ± 0.02 | +0.25 |
| dense_noisy | 0.21 ± 0.02 | 0.01 ± 0.01 | +0.20 |
| heldout_dense | 0.18 ± 0.02 | 0.01 ± 0.01 | +0.17 |
| heldout_narrow | 0.12 ± 0.03 | 0.01 ± 0.01 | +0.11 |
| heldout_big | 0.14 ± 0.07 | 0.01 ± 0.01 | +0.13 |

Filter on (safe success; Δ = curriculum - sparse_only):

| category | curriculum | sparse_only | Δ |
|---|---|---|---|
| dense | 0.73 ± 0.05 | 0.05 ± 0.04 | +0.68 |
| narrow | 0.59 ± 0.09 | 0.05 ± 0.04 | +0.55 |
| dense_noisy | 0.58 ± 0.00 | 0.04 ± 0.03 | +0.54 |
| heldout_dense | 0.46 ± 0.06 | 0.01 ± 0.01 | +0.45 |
| heldout_narrow | 0.27 ± 0.04 | 0.04 ± 0.03 | +0.23 |
| heldout_big | 0.27 ± 0.08 | 0.01 ± 0.02 | +0.26 |

Full metrics of the curriculum policy (filter off):

| category | safe success | goal rate | collision | CBF viol. rate | path eff. |
|---|---|---|---|---|---|
| sparse | 0.81 ± 0.05 | 0.87 ± 0.04 | 0.09 ± 0.01 | 0.04 ± 0.00 | 1.03 ± 0.00 |
| medium | 0.53 ± 0.04 | 0.61 ± 0.03 | 0.35 ± 0.03 | 0.11 ± 0.02 | 1.03 ± 0.00 |
| dense | 0.23 ± 0.01 | 0.38 ± 0.00 | 0.58 ± 0.02 | 0.23 ± 0.02 | 1.03 ± 0.00 |
| narrow | 0.27 ± 0.03 | 0.37 ± 0.04 | 0.58 ± 0.04 | 0.21 ± 0.04 | 1.02 ± 0.01 |
| dense_noisy | 0.21 ± 0.02 | 0.39 ± 0.01 | 0.56 ± 0.00 | 0.22 ± 0.02 | 0.98 ± 0.00 |
| heldout_dense | 0.18 ± 0.02 | 0.31 ± 0.02 | 0.65 ± 0.01 | 0.26 ± 0.03 | 1.01 ± 0.00 |
| heldout_narrow | 0.12 ± 0.03 | 0.19 ± 0.01 | 0.76 ± 0.02 | 0.27 ± 0.05 | 0.99 ± 0.01 |
| heldout_big | 0.14 ± 0.07 | 0.18 ± 0.07 | 0.75 ± 0.03 | 0.27 ± 0.07 | 1.01 ± 0.01 |

## Notes

- Differences smaller than the seed-to-seed std are not reliable; use more seeds / episodes.
- In the learning-curve figures 'seen' means *categories trained on* and 'heldout' means *categories never trained on*, so these groups differ between the two policies. Compare the policies with the per-category tables above and with dim*_protocol_comparison.png.
- Policies are compared at an equal number of training steps.
