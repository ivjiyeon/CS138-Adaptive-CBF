# Protocol results (3D, safety=cbf)

- Training steps per policy: 1,000,000
- Final evaluation: 50 episodes per category on fixed seeded layouts
- Seeds finished: sparse_only=3, curriculum=3
- Values are mean ± std over seeds. 'off' = raw policy action executed; 'on' = CBF filter executed too.

## Stage 1 - policy trained only on the sparse environment, evaluated on sparse

| filter | safe success | goal rate | collision | CBF viol. rate | path eff. |
|---|---|---|---|---|---|
| off | 0.89 ± 0.10 | 0.89 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.03 ± 0.00 |
| on | 0.89 ± 0.10 | 0.89 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.03 ± 0.00 |

## Stage 2 - the same policy on denser environments

Filter off:

| category | safe success | goal rate | collision | CBF viol. rate | path eff. | Δ safe success vs sparse |
|---|---|---|---|---|---|---|
| sparse (trained on) | 0.89 ± 0.10 | 0.89 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.03 ± 0.00 | +0.00 |
| medium | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | -- | -0.89 |
| dense | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.02 | 0.02 ± 0.01 | -- | -0.89 |
| narrow | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.20 ± 0.03 | 0.03 ± 0.01 | -- | -0.89 |
| dense_noisy | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.03 | 0.02 ± 0.01 | -- | -0.89 |
| heldout_dense | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.13 ± 0.03 | 0.03 ± 0.00 | 0.84 | -0.89 |
| heldout_narrow | 0.01 ± 0.01 | 0.01 ± 0.02 | 0.27 ± 0.06 | 0.05 ± 0.01 | 0.78 | -0.88 |
| heldout_big | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.34 ± 0.02 | 0.06 ± 0.01 | -- | -0.89 |

Filter on:

| category | safe success | goal rate | collision | CBF viol. rate | path eff. | Δ safe success vs sparse |
|---|---|---|---|---|---|---|
| sparse (trained on) | 0.89 ± 0.10 | 0.89 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.03 ± 0.00 | +0.00 |
| medium | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.86 | -0.88 |
| dense | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.02 | -- | -0.89 |
| narrow | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.03 | -- | -0.89 |
| dense_noisy | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | -- | -0.89 |
| heldout_dense | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 | -- | -0.89 |
| heldout_narrow | 0.01 ± 0.02 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.79 | -0.87 |
| heldout_big | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.02 | -- | -0.89 |

Key numbers (filter off): safe success 0.89 ± 0.10 on sparse -> 0.00 ± 0.00 on dense (-0.89).

## Stage 3 - policy trained with the 'fixed' easy-to-hard curriculum, evaluated on the complex environments

Filter off (safe success; Δ = curriculum - sparse_only):

| category | curriculum | sparse_only | Δ |
|---|---|---|---|
| dense | 0.73 ± 0.01 | 0.00 ± 0.00 | +0.73 |
| narrow | 0.73 ± 0.02 | 0.00 ± 0.00 | +0.73 |
| dense_noisy | 0.77 ± 0.01 | 0.00 ± 0.00 | +0.77 |
| heldout_dense | 0.66 ± 0.04 | 0.00 ± 0.00 | +0.66 |
| heldout_narrow | 0.51 ± 0.04 | 0.01 ± 0.01 | +0.51 |
| heldout_big | 0.35 ± 0.05 | 0.00 ± 0.00 | +0.35 |

Filter on (safe success; Δ = curriculum - sparse_only):

| category | curriculum | sparse_only | Δ |
|---|---|---|---|
| dense | 0.89 ± 0.02 | 0.00 ± 0.00 | +0.89 |
| narrow | 0.89 ± 0.04 | 0.00 ± 0.00 | +0.89 |
| dense_noisy | 0.87 ± 0.02 | 0.00 ± 0.00 | +0.87 |
| heldout_dense | 0.86 ± 0.04 | 0.00 ± 0.00 | +0.86 |
| heldout_narrow | 0.76 ± 0.10 | 0.01 ± 0.02 | +0.75 |
| heldout_big | 0.63 ± 0.08 | 0.00 ± 0.00 | +0.63 |

Full metrics of the curriculum policy (filter off):

| category | safe success | goal rate | collision | CBF viol. rate | path eff. |
|---|---|---|---|---|---|
| sparse | 0.85 ± 0.07 | 0.85 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.02 ± 0.00 |
| medium | 0.75 ± 0.03 | 0.75 ± 0.02 | 0.10 ± 0.02 | 0.02 ± 0.00 | 1.02 ± 0.00 |
| dense | 0.73 ± 0.01 | 0.78 ± 0.03 | 0.12 ± 0.02 | 0.03 ± 0.00 | 1.02 ± 0.00 |
| narrow | 0.73 ± 0.02 | 0.78 ± 0.02 | 0.17 ± 0.01 | 0.05 ± 0.00 | 1.01 ± 0.00 |
| dense_noisy | 0.77 ± 0.01 | 0.82 ± 0.03 | 0.12 ± 0.02 | 0.03 ± 0.00 | 0.94 ± 0.00 |
| heldout_dense | 0.66 ± 0.04 | 0.74 ± 0.04 | 0.17 ± 0.01 | 0.06 ± 0.00 | 0.98 ± 0.00 |
| heldout_narrow | 0.51 ± 0.04 | 0.68 ± 0.06 | 0.23 ± 0.02 | 0.08 ± 0.01 | 0.97 ± 0.01 |
| heldout_big | 0.35 ± 0.05 | 0.48 ± 0.07 | 0.34 ± 0.03 | 0.09 ± 0.01 | 1.00 ± 0.01 |

## Notes

- Differences smaller than the seed-to-seed std are not reliable; use more seeds / episodes.
- In the learning-curve figures 'seen' means *categories trained on* and 'heldout' means *categories never trained on*, so these groups differ between the two policies. Compare the policies with the per-category tables above and with dim*_protocol_comparison.png.
- Policies are compared at an equal number of training steps.
