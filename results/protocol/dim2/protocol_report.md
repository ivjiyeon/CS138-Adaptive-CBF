# Protocol results (2D, safety=cbf)

- Stage 1: sparse-only training, 2,000,000 steps
- Stage 2: 'adaptive' curriculum on top of stage 1, 2,000,000 additional steps (the stage-2 policy has had 4,000,000 steps in total)
- Final evaluation: 200 episodes per category on fixed seeded layouts
- Seeds finished: sparse_only=5, curriculum=5
- Values are mean ± std over seeds. 'off' = raw policy action executed; 'on' = CBF filter executed too.

## Stage 1 - policy trained only on the sparse environment

On the category it was trained on:

| filter | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| off | 0.89 ± 0.01 | 0.94 ± 0.01 | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.03 ± 0.00 | 0.98 ± 0.00 |
| on | 0.99 ± 0.01 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.04 ± 0.01 | 0.98 ± 0.00 |

Transfer to every other category (no further training):

Filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. | Δ safe success vs sparse |
|---|---|---|---|---|---|---|---|
| sparse (trained on) | 0.89 ± 0.01 | 0.94 ± 0.01 | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.03 ± 0.00 | 0.98 ± 0.00 | +0.00 |
| medium | 0.72 ± 0.02 | 0.82 ± 0.02 | 0.18 ± 0.02 | 0.00 ± 0.00 | 0.08 ± 0.01 | 0.98 ± 0.00 | -0.16 |
| dense | 0.52 ± 0.02 | 0.66 ± 0.01 | 0.34 ± 0.01 | 0.00 ± 0.00 | 0.16 ± 0.00 | 0.97 ± 0.00 | -0.37 |
| narrow | 0.53 ± 0.03 | 0.63 ± 0.03 | 0.37 ± 0.03 | 0.00 ± 0.01 | 0.15 ± 0.01 | 0.96 ± 0.00 | -0.36 |
| dense_noisy | 0.51 ± 0.01 | 0.62 ± 0.02 | 0.37 ± 0.02 | 0.01 ± 0.00 | 0.16 ± 0.00 | 0.92 ± 0.00 | -0.38 |
| heldout_dense | 0.38 ± 0.02 | 0.53 ± 0.02 | 0.47 ± 0.01 | 0.01 ± 0.01 | 0.21 ± 0.01 | 0.94 ± 0.00 | -0.51 |
| heldout_narrow | 0.32 ± 0.02 | 0.43 ± 0.01 | 0.56 ± 0.02 | 0.01 ± 0.01 | 0.26 ± 0.02 | 0.93 ± 0.01 | -0.56 |
| heldout_big | 0.32 ± 0.03 | 0.41 ± 0.04 | 0.58 ± 0.02 | 0.01 ± 0.01 | 0.25 ± 0.01 | 0.94 ± 0.01 | -0.56 |

Filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. | Δ safe success vs sparse |
|---|---|---|---|---|---|---|---|
| sparse (trained on) | 0.99 ± 0.01 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.04 ± 0.01 | 0.98 ± 0.00 | +0.00 |
| medium | 0.96 ± 0.01 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.01 | 0.19 ± 0.01 | 0.97 ± 0.00 | -0.04 |
| dense | 0.86 ± 0.03 | 0.87 ± 0.03 | 0.00 ± 0.00 | 0.13 ± 0.03 | 0.38 ± 0.02 | 0.96 ± 0.00 | -0.14 |
| narrow | 0.70 ± 0.01 | 0.79 ± 0.03 | 0.00 ± 0.00 | 0.21 ± 0.03 | 0.46 ± 0.01 | 0.94 ± 0.00 | -0.30 |
| dense_noisy | 0.66 ± 0.02 | 0.87 ± 0.01 | 0.00 ± 0.00 | 0.13 ± 0.01 | 0.37 ± 0.01 | 0.89 ± 0.00 | -0.33 |
| heldout_dense | 0.56 ± 0.03 | 0.72 ± 0.03 | 0.00 ± 0.00 | 0.28 ± 0.03 | 0.56 ± 0.01 | 0.91 ± 0.00 | -0.44 |
| heldout_narrow | 0.40 ± 0.01 | 0.55 ± 0.02 | 0.00 ± 0.00 | 0.45 ± 0.02 | 0.68 ± 0.02 | 0.91 ± 0.00 | -0.59 |
| heldout_big | 0.41 ± 0.02 | 0.48 ± 0.03 | 0.00 ± 0.00 | 0.52 ± 0.03 | 0.72 ± 0.02 | 0.93 ± 0.01 | -0.59 |


## Stage 2 - 'adaptive' curriculum continued from the stage-1 policy

Filter off (safe success; Δ = stage 2 - stage 1):

| category | stage 2 | stage 1 | Δ |
|---|---|---|---|
| sparse | 0.80 ± 0.03 | 0.89 ± 0.01 | -0.09 |
| medium | 0.76 ± 0.04 | 0.72 ± 0.02 | +0.03 |
| dense | 0.65 ± 0.03 | 0.52 ± 0.02 | +0.13 |
| narrow | 0.64 ± 0.03 | 0.53 ± 0.03 | +0.11 |
| dense_noisy | 0.61 ± 0.02 | 0.51 ± 0.01 | +0.10 |
| heldout_dense | 0.54 ± 0.02 | 0.38 ± 0.02 | +0.17 |
| heldout_narrow | 0.41 ± 0.02 | 0.32 ± 0.02 | +0.09 |
| heldout_big | 0.38 ± 0.03 | 0.32 ± 0.03 | +0.05 |

Filter on (safe success; Δ = stage 2 - stage 1):

| category | stage 2 | stage 1 | Δ |
|---|---|---|---|
| sparse | 0.84 ± 0.03 | 0.99 ± 0.01 | -0.16 |
| medium | 0.86 ± 0.05 | 0.96 ± 0.01 | -0.10 |
| dense | 0.78 ± 0.05 | 0.86 ± 0.03 | -0.07 |
| narrow | 0.68 ± 0.03 | 0.70 ± 0.01 | -0.01 |
| dense_noisy | 0.64 ± 0.02 | 0.66 ± 0.02 | -0.03 |
| heldout_dense | 0.56 ± 0.02 | 0.56 ± 0.03 | +0.01 |
| heldout_narrow | 0.44 ± 0.02 | 0.40 ± 0.01 | +0.03 |
| heldout_big | 0.41 ± 0.02 | 0.41 ± 0.02 | -0.00 |

Average over the complex categories (dense, narrow, dense_noisy, heldout_dense, heldout_narrow, heldout_big), per seed then mean ± std:

| filter | metric | stage 1 | stage 2 | Δ |
|---|---|---|---|---|
| off | safe success | 0.43 ± 0.01 | 0.54 ± 0.02 | +0.11 |
| off | goal rate | 0.55 ± 0.02 | 0.66 ± 0.03 | +0.11 |
| off | collision | 0.45 ± 0.01 | 0.09 ± 0.02 | -0.36 |
| off | timeout | 0.01 ± 0.00 | 0.25 ± 0.02 | +0.25 |
| off | CBF viol. rate | 0.20 ± 0.01 | 0.15 ± 0.03 | -0.05 |
| off | path eff. | 0.94 ± 0.00 | 0.89 ± 0.01 | -0.05 |
| off | CBF viol. rate near obstacles | 0.53 ± 0.03 | 0.24 ± 0.04 | -0.29 |
| on | safe success | 0.60 ± 0.01 | 0.58 ± 0.03 | -0.01 |
| on | goal rate | 0.71 ± 0.02 | 0.66 ± 0.03 | -0.05 |
| on | collision | 0.00 ± 0.00 | 0.01 ± 0.00 | +0.01 |
| on | timeout | 0.28 ± 0.02 | 0.33 ± 0.02 | +0.05 |
| on | CBF viol. rate | 0.53 ± 0.01 | 0.19 ± 0.03 | -0.34 |
| on | path eff. | 0.92 ± 0.00 | 0.90 ± 0.01 | -0.03 |
| on | CBF viol. rate near obstacles | 0.82 ± 0.02 | 0.30 ± 0.05 | -0.51 |

Full metrics of the stage-2 policy (filter off):

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.80 ± 0.03 | 0.82 ± 0.03 | 0.03 ± 0.02 | 0.15 ± 0.03 | 0.02 ± 0.00 | 0.97 ± 0.00 |
| medium | 0.76 ± 0.04 | 0.82 ± 0.04 | 0.05 ± 0.02 | 0.12 ± 0.05 | 0.07 ± 0.01 | 0.96 ± 0.00 |
| dense | 0.65 ± 0.03 | 0.77 ± 0.05 | 0.07 ± 0.02 | 0.16 ± 0.05 | 0.15 ± 0.03 | 0.94 ± 0.00 |
| narrow | 0.64 ± 0.03 | 0.74 ± 0.03 | 0.06 ± 0.02 | 0.20 ± 0.02 | 0.12 ± 0.01 | 0.92 ± 0.01 |
| dense_noisy | 0.61 ± 0.02 | 0.76 ± 0.03 | 0.10 ± 0.03 | 0.13 ± 0.03 | 0.13 ± 0.02 | 0.86 ± 0.01 |
| heldout_dense | 0.54 ± 0.02 | 0.67 ± 0.04 | 0.08 ± 0.03 | 0.25 ± 0.05 | 0.15 ± 0.04 | 0.87 ± 0.00 |
| heldout_narrow | 0.41 ± 0.02 | 0.54 ± 0.01 | 0.10 ± 0.02 | 0.37 ± 0.02 | 0.18 ± 0.04 | 0.86 ± 0.01 |
| heldout_big | 0.38 ± 0.03 | 0.45 ± 0.02 | 0.13 ± 0.06 | 0.42 ± 0.05 | 0.17 ± 0.04 | 0.90 ± 0.01 |

Full metrics of the stage-2 policy (filter on):

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.84 ± 0.03 | 0.84 ± 0.03 | 0.00 ± 0.00 | 0.16 ± 0.03 | 0.02 ± 0.01 | 0.97 ± 0.00 |
| medium | 0.86 ± 0.05 | 0.86 ± 0.05 | 0.00 ± 0.00 | 0.14 ± 0.05 | 0.10 ± 0.01 | 0.96 ± 0.00 |
| dense | 0.78 ± 0.05 | 0.79 ± 0.05 | 0.00 ± 0.00 | 0.21 ± 0.05 | 0.18 ± 0.04 | 0.95 ± 0.00 |
| narrow | 0.68 ± 0.03 | 0.74 ± 0.03 | 0.01 ± 0.00 | 0.25 ± 0.03 | 0.16 ± 0.02 | 0.93 ± 0.01 |
| dense_noisy | 0.64 ± 0.02 | 0.80 ± 0.04 | 0.00 ± 0.00 | 0.19 ± 0.03 | 0.16 ± 0.03 | 0.86 ± 0.01 |
| heldout_dense | 0.56 ± 0.02 | 0.68 ± 0.04 | 0.01 ± 0.00 | 0.31 ± 0.03 | 0.19 ± 0.04 | 0.88 ± 0.00 |
| heldout_narrow | 0.44 ± 0.02 | 0.52 ± 0.02 | 0.01 ± 0.01 | 0.48 ± 0.02 | 0.23 ± 0.04 | 0.87 ± 0.01 |
| heldout_big | 0.41 ± 0.02 | 0.44 ± 0.01 | 0.02 ± 0.01 | 0.55 ± 0.01 | 0.22 ± 0.06 | 0.91 ± 0.01 |


## Notes

- Differences smaller than the seed-to-seed std are not reliable; use more seeds / episodes.
- The stage-2 policy continues the stage-1 policy of the SAME seed (weights and observation statistics), so the two are paired by seed, and stage 2 has seen more training steps in total. A control that continues sparse-only training for the same extra steps is not part of this protocol.
- metrics.csv / train_losses.csv of stage 2 count steps from 0 again (additional steps).
- The stage-1 policy only ever sees the 2 nearest obstacles (observation mask, see src/agent.py): obstacle slots 3-5 never varied during its training. In stage 2 all slots are visible and the previously untrained input weights start learning.
- In the learning-curve figures 'seen' means *categories trained on* and 'heldout' means *categories never trained on*, so these groups differ between the two stages. Compare the stages with the per-category tables above and with protocol_comparison.png.
- The pooled CBF violation rate depends on the outcome mix (timeouts dilute it); see violation_rate_near and CHANGES.md section 4.
