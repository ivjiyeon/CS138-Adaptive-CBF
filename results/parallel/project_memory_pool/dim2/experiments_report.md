# Experiment results (2D, safety=cbf)

- Methods: CBF + uniform (`cbf`), CBF + continuous learnability (`cbf_learnability`); reference for all differences: CBF + uniform
- Training steps per run: CBF + uniform: 2,000,000, CBF + continuous learnability: 2,000,000
- Final evaluation: 200 episodes per category on fixed seeded layouts
- Seeds finished: cbf=10, cbf_learnability=10
- Values are mean ± std over seeds. 'off' = raw policy action executed (what the policy itself has learned); 'on' = CBF filter executed too. Δ = method - reference; p = Welch t-test over seeds.

## 1. Overall - average over categories

Filter off, reference categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF + uniform | 0.60 ± 0.04 | 0.71 ± 0.04 | 0.20 ± 0.03 | 0.09 ± 0.02 | 0.07 ± 0.01 | 0.93 ± 0.01 |
| CBF + continuous learnability | 0.58 ± 0.03 | 0.71 ± 0.03 | 0.21 ± 0.03 | 0.09 ± 0.03 | 0.08 ± 0.01 | 0.93 ± 0.01 |

Filter on, reference categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF + uniform | 0.84 ± 0.02 | 0.86 ± 0.03 | 0.00 ± 0.00 | 0.14 ± 0.03 | 0.12 ± 0.03 | 0.91 ± 0.01 |
| CBF + continuous learnability | 0.83 ± 0.02 | 0.86 ± 0.02 | 0.00 ± 0.00 | 0.14 ± 0.02 | 0.13 ± 0.02 | 0.92 ± 0.01 |

Filter off, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF + uniform | 0.34 ± 0.04 | 0.46 ± 0.04 | 0.20 ± 0.06 | 0.34 ± 0.05 | 0.09 ± 0.02 | 0.88 ± 0.01 |
| CBF + continuous learnability | 0.32 ± 0.03 | 0.45 ± 0.03 | 0.23 ± 0.06 | 0.32 ± 0.05 | 0.10 ± 0.02 | 0.88 ± 0.01 |

Filter on, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF + uniform | 0.48 ± 0.03 | 0.54 ± 0.04 | 0.01 ± 0.01 | 0.45 ± 0.04 | 0.14 ± 0.03 | 0.85 ± 0.01 |
| CBF + continuous learnability | 0.48 ± 0.03 | 0.55 ± 0.03 | 0.02 ± 0.01 | 0.44 ± 0.03 | 0.19 ± 0.04 | 0.86 ± 0.01 |

## 2. Difference to the reference (per-seed averages over the category group)

Filter off, reference categories:

| method | metric | CBF + uniform | method | Δ | p |
|---|---|---|---|---|---|
| CBF + continuous learnability | safe success | 0.60 ± 0.04 | 0.58 ± 0.03 | -0.02 | -- |
| CBF + continuous learnability | collision | 0.20 ± 0.03 | 0.21 ± 0.03 | +0.01 | -- |
| CBF + continuous learnability | timeout | 0.09 ± 0.02 | 0.09 ± 0.03 | -0.00 | -- |
| CBF + continuous learnability | CBF viol. rate | 0.07 ± 0.01 | 0.08 ± 0.01 | +0.01 | -- |
| CBF + continuous learnability | CBF viol. rate near obstacles | 0.37 ± 0.04 | 0.37 ± 0.05 | -0.00 | -- |

Filter on, reference categories:

| method | metric | CBF + uniform | method | Δ | p |
|---|---|---|---|---|---|
| CBF + continuous learnability | safe success | 0.84 ± 0.02 | 0.83 ± 0.02 | -0.01 | -- |
| CBF + continuous learnability | collision | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| CBF + continuous learnability | timeout | 0.14 ± 0.03 | 0.14 ± 0.02 | +0.00 | -- |
| CBF + continuous learnability | CBF viol. rate | 0.12 ± 0.03 | 0.13 ± 0.02 | +0.02 | -- |
| CBF + continuous learnability | CBF viol. rate near obstacles | 0.43 ± 0.04 | 0.43 ± 0.05 | +0.00 | -- |

Filter off, held-out categories:

| method | metric | CBF + uniform | method | Δ | p |
|---|---|---|---|---|---|
| CBF + continuous learnability | safe success | 0.34 ± 0.04 | 0.32 ± 0.03 | -0.01 | -- |
| CBF + continuous learnability | collision | 0.20 ± 0.06 | 0.23 ± 0.06 | +0.03 | -- |
| CBF + continuous learnability | timeout | 0.34 ± 0.05 | 0.32 ± 0.05 | -0.03 | -- |
| CBF + continuous learnability | CBF viol. rate | 0.09 ± 0.02 | 0.10 ± 0.02 | +0.01 | -- |
| CBF + continuous learnability | CBF viol. rate near obstacles | 0.23 ± 0.03 | 0.23 ± 0.04 | -0.00 | -- |

Filter on, held-out categories:

| method | metric | CBF + uniform | method | Δ | p |
|---|---|---|---|---|---|
| CBF + continuous learnability | safe success | 0.48 ± 0.03 | 0.48 ± 0.03 | -0.00 | -- |
| CBF + continuous learnability | collision | 0.01 ± 0.01 | 0.02 ± 0.01 | +0.00 | -- |
| CBF + continuous learnability | timeout | 0.45 ± 0.04 | 0.44 ± 0.03 | -0.01 | -- |
| CBF + continuous learnability | CBF viol. rate | 0.14 ± 0.03 | 0.19 ± 0.04 | +0.05 | -- |
| CBF + continuous learnability | CBF viol. rate near obstacles | 0.30 ± 0.03 | 0.35 ± 0.06 | +0.05 | -- |

## 3. Per category

Filter off (safe success):

| category | CBF + uniform | CBF + continuous learnability | Δ | p |
|---|---|---|---|---|
| sparse | 0.77 ± 0.04 | 0.74 ± 0.06 | -0.03 | -- |
| medium | 0.68 ± 0.03 | 0.66 ± 0.04 | -0.02 | -- |
| dense | 0.51 ± 0.07 | 0.49 ± 0.05 | -0.02 | -- |
| narrow | 0.51 ± 0.04 | 0.51 ± 0.04 | -0.01 | -- |
| dense_noisy | 0.51 ± 0.05 | 0.49 ± 0.05 | -0.02 | -- |
| heldout_dense (held-out) | 0.43 ± 0.04 | 0.40 ± 0.02 | -0.03 | -- |
| heldout_narrow (held-out) | 0.32 ± 0.04 | 0.31 ± 0.04 | -0.01 | -- |
| heldout_big (held-out) | 0.25 ± 0.05 | 0.26 ± 0.07 | +0.00 | -- |

Filter on (safe success):

| category | CBF + uniform | CBF + continuous learnability | Δ | p |
|---|---|---|---|---|
| sparse | 0.91 ± 0.06 | 0.87 ± 0.08 | -0.04 | -- |
| medium | 0.90 ± 0.03 | 0.90 ± 0.02 | -0.00 | -- |
| dense | 0.85 ± 0.04 | 0.85 ± 0.03 | +0.00 | -- |
| narrow | 0.70 ± 0.03 | 0.71 ± 0.05 | +0.01 | -- |
| dense_noisy | 0.82 ± 0.02 | 0.80 ± 0.02 | -0.02 | -- |
| heldout_dense (held-out) | 0.68 ± 0.02 | 0.67 ± 0.02 | -0.01 | -- |
| heldout_narrow (held-out) | 0.44 ± 0.03 | 0.44 ± 0.04 | -0.00 | -- |
| heldout_big (held-out) | 0.31 ± 0.06 | 0.32 ± 0.06 | +0.01 | -- |

Filter off (collision rate):

| category | CBF + uniform | CBF + continuous learnability | Δ | p |
|---|---|---|---|---|
| sparse | 0.09 ± 0.02 | 0.10 ± 0.01 | +0.00 | -- |
| medium | 0.16 ± 0.02 | 0.16 ± 0.02 | +0.00 | -- |
| dense | 0.27 ± 0.06 | 0.27 ± 0.06 | +0.00 | -- |
| narrow | 0.19 ± 0.04 | 0.22 ± 0.05 | +0.03 | -- |
| dense_noisy | 0.28 ± 0.05 | 0.29 ± 0.05 | +0.01 | -- |
| heldout_dense (held-out) | 0.26 ± 0.06 | 0.28 ± 0.07 | +0.02 | -- |
| heldout_narrow (held-out) | 0.18 ± 0.05 | 0.20 ± 0.06 | +0.02 | -- |
| heldout_big (held-out) | 0.16 ± 0.07 | 0.20 ± 0.09 | +0.05 | -- |

Filter on (collision rate):

| category | CBF + uniform | CBF + continuous learnability | Δ | p |
|---|---|---|---|---|
| sparse | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| medium | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.00 | -- |
| dense | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| narrow | 0.01 ± 0.00 | 0.02 ± 0.01 | +0.01 | -- |
| dense_noisy | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| heldout_dense (held-out) | 0.01 ± 0.00 | 0.01 ± 0.00 | +0.00 | -- |
| heldout_narrow (held-out) | 0.01 ± 0.01 | 0.01 ± 0.00 | +0.00 | -- |
| heldout_big (held-out) | 0.03 ± 0.02 | 0.03 ± 0.01 | -0.00 | -- |

## 4. Full metrics per method

CBF + uniform, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.77 ± 0.04 | 0.82 ± 0.05 | 0.09 ± 0.02 | 0.09 ± 0.05 | 0.02 ± 0.01 | 0.96 ± 0.00 |
| medium | 0.68 ± 0.03 | 0.78 ± 0.04 | 0.16 ± 0.02 | 0.06 ± 0.02 | 0.05 ± 0.01 | 0.95 ± 0.01 |
| dense | 0.51 ± 0.07 | 0.67 ± 0.06 | 0.27 ± 0.06 | 0.07 ± 0.03 | 0.09 ± 0.02 | 0.94 ± 0.01 |
| narrow | 0.51 ± 0.04 | 0.62 ± 0.05 | 0.19 ± 0.04 | 0.19 ± 0.04 | 0.06 ± 0.02 | 0.92 ± 0.01 |
| dense_noisy | 0.51 ± 0.05 | 0.68 ± 0.05 | 0.28 ± 0.05 | 0.04 ± 0.02 | 0.12 ± 0.02 | 0.88 ± 0.02 |
| heldout_dense | 0.43 ± 0.04 | 0.62 ± 0.04 | 0.26 ± 0.06 | 0.12 ± 0.03 | 0.12 ± 0.03 | 0.89 ± 0.01 |
| heldout_narrow | 0.32 ± 0.04 | 0.45 ± 0.05 | 0.18 ± 0.05 | 0.38 ± 0.06 | 0.08 ± 0.02 | 0.86 ± 0.02 |
| heldout_big | 0.25 ± 0.05 | 0.31 ± 0.05 | 0.16 ± 0.07 | 0.53 ± 0.08 | 0.07 ± 0.03 | 0.88 ± 0.01 |

CBF + uniform, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.91 ± 0.06 | 0.91 ± 0.06 | 0.00 ± 0.00 | 0.09 ± 0.06 | 0.03 ± 0.01 | 0.96 ± 0.00 |
| medium | 0.90 ± 0.03 | 0.90 ± 0.03 | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.10 ± 0.02 | 0.94 ± 0.01 |
| dense | 0.85 ± 0.04 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.15 ± 0.04 | 0.16 ± 0.06 | 0.92 ± 0.01 |
| narrow | 0.70 ± 0.03 | 0.72 ± 0.04 | 0.01 ± 0.00 | 0.27 ± 0.04 | 0.12 ± 0.04 | 0.90 ± 0.01 |
| dense_noisy | 0.82 ± 0.02 | 0.91 ± 0.02 | 0.00 ± 0.00 | 0.09 ± 0.02 | 0.16 ± 0.03 | 0.84 ± 0.02 |
| heldout_dense | 0.68 ± 0.02 | 0.75 ± 0.03 | 0.01 ± 0.00 | 0.25 ± 0.03 | 0.16 ± 0.03 | 0.85 ± 0.01 |
| heldout_narrow | 0.44 ± 0.03 | 0.51 ± 0.04 | 0.01 ± 0.01 | 0.48 ± 0.04 | 0.13 ± 0.04 | 0.84 ± 0.02 |
| heldout_big | 0.31 ± 0.06 | 0.36 ± 0.07 | 0.03 ± 0.02 | 0.61 ± 0.06 | 0.13 ± 0.05 | 0.85 ± 0.02 |

CBF + continuous learnability, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.74 ± 0.06 | 0.79 ± 0.07 | 0.10 ± 0.01 | 0.11 ± 0.07 | 0.02 ± 0.01 | 0.96 ± 0.01 |
| medium | 0.66 ± 0.04 | 0.78 ± 0.03 | 0.16 ± 0.02 | 0.06 ± 0.02 | 0.05 ± 0.01 | 0.95 ± 0.01 |
| dense | 0.49 ± 0.05 | 0.66 ± 0.05 | 0.27 ± 0.06 | 0.07 ± 0.03 | 0.11 ± 0.02 | 0.95 ± 0.01 |
| narrow | 0.51 ± 0.04 | 0.62 ± 0.05 | 0.22 ± 0.05 | 0.16 ± 0.06 | 0.08 ± 0.03 | 0.92 ± 0.01 |
| dense_noisy | 0.49 ± 0.05 | 0.68 ± 0.04 | 0.29 ± 0.05 | 0.04 ± 0.02 | 0.12 ± 0.02 | 0.89 ± 0.01 |
| heldout_dense | 0.40 ± 0.02 | 0.60 ± 0.03 | 0.28 ± 0.07 | 0.12 ± 0.05 | 0.12 ± 0.02 | 0.90 ± 0.01 |
| heldout_narrow | 0.31 ± 0.04 | 0.45 ± 0.04 | 0.20 ± 0.06 | 0.35 ± 0.05 | 0.10 ± 0.02 | 0.87 ± 0.01 |
| heldout_big | 0.26 ± 0.07 | 0.31 ± 0.07 | 0.20 ± 0.09 | 0.48 ± 0.08 | 0.08 ± 0.02 | 0.88 ± 0.02 |

CBF + continuous learnability, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.87 ± 0.08 | 0.87 ± 0.08 | 0.00 ± 0.00 | 0.13 ± 0.08 | 0.03 ± 0.01 | 0.96 ± 0.01 |
| medium | 0.90 ± 0.02 | 0.90 ± 0.03 | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.08 ± 0.02 | 0.94 ± 0.01 |
| dense | 0.85 ± 0.03 | 0.86 ± 0.03 | 0.00 ± 0.00 | 0.14 ± 0.03 | 0.18 ± 0.04 | 0.92 ± 0.01 |
| narrow | 0.71 ± 0.05 | 0.75 ± 0.04 | 0.02 ± 0.01 | 0.24 ± 0.04 | 0.17 ± 0.05 | 0.90 ± 0.01 |
| dense_noisy | 0.80 ± 0.02 | 0.91 ± 0.01 | 0.00 ± 0.00 | 0.09 ± 0.01 | 0.19 ± 0.03 | 0.85 ± 0.01 |
| heldout_dense | 0.67 ± 0.02 | 0.75 ± 0.03 | 0.01 ± 0.00 | 0.24 ± 0.03 | 0.20 ± 0.05 | 0.86 ± 0.01 |
| heldout_narrow | 0.44 ± 0.04 | 0.53 ± 0.04 | 0.01 ± 0.00 | 0.46 ± 0.04 | 0.19 ± 0.04 | 0.84 ± 0.01 |
| heldout_big | 0.32 ± 0.06 | 0.36 ± 0.06 | 0.03 ± 0.01 | 0.61 ± 0.06 | 0.17 ± 0.06 | 0.87 ± 0.02 |

## Notes

- Differences smaller than the seed-to-seed std are not reliable. With few seeds the p-values have little power, and many comparisons are shown, so single small p-values are expected by chance.
- The pooled CBF violation rate depends on the outcome mix and is not comparable between filter off and on (see CHANGES.md section 4); 'near obstacles' normalizes for exposure.
- Seen denotes the fixed reference suite. Continuous policies sample interpolated tasks.
- Training rewards depend on the sampled tasks. Compare policies on shared evaluations.
