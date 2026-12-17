# Experiment results (2D, safety=cbf)

- Methods: CBF-RL (`cbf`), CBF-RL + adaptive curriculum (`cbf_adaptive`); reference for all differences: CBF-RL
- Training steps per run: CBF-RL: 2,000,000, CBF-RL + adaptive curriculum: 2,000,000
- Final evaluation: 200 episodes per category on fixed seeded layouts
- Seeds finished: cbf=5, cbf_adaptive=5
- Values are mean ± std over seeds. 'off' = raw policy action executed (what the policy itself has learned); 'on' = CBF filter executed too. Δ = method - reference; p = Welch t-test over seeds.

## 1. Overall - average over categories

Filter off, trained-on categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.69 ± 0.01 | 0.76 ± 0.02 | 0.09 ± 0.01 | 0.15 ± 0.03 | 0.05 ± 0.01 | 0.88 ± 0.01 |
| CBF-RL + adaptive curriculum | 0.66 ± 0.03 | 0.73 ± 0.03 | 0.10 ± 0.02 | 0.17 ± 0.03 | 0.04 ± 0.01 | 0.88 ± 0.01 |

Filter on, trained-on categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.77 ± 0.02 | 0.82 ± 0.03 | 0.00 ± 0.00 | 0.17 ± 0.03 | 0.09 ± 0.02 | 0.88 ± 0.01 |
| CBF-RL + adaptive curriculum | 0.75 ± 0.03 | 0.80 ± 0.03 | 0.00 ± 0.00 | 0.19 ± 0.03 | 0.09 ± 0.02 | 0.88 ± 0.01 |

Filter off, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.40 ± 0.01 | 0.44 ± 0.03 | 0.10 ± 0.03 | 0.46 ± 0.05 | 0.05 ± 0.01 | 0.78 ± 0.03 |
| CBF-RL + adaptive curriculum | 0.41 ± 0.03 | 0.46 ± 0.04 | 0.11 ± 0.02 | 0.43 ± 0.05 | 0.07 ± 0.02 | 0.78 ± 0.01 |

Filter on, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.41 ± 0.01 | 0.48 ± 0.04 | 0.00 ± 0.00 | 0.51 ± 0.04 | 0.11 ± 0.03 | 0.77 ± 0.02 |
| CBF-RL + adaptive curriculum | 0.42 ± 0.04 | 0.50 ± 0.04 | 0.01 ± 0.00 | 0.49 ± 0.04 | 0.13 ± 0.04 | 0.77 ± 0.01 |

## 2. Difference to the reference (per-seed averages over the category group)

Filter off, trained-on categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.69 ± 0.01 | 0.66 ± 0.03 | -0.03 | -- |
| CBF-RL + adaptive curriculum | collision | 0.09 ± 0.01 | 0.10 ± 0.02 | +0.01 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.15 ± 0.03 | 0.17 ± 0.03 | +0.01 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.05 ± 0.01 | 0.04 ± 0.01 | -0.00 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.19 ± 0.02 | 0.20 ± 0.01 | +0.01 | -- |

Filter on, trained-on categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.77 ± 0.02 | 0.75 ± 0.03 | -0.02 | -- |
| CBF-RL + adaptive curriculum | collision | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.17 ± 0.03 | 0.19 ± 0.03 | +0.02 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.09 ± 0.02 | 0.09 ± 0.02 | +0.00 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.32 ± 0.05 | 0.33 ± 0.02 | +0.01 | -- |

Filter off, held-out categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.40 ± 0.01 | 0.41 ± 0.03 | +0.02 | -- |
| CBF-RL + adaptive curriculum | collision | 0.10 ± 0.03 | 0.11 ± 0.02 | +0.01 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.46 ± 0.05 | 0.43 ± 0.05 | -0.03 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.05 ± 0.01 | 0.07 ± 0.02 | +0.01 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.14 ± 0.03 | 0.15 ± 0.02 | +0.01 | -- |

Filter on, held-out categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.41 ± 0.01 | 0.42 ± 0.04 | +0.02 | -- |
| CBF-RL + adaptive curriculum | collision | 0.00 ± 0.00 | 0.01 ± 0.00 | +0.00 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.51 ± 0.04 | 0.49 ± 0.04 | -0.02 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.11 ± 0.03 | 0.13 ± 0.04 | +0.02 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.26 ± 0.04 | 0.27 ± 0.02 | +0.01 | -- |

## 3. Per category

Filter off (safe success):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.80 ± 0.05 | 0.73 ± 0.04 | -0.07 | -- |
| medium | 0.73 ± 0.01 | 0.68 ± 0.05 | -0.05 | -- |
| dense | 0.67 ± 0.02 | 0.64 ± 0.03 | -0.03 | -- |
| narrow | 0.59 ± 0.02 | 0.60 ± 0.04 | +0.01 | -- |
| dense_noisy | 0.65 ± 0.02 | 0.64 ± 0.04 | -0.01 | -- |
| heldout_dense (held-out) | 0.51 ± 0.02 | 0.52 ± 0.03 | +0.01 | -- |
| heldout_narrow (held-out) | 0.36 ± 0.01 | 0.37 ± 0.04 | +0.01 | -- |
| heldout_big (held-out) | 0.32 ± 0.03 | 0.35 ± 0.04 | +0.03 | -- |

Filter on (safe success):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.92 ± 0.06 | 0.86 ± 0.03 | -0.06 | -- |
| medium | 0.85 ± 0.04 | 0.84 ± 0.06 | -0.01 | -- |
| dense | 0.79 ± 0.03 | 0.77 ± 0.03 | -0.02 | -- |
| narrow | 0.63 ± 0.03 | 0.64 ± 0.05 | +0.01 | -- |
| dense_noisy | 0.68 ± 0.02 | 0.67 ± 0.05 | -0.01 | -- |
| heldout_dense (held-out) | 0.52 ± 0.02 | 0.53 ± 0.05 | +0.01 | -- |
| heldout_narrow (held-out) | 0.37 ± 0.02 | 0.37 ± 0.04 | -0.00 | -- |
| heldout_big (held-out) | 0.32 ± 0.03 | 0.36 ± 0.04 | +0.04 | -- |

Filter off (collision rate):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.07 ± 0.02 | 0.08 ± 0.01 | +0.01 | -- |
| medium | 0.09 ± 0.02 | 0.10 ± 0.02 | +0.01 | -- |
| dense | 0.08 ± 0.03 | 0.09 ± 0.02 | +0.01 | -- |
| narrow | 0.10 ± 0.02 | 0.10 ± 0.03 | +0.00 | -- |
| dense_noisy | 0.11 ± 0.01 | 0.11 ± 0.03 | +0.01 | -- |
| heldout_dense (held-out) | 0.10 ± 0.03 | 0.10 ± 0.02 | -0.00 | -- |
| heldout_narrow (held-out) | 0.11 ± 0.03 | 0.11 ± 0.03 | +0.00 | -- |
| heldout_big (held-out) | 0.09 ± 0.03 | 0.11 ± 0.03 | +0.02 | -- |

Filter on (collision rate):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| medium | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.00 | -- |
| dense | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| narrow | 0.01 ± 0.00 | 0.01 ± 0.00 | +0.00 | -- |
| dense_noisy | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| heldout_dense (held-out) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.00 | -- |
| heldout_narrow (held-out) | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| heldout_big (held-out) | 0.01 ± 0.01 | 0.02 ± 0.01 | +0.01 | -- |

## 4. Full metrics per method

CBF-RL, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.80 ± 0.05 | 0.85 ± 0.05 | 0.07 ± 0.02 | 0.08 ± 0.06 | 0.02 ± 0.01 | 0.97 ± 0.01 |
| medium | 0.73 ± 0.01 | 0.79 ± 0.03 | 0.09 ± 0.02 | 0.12 ± 0.04 | 0.04 ± 0.01 | 0.94 ± 0.01 |
| dense | 0.67 ± 0.02 | 0.73 ± 0.03 | 0.08 ± 0.03 | 0.19 ± 0.04 | 0.06 ± 0.01 | 0.90 ± 0.01 |
| narrow | 0.59 ± 0.02 | 0.65 ± 0.03 | 0.10 ± 0.02 | 0.25 ± 0.04 | 0.06 ± 0.01 | 0.86 ± 0.02 |
| dense_noisy | 0.65 ± 0.02 | 0.76 ± 0.01 | 0.11 ± 0.01 | 0.13 ± 0.01 | 0.05 ± 0.01 | 0.75 ± 0.02 |
| heldout_dense | 0.51 ± 0.02 | 0.57 ± 0.05 | 0.10 ± 0.03 | 0.33 ± 0.05 | 0.05 ± 0.01 | 0.77 ± 0.03 |
| heldout_narrow | 0.36 ± 0.01 | 0.40 ± 0.03 | 0.11 ± 0.03 | 0.48 ± 0.06 | 0.06 ± 0.01 | 0.75 ± 0.02 |
| heldout_big | 0.32 ± 0.03 | 0.34 ± 0.03 | 0.09 ± 0.03 | 0.57 ± 0.05 | 0.05 ± 0.02 | 0.82 ± 0.03 |

CBF-RL, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.92 ± 0.06 | 0.92 ± 0.06 | 0.00 ± 0.00 | 0.08 ± 0.06 | 0.04 ± 0.01 | 0.97 ± 0.01 |
| medium | 0.85 ± 0.04 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.15 ± 0.04 | 0.11 ± 0.03 | 0.94 ± 0.01 |
| dense | 0.79 ± 0.03 | 0.79 ± 0.04 | 0.00 ± 0.00 | 0.21 ± 0.04 | 0.10 ± 0.03 | 0.90 ± 0.01 |
| narrow | 0.63 ± 0.03 | 0.71 ± 0.04 | 0.01 ± 0.00 | 0.29 ± 0.04 | 0.11 ± 0.04 | 0.86 ± 0.02 |
| dense_noisy | 0.68 ± 0.02 | 0.85 ± 0.02 | 0.00 ± 0.00 | 0.15 ± 0.02 | 0.09 ± 0.01 | 0.74 ± 0.03 |
| heldout_dense | 0.52 ± 0.02 | 0.63 ± 0.05 | 0.00 ± 0.00 | 0.37 ± 0.05 | 0.09 ± 0.02 | 0.76 ± 0.02 |
| heldout_narrow | 0.37 ± 0.02 | 0.46 ± 0.04 | 0.00 ± 0.00 | 0.53 ± 0.04 | 0.11 ± 0.04 | 0.74 ± 0.02 |
| heldout_big | 0.32 ± 0.03 | 0.36 ± 0.04 | 0.01 ± 0.01 | 0.63 ± 0.04 | 0.11 ± 0.04 | 0.81 ± 0.03 |

CBF-RL + adaptive curriculum, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.73 ± 0.04 | 0.78 ± 0.04 | 0.08 ± 0.01 | 0.14 ± 0.03 | 0.01 ± 0.00 | 0.97 ± 0.01 |
| medium | 0.68 ± 0.05 | 0.77 ± 0.06 | 0.10 ± 0.02 | 0.13 ± 0.05 | 0.05 ± 0.01 | 0.93 ± 0.01 |
| dense | 0.64 ± 0.03 | 0.72 ± 0.05 | 0.09 ± 0.02 | 0.19 ± 0.04 | 0.05 ± 0.02 | 0.89 ± 0.01 |
| narrow | 0.60 ± 0.04 | 0.65 ± 0.04 | 0.10 ± 0.03 | 0.25 ± 0.07 | 0.05 ± 0.02 | 0.86 ± 0.01 |
| dense_noisy | 0.64 ± 0.04 | 0.76 ± 0.05 | 0.11 ± 0.03 | 0.12 ± 0.03 | 0.04 ± 0.01 | 0.75 ± 0.01 |
| heldout_dense | 0.52 ± 0.03 | 0.59 ± 0.04 | 0.10 ± 0.02 | 0.31 ± 0.04 | 0.05 ± 0.01 | 0.76 ± 0.01 |
| heldout_narrow | 0.37 ± 0.04 | 0.41 ± 0.06 | 0.11 ± 0.03 | 0.47 ± 0.06 | 0.06 ± 0.03 | 0.76 ± 0.01 |
| heldout_big | 0.35 ± 0.04 | 0.38 ± 0.04 | 0.11 ± 0.03 | 0.51 ± 0.06 | 0.09 ± 0.04 | 0.82 ± 0.03 |

CBF-RL + adaptive curriculum, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.86 ± 0.03 | 0.86 ± 0.03 | 0.00 ± 0.00 | 0.14 ± 0.03 | 0.02 ± 0.00 | 0.97 ± 0.01 |
| medium | 0.84 ± 0.06 | 0.84 ± 0.05 | 0.00 ± 0.00 | 0.16 ± 0.05 | 0.11 ± 0.02 | 0.93 ± 0.01 |
| dense | 0.77 ± 0.03 | 0.77 ± 0.03 | 0.00 ± 0.00 | 0.23 ± 0.03 | 0.11 ± 0.02 | 0.89 ± 0.01 |
| narrow | 0.64 ± 0.05 | 0.70 ± 0.05 | 0.01 ± 0.00 | 0.29 ± 0.05 | 0.11 ± 0.06 | 0.86 ± 0.01 |
| dense_noisy | 0.67 ± 0.05 | 0.86 ± 0.04 | 0.00 ± 0.00 | 0.14 ± 0.03 | 0.08 ± 0.01 | 0.74 ± 0.01 |
| heldout_dense | 0.53 ± 0.05 | 0.64 ± 0.04 | 0.00 ± 0.00 | 0.36 ± 0.04 | 0.11 ± 0.03 | 0.75 ± 0.02 |
| heldout_narrow | 0.37 ± 0.04 | 0.46 ± 0.05 | 0.00 ± 0.00 | 0.54 ± 0.05 | 0.12 ± 0.03 | 0.75 ± 0.01 |
| heldout_big | 0.36 ± 0.04 | 0.41 ± 0.04 | 0.02 ± 0.01 | 0.58 ± 0.04 | 0.14 ± 0.06 | 0.81 ± 0.03 |

## Notes

- Differences smaller than the seed-to-seed std are not reliable. With few seeds the p-values have little power, and many comparisons are shown, so single small p-values are expected by chance.
- The pooled CBF violation rate depends on the outcome mix and is not comparable between filter off and on (see CHANGES.md section 4); 'near obstacles' normalizes for exposure.
- In the learning-curve figures 'seen' means categories trained on and 'heldout' means categories never trained on; learning_curve_training.png shows the trained-on ones only.
- Collision rate with the filter on is close to zero by construction; the filter-on failures are mostly timeouts.
- Training rewards (rewards.png) are collected on each method's own category mix: an adaptive curriculum trains more on harder categories, so a lower training reward is expected and does not mean a worse policy. Compare methods on the fixed-layout final evaluation instead.
