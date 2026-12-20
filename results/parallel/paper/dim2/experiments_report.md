# Experiment results (2D, safety=cbf)

- Methods: CBF-RL (`cbf`), CBF-RL + continuous learnability curriculum (`cbf_learnability`); reference for all differences: CBF-RL
- Training steps per run: CBF-RL: 2,000,000, CBF-RL + continuous learnability curriculum: 2,000,000
- Final evaluation: 200 episodes per category on fixed seeded layouts
- Seeds finished: cbf=10, cbf_learnability=10
- Values are mean ± std over seeds. 'off' = raw policy action executed (what the policy itself has learned); 'on' = CBF filter executed too. Δ = method - reference; p = Welch t-test over seeds.

## 1. Overall - average over categories

Filter off, trained-on categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.50 ± 0.07 | 0.50 ± 0.07 | 0.01 ± 0.00 | 0.49 ± 0.06 | 0.00 ± 0.00 | 0.81 ± 0.01 |
| CBF-RL + continuous learnability curriculum | 0.52 ± 0.05 | 0.52 ± 0.05 | 0.01 ± 0.00 | 0.47 ± 0.05 | 0.00 ± 0.00 | 0.83 ± 0.02 |

Filter on, trained-on categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.50 ± 0.07 | 0.50 ± 0.07 | 0.00 ± 0.00 | 0.50 ± 0.07 | 0.01 ± 0.01 | 0.81 ± 0.01 |
| CBF-RL + continuous learnability curriculum | 0.52 ± 0.05 | 0.53 ± 0.05 | 0.00 ± 0.00 | 0.47 ± 0.05 | 0.01 ± 0.00 | 0.82 ± 0.02 |

Filter off, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.40 ± 0.09 | 0.40 ± 0.09 | 0.01 ± 0.01 | 0.58 ± 0.08 | 0.01 ± 0.00 | 0.66 ± 0.02 |
| CBF-RL + continuous learnability curriculum | 0.41 ± 0.09 | 0.41 ± 0.09 | 0.01 ± 0.01 | 0.58 ± 0.09 | 0.01 ± 0.00 | 0.66 ± 0.02 |

Filter on, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.40 ± 0.09 | 0.40 ± 0.09 | 0.00 ± 0.00 | 0.59 ± 0.09 | 0.02 ± 0.01 | 0.66 ± 0.02 |
| CBF-RL + continuous learnability curriculum | 0.41 ± 0.09 | 0.41 ± 0.09 | 0.00 ± 0.00 | 0.59 ± 0.09 | 0.01 ± 0.01 | 0.66 ± 0.02 |

## 2. Difference to the reference (per-seed averages over the category group)

Filter off, trained-on categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + continuous learnability curriculum | safe success | 0.50 ± 0.07 | 0.52 ± 0.05 | +0.02 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.01 ± 0.00 | 0.01 ± 0.00 | -0.00 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.49 ± 0.06 | 0.47 ± 0.05 | -0.02 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.05 ± 0.05 | 0.06 ± 0.03 | +0.01 | -- |

Filter on, trained-on categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + continuous learnability curriculum | safe success | 0.50 ± 0.07 | 0.52 ± 0.05 | +0.02 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.50 ± 0.07 | 0.47 ± 0.05 | -0.02 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.01 ± 0.01 | 0.01 ± 0.00 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.14 ± 0.16 | 0.12 ± 0.11 | -0.01 | -- |

Filter off, held-out categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + continuous learnability curriculum | safe success | 0.40 ± 0.09 | 0.41 ± 0.09 | +0.01 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.01 ± 0.01 | 0.01 ± 0.01 | -0.00 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.58 ± 0.08 | 0.58 ± 0.09 | -0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.01 ± 0.00 | 0.01 ± 0.00 | -0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.13 ± 0.17 | 0.08 ± 0.13 | -0.04 | -- |

Filter on, held-out categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + continuous learnability curriculum | safe success | 0.40 ± 0.09 | 0.41 ± 0.09 | +0.01 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.59 ± 0.09 | 0.59 ± 0.09 | -0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.02 ± 0.01 | 0.01 ± 0.01 | -0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.27 ± 0.23 | 0.22 ± 0.29 | -0.05 | -- |

## 3. Per category

Filter off (safe success):

| category | CBF-RL | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.62 ± 0.09 | 0.59 ± 0.06 | -0.03 | -- |
| medium | 0.50 ± 0.06 | 0.56 ± 0.07 | +0.06 | -- |
| dense | 0.35 ± 0.08 | 0.38 ± 0.05 | +0.03 | -- |
| narrow | 0.48 ± 0.07 | 0.50 ± 0.06 | +0.02 | -- |
| dense_noisy | 0.54 ± 0.10 | 0.57 ± 0.07 | +0.03 | -- |
| heldout_dense (held-out) | 0.36 ± 0.09 | 0.38 ± 0.08 | +0.01 | -- |
| heldout_narrow (held-out) | 0.44 ± 0.09 | 0.44 ± 0.09 | +0.00 | -- |
| heldout_big (held-out) | 0.40 ± 0.09 | 0.41 ± 0.11 | +0.00 | -- |

Filter on (safe success):

| category | CBF-RL | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.63 ± 0.09 | 0.60 ± 0.06 | -0.02 | -- |
| medium | 0.50 ± 0.06 | 0.56 ± 0.07 | +0.06 | -- |
| dense | 0.35 ± 0.08 | 0.39 ± 0.06 | +0.03 | -- |
| narrow | 0.48 ± 0.07 | 0.50 ± 0.06 | +0.02 | -- |
| dense_noisy | 0.54 ± 0.10 | 0.57 ± 0.07 | +0.03 | -- |
| heldout_dense (held-out) | 0.36 ± 0.09 | 0.37 ± 0.08 | +0.01 | -- |
| heldout_narrow (held-out) | 0.44 ± 0.09 | 0.44 ± 0.09 | +0.00 | -- |
| heldout_big (held-out) | 0.40 ± 0.09 | 0.41 ± 0.11 | +0.00 | -- |

Filter off (collision rate):

| category | CBF-RL | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.01 ± 0.01 | 0.01 ± 0.01 | +0.00 | -- |
| medium | 0.00 ± 0.00 | 0.01 ± 0.01 | +0.00 | -- |
| dense | 0.01 ± 0.01 | 0.00 ± 0.00 | -0.01 | -- |
| narrow | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.00 | -- |
| dense_noisy | 0.01 ± 0.01 | 0.01 ± 0.00 | -0.00 | -- |
| heldout_dense (held-out) | 0.02 ± 0.01 | 0.01 ± 0.01 | -0.01 | -- |
| heldout_narrow (held-out) | 0.01 ± 0.01 | 0.01 ± 0.01 | -0.00 | -- |
| heldout_big (held-out) | 0.01 ± 0.01 | 0.01 ± 0.01 | +0.00 | -- |

Filter on (collision rate):

| category | CBF-RL | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|
| sparse | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| medium | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| dense | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| narrow | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| dense_noisy | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| heldout_dense (held-out) | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| heldout_narrow (held-out) | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| heldout_big (held-out) | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |

## 4. Full metrics per method

CBF-RL, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.62 ± 0.09 | 0.62 ± 0.09 | 0.01 ± 0.01 | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.96 ± 0.01 |
| medium | 0.50 ± 0.06 | 0.50 ± 0.06 | 0.00 ± 0.00 | 0.50 ± 0.06 | 0.00 ± 0.00 | 0.91 ± 0.01 |
| dense | 0.35 ± 0.08 | 0.35 ± 0.08 | 0.01 ± 0.01 | 0.64 ± 0.07 | 0.00 ± 0.00 | 0.85 ± 0.01 |
| narrow | 0.48 ± 0.07 | 0.48 ± 0.07 | 0.00 ± 0.00 | 0.51 ± 0.07 | 0.00 ± 0.00 | 0.79 ± 0.02 |
| dense_noisy | 0.54 ± 0.10 | 0.54 ± 0.10 | 0.01 ± 0.01 | 0.44 ± 0.09 | 0.00 ± 0.00 | 0.55 ± 0.02 |
| heldout_dense | 0.36 ± 0.09 | 0.37 ± 0.09 | 0.02 ± 0.01 | 0.61 ± 0.08 | 0.01 ± 0.00 | 0.59 ± 0.02 |
| heldout_narrow | 0.44 ± 0.09 | 0.44 ± 0.09 | 0.01 ± 0.01 | 0.55 ± 0.08 | 0.01 ± 0.00 | 0.62 ± 0.02 |
| heldout_big | 0.40 ± 0.09 | 0.40 ± 0.09 | 0.01 ± 0.01 | 0.59 ± 0.09 | 0.01 ± 0.00 | 0.76 ± 0.03 |

CBF-RL, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.63 ± 0.09 | 0.63 ± 0.09 | 0.00 ± 0.00 | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.96 ± 0.01 |
| medium | 0.50 ± 0.06 | 0.50 ± 0.06 | 0.00 ± 0.00 | 0.50 ± 0.06 | 0.00 ± 0.00 | 0.91 ± 0.01 |
| dense | 0.35 ± 0.08 | 0.35 ± 0.08 | 0.00 ± 0.00 | 0.65 ± 0.08 | 0.01 ± 0.01 | 0.85 ± 0.01 |
| narrow | 0.48 ± 0.07 | 0.48 ± 0.07 | 0.00 ± 0.00 | 0.52 ± 0.07 | 0.01 ± 0.00 | 0.78 ± 0.02 |
| dense_noisy | 0.54 ± 0.10 | 0.55 ± 0.10 | 0.00 ± 0.00 | 0.45 ± 0.10 | 0.01 ± 0.01 | 0.55 ± 0.02 |
| heldout_dense | 0.36 ± 0.09 | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.63 ± 0.09 | 0.03 ± 0.01 | 0.60 ± 0.02 |
| heldout_narrow | 0.44 ± 0.09 | 0.44 ± 0.09 | 0.00 ± 0.00 | 0.56 ± 0.09 | 0.02 ± 0.01 | 0.62 ± 0.02 |
| heldout_big | 0.40 ± 0.09 | 0.40 ± 0.09 | 0.00 ± 0.00 | 0.59 ± 0.09 | 0.01 ± 0.01 | 0.76 ± 0.03 |

CBF-RL + continuous learnability curriculum, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.59 ± 0.06 | 0.60 ± 0.05 | 0.01 ± 0.01 | 0.39 ± 0.06 | 0.01 ± 0.01 | 0.96 ± 0.01 |
| medium | 0.56 ± 0.07 | 0.56 ± 0.07 | 0.01 ± 0.01 | 0.44 ± 0.07 | 0.00 ± 0.00 | 0.92 ± 0.01 |
| dense | 0.38 ± 0.05 | 0.39 ± 0.06 | 0.00 ± 0.00 | 0.61 ± 0.06 | 0.00 ± 0.00 | 0.87 ± 0.02 |
| narrow | 0.50 ± 0.06 | 0.50 ± 0.06 | 0.00 ± 0.00 | 0.49 ± 0.06 | 0.00 ± 0.01 | 0.80 ± 0.02 |
| dense_noisy | 0.57 ± 0.07 | 0.57 ± 0.07 | 0.01 ± 0.00 | 0.42 ± 0.07 | 0.00 ± 0.00 | 0.58 ± 0.03 |
| heldout_dense | 0.38 ± 0.08 | 0.38 ± 0.08 | 0.01 ± 0.01 | 0.61 ± 0.08 | 0.00 ± 0.00 | 0.60 ± 0.03 |
| heldout_narrow | 0.44 ± 0.09 | 0.44 ± 0.09 | 0.01 ± 0.01 | 0.55 ± 0.09 | 0.00 ± 0.00 | 0.64 ± 0.03 |
| heldout_big | 0.41 ± 0.11 | 0.41 ± 0.11 | 0.01 ± 0.01 | 0.58 ± 0.11 | 0.01 ± 0.01 | 0.75 ± 0.03 |

CBF-RL + continuous learnability curriculum, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.60 ± 0.06 | 0.60 ± 0.06 | 0.00 ± 0.00 | 0.40 ± 0.06 | 0.01 ± 0.01 | 0.96 ± 0.01 |
| medium | 0.56 ± 0.07 | 0.56 ± 0.07 | 0.00 ± 0.00 | 0.44 ± 0.07 | 0.01 ± 0.01 | 0.92 ± 0.01 |
| dense | 0.39 ± 0.06 | 0.39 ± 0.06 | 0.00 ± 0.00 | 0.61 ± 0.06 | 0.01 ± 0.01 | 0.87 ± 0.02 |
| narrow | 0.50 ± 0.06 | 0.50 ± 0.06 | 0.00 ± 0.00 | 0.50 ± 0.06 | 0.00 ± 0.01 | 0.80 ± 0.02 |
| dense_noisy | 0.57 ± 0.07 | 0.57 ± 0.07 | 0.00 ± 0.00 | 0.43 ± 0.07 | 0.01 ± 0.01 | 0.57 ± 0.03 |
| heldout_dense | 0.37 ± 0.08 | 0.38 ± 0.08 | 0.00 ± 0.00 | 0.62 ± 0.08 | 0.01 ± 0.01 | 0.60 ± 0.04 |
| heldout_narrow | 0.44 ± 0.09 | 0.44 ± 0.09 | 0.00 ± 0.00 | 0.56 ± 0.09 | 0.01 ± 0.01 | 0.64 ± 0.03 |
| heldout_big | 0.41 ± 0.11 | 0.41 ± 0.11 | 0.00 ± 0.00 | 0.59 ± 0.11 | 0.01 ± 0.01 | 0.75 ± 0.03 |

## Notes

- Differences smaller than the seed-to-seed std are not reliable. With few seeds the p-values have little power, and many comparisons are shown, so single small p-values are expected by chance.
- The pooled CBF violation rate depends on the outcome mix and is not comparable between filter off and on (see CHANGES.md section 4); 'near obstacles' normalizes for exposure.
- In the learning-curve figures 'seen' means categories trained on and 'heldout' means categories never trained on; learning_curve_training.png shows the trained-on ones only.
- Collision rate with the filter on is close to zero by construction; the filter-on failures are mostly timeouts.
- Training rewards (rewards.png) are collected on each method's own category mix: an adaptive curriculum trains more on harder categories, so a lower training reward is expected and does not mean a worse policy. Compare methods on the fixed-layout final evaluation instead.
