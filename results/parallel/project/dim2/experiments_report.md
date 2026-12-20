# Experiment results (2D, safety=cbf)

- Methods: CBF-RL (`cbf`), CBF-RL + adaptive curriculum (`cbf_adaptive`), CBF-RL + continuous learnability curriculum (`cbf_learnability`); reference for all differences: CBF-RL
- Training steps per run: CBF-RL: 2,000,000, CBF-RL + adaptive curriculum: 2,000,000, CBF-RL + continuous learnability curriculum: 2,000,000
- Final evaluation: 200 episodes per category on fixed seeded layouts
- Seeds finished: cbf=10, cbf_adaptive=10, cbf_learnability=10
- Values are mean ± std over seeds. 'off' = raw policy action executed (what the policy itself has learned); 'on' = CBF filter executed too. Δ = method - reference; p = Welch t-test over seeds.

## 1. Overall - average over categories

Filter off, trained-on categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.75 ± 0.02 | 0.80 ± 0.03 | 0.06 ± 0.02 | 0.15 ± 0.03 | 0.03 ± 0.01 | 0.87 ± 0.01 |
| CBF-RL + adaptive curriculum | 0.72 ± 0.03 | 0.78 ± 0.03 | 0.06 ± 0.01 | 0.16 ± 0.03 | 0.03 ± 0.01 | 0.87 ± 0.01 |
| CBF-RL + continuous learnability curriculum | 0.73 ± 0.04 | 0.79 ± 0.04 | 0.06 ± 0.02 | 0.15 ± 0.04 | 0.03 ± 0.01 | 0.88 ± 0.01 |

Filter on, trained-on categories (sparse, medium, dense, narrow, dense_noisy):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.81 ± 0.03 | 0.84 ± 0.03 | 0.00 ± 0.00 | 0.16 ± 0.03 | 0.06 ± 0.01 | 0.87 ± 0.01 |
| CBF-RL + adaptive curriculum | 0.80 ± 0.02 | 0.82 ± 0.03 | 0.00 ± 0.00 | 0.17 ± 0.03 | 0.06 ± 0.01 | 0.87 ± 0.01 |
| CBF-RL + continuous learnability curriculum | 0.80 ± 0.04 | 0.83 ± 0.04 | 0.00 ± 0.00 | 0.17 ± 0.04 | 0.07 ± 0.03 | 0.87 ± 0.01 |

Filter off, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.43 ± 0.05 | 0.48 ± 0.05 | 0.03 ± 0.01 | 0.49 ± 0.06 | 0.04 ± 0.01 | 0.74 ± 0.02 |
| CBF-RL + adaptive curriculum | 0.41 ± 0.02 | 0.44 ± 0.03 | 0.03 ± 0.01 | 0.53 ± 0.03 | 0.03 ± 0.02 | 0.75 ± 0.01 |
| CBF-RL + continuous learnability curriculum | 0.44 ± 0.03 | 0.50 ± 0.05 | 0.05 ± 0.02 | 0.44 ± 0.07 | 0.05 ± 0.02 | 0.76 ± 0.02 |

Filter on, held-out categories (heldout_dense, heldout_narrow, heldout_big):

| method | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| CBF-RL | 0.45 ± 0.04 | 0.49 ± 0.05 | 0.00 ± 0.00 | 0.50 ± 0.05 | 0.06 ± 0.02 | 0.74 ± 0.02 |
| CBF-RL + adaptive curriculum | 0.42 ± 0.03 | 0.45 ± 0.03 | 0.00 ± 0.00 | 0.54 ± 0.03 | 0.05 ± 0.02 | 0.74 ± 0.01 |
| CBF-RL + continuous learnability curriculum | 0.46 ± 0.03 | 0.52 ± 0.05 | 0.01 ± 0.01 | 0.47 ± 0.05 | 0.08 ± 0.05 | 0.76 ± 0.02 |

## 2. Difference to the reference (per-seed averages over the category group)

Filter off, trained-on categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.75 ± 0.02 | 0.72 ± 0.03 | -0.03 | -- |
| CBF-RL + adaptive curriculum | collision | 0.06 ± 0.02 | 0.06 ± 0.01 | +0.00 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.15 ± 0.03 | 0.16 ± 0.03 | +0.01 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.03 ± 0.01 | 0.03 ± 0.01 | -0.00 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.20 ± 0.02 | 0.20 ± 0.03 | -0.01 | -- |
| CBF-RL + continuous learnability curriculum | safe success | 0.75 ± 0.02 | 0.73 ± 0.04 | -0.02 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.06 ± 0.02 | 0.06 ± 0.02 | +0.01 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.15 ± 0.03 | 0.15 ± 0.04 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.03 ± 0.01 | 0.03 ± 0.01 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.20 ± 0.02 | 0.20 ± 0.02 | -0.00 | -- |

Filter on, trained-on categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.81 ± 0.03 | 0.80 ± 0.02 | -0.02 | -- |
| CBF-RL + adaptive curriculum | collision | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.16 ± 0.03 | 0.17 ± 0.03 | +0.02 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.06 ± 0.01 | 0.06 ± 0.01 | -0.00 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.32 ± 0.04 | 0.34 ± 0.05 | +0.01 | -- |
| CBF-RL + continuous learnability curriculum | safe success | 0.81 ± 0.03 | 0.80 ± 0.04 | -0.01 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.16 ± 0.03 | 0.17 ± 0.04 | +0.01 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.06 ± 0.01 | 0.07 ± 0.03 | +0.01 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.32 ± 0.04 | 0.32 ± 0.06 | -0.00 | -- |

Filter off, held-out categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.43 ± 0.05 | 0.41 ± 0.02 | -0.03 | -- |
| CBF-RL + adaptive curriculum | collision | 0.03 ± 0.01 | 0.03 ± 0.01 | -0.00 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.49 ± 0.06 | 0.53 ± 0.03 | +0.04 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.04 ± 0.01 | 0.03 ± 0.02 | -0.01 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.19 ± 0.02 | 0.17 ± 0.04 | -0.02 | -- |
| CBF-RL + continuous learnability curriculum | safe success | 0.43 ± 0.05 | 0.44 ± 0.03 | +0.01 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.03 ± 0.01 | 0.05 ± 0.02 | +0.02 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.49 ± 0.06 | 0.44 ± 0.07 | -0.04 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.04 ± 0.01 | 0.05 ± 0.02 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.19 ± 0.02 | 0.17 ± 0.03 | -0.02 | -- |

Filter on, held-out categories:

| method | metric | CBF-RL | method | Δ | p |
|---|---|---|---|---|---|
| CBF-RL + adaptive curriculum | safe success | 0.45 ± 0.04 | 0.42 ± 0.03 | -0.03 | -- |
| CBF-RL + adaptive curriculum | collision | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.00 | -- |
| CBF-RL + adaptive curriculum | timeout | 0.50 ± 0.05 | 0.54 ± 0.03 | +0.04 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate | 0.06 ± 0.02 | 0.05 ± 0.02 | -0.01 | -- |
| CBF-RL + adaptive curriculum | CBF viol. rate near obstacles | 0.26 ± 0.06 | 0.23 ± 0.05 | -0.03 | -- |
| CBF-RL + continuous learnability curriculum | safe success | 0.45 ± 0.04 | 0.46 ± 0.03 | +0.02 | -- |
| CBF-RL + continuous learnability curriculum | collision | 0.00 ± 0.00 | 0.01 ± 0.01 | +0.00 | -- |
| CBF-RL + continuous learnability curriculum | timeout | 0.50 ± 0.05 | 0.47 ± 0.05 | -0.03 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate | 0.06 ± 0.02 | 0.08 ± 0.05 | +0.02 | -- |
| CBF-RL + continuous learnability curriculum | CBF viol. rate near obstacles | 0.26 ± 0.06 | 0.26 ± 0.07 | +0.00 | -- |

## 3. Per category

Filter off (safe success):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|---|---|---|
| sparse | 0.87 ± 0.02 | 0.82 ± 0.07 | -0.05 | -- | 0.79 ± 0.09 | -0.09 | -- |
| medium | 0.81 ± 0.02 | 0.79 ± 0.03 | -0.02 | -- | 0.80 ± 0.04 | -0.01 | -- |
| dense | 0.70 ± 0.04 | 0.68 ± 0.05 | -0.02 | -- | 0.70 ± 0.03 | +0.00 | -- |
| narrow | 0.64 ± 0.05 | 0.63 ± 0.03 | -0.00 | -- | 0.66 ± 0.04 | +0.03 | -- |
| dense_noisy | 0.72 ± 0.02 | 0.69 ± 0.03 | -0.03 | -- | 0.71 ± 0.02 | -0.02 | -- |
| heldout_dense (held-out) | 0.56 ± 0.04 | 0.53 ± 0.04 | -0.03 | -- | 0.58 ± 0.05 | +0.02 | -- |
| heldout_narrow (held-out) | 0.40 ± 0.05 | 0.37 ± 0.03 | -0.04 | -- | 0.41 ± 0.03 | +0.01 | -- |
| heldout_big (held-out) | 0.34 ± 0.06 | 0.32 ± 0.03 | -0.02 | -- | 0.34 ± 0.05 | +0.00 | -- |

Filter on (safe success):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|---|---|---|
| sparse | 0.97 ± 0.02 | 0.92 ± 0.06 | -0.04 | -- | 0.89 ± 0.10 | -0.08 | -- |
| medium | 0.90 ± 0.02 | 0.90 ± 0.03 | -0.01 | -- | 0.89 ± 0.04 | -0.01 | -- |
| dense | 0.78 ± 0.05 | 0.76 ± 0.05 | -0.02 | -- | 0.78 ± 0.03 | +0.00 | -- |
| narrow | 0.67 ± 0.05 | 0.67 ± 0.03 | +0.00 | -- | 0.71 ± 0.04 | +0.04 | -- |
| dense_noisy | 0.76 ± 0.02 | 0.73 ± 0.04 | -0.03 | -- | 0.75 ± 0.03 | -0.01 | -- |
| heldout_dense (held-out) | 0.58 ± 0.04 | 0.55 ± 0.05 | -0.03 | -- | 0.60 ± 0.05 | +0.02 | -- |
| heldout_narrow (held-out) | 0.41 ± 0.04 | 0.37 ± 0.03 | -0.04 | -- | 0.43 ± 0.04 | +0.01 | -- |
| heldout_big (held-out) | 0.35 ± 0.06 | 0.33 ± 0.03 | -0.02 | -- | 0.36 ± 0.05 | +0.01 | -- |

Filter off (collision rate):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|---|---|---|
| sparse | 0.05 ± 0.02 | 0.06 ± 0.02 | +0.01 | -- | 0.07 ± 0.02 | +0.01 | -- |
| medium | 0.06 ± 0.03 | 0.07 ± 0.02 | +0.01 | -- | 0.06 ± 0.02 | +0.00 | -- |
| dense | 0.05 ± 0.02 | 0.05 ± 0.01 | -0.00 | -- | 0.05 ± 0.03 | +0.00 | -- |
| narrow | 0.05 ± 0.02 | 0.04 ± 0.02 | -0.01 | -- | 0.07 ± 0.02 | +0.01 | -- |
| dense_noisy | 0.06 ± 0.02 | 0.07 ± 0.02 | +0.01 | -- | 0.07 ± 0.04 | +0.01 | -- |
| heldout_dense (held-out) | 0.02 ± 0.01 | 0.03 ± 0.02 | +0.01 | -- | 0.04 ± 0.02 | +0.01 | -- |
| heldout_narrow (held-out) | 0.04 ± 0.01 | 0.03 ± 0.01 | -0.01 | -- | 0.05 ± 0.03 | +0.01 | -- |
| heldout_big (held-out) | 0.04 ± 0.03 | 0.03 ± 0.02 | -0.01 | -- | 0.07 ± 0.05 | +0.03 | -- |

Filter on (collision rate):

| category | CBF-RL | CBF-RL + adaptive curriculum | Δ | p | CBF-RL + continuous learnability curriculum | Δ | p |
|---|---|---|---|---|---|---|---|
| sparse | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- | 0.00 ± 0.00 | +0.00 | -- |
| medium | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- | 0.00 ± 0.00 | +0.00 | -- |
| dense | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.00 | -- | 0.00 ± 0.00 | -0.00 | -- |
| narrow | 0.01 ± 0.00 | 0.01 ± 0.00 | +0.00 | -- | 0.01 ± 0.01 | +0.00 | -- |
| dense_noisy | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- | 0.00 ± 0.00 | -0.00 | -- |
| heldout_dense (held-out) | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 | -- | 0.00 ± 0.00 | +0.00 | -- |
| heldout_narrow (held-out) | 0.00 ± 0.01 | 0.00 ± 0.00 | -0.00 | -- | 0.01 ± 0.01 | +0.00 | -- |
| heldout_big (held-out) | 0.01 ± 0.01 | 0.01 ± 0.01 | +0.00 | -- | 0.01 ± 0.01 | +0.01 | -- |

## 4. Full metrics per method

CBF-RL, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.87 ± 0.02 | 0.92 ± 0.02 | 0.05 ± 0.02 | 0.03 ± 0.02 | 0.02 ± 0.01 | 0.97 ± 0.00 |
| medium | 0.81 ± 0.02 | 0.86 ± 0.03 | 0.06 ± 0.03 | 0.08 ± 0.03 | 0.03 ± 0.02 | 0.93 ± 0.01 |
| dense | 0.70 ± 0.04 | 0.75 ± 0.04 | 0.05 ± 0.02 | 0.20 ± 0.05 | 0.03 ± 0.01 | 0.87 ± 0.01 |
| narrow | 0.64 ± 0.05 | 0.68 ± 0.05 | 0.05 ± 0.02 | 0.27 ± 0.06 | 0.03 ± 0.01 | 0.83 ± 0.02 |
| dense_noisy | 0.72 ± 0.02 | 0.80 ± 0.03 | 0.06 ± 0.02 | 0.14 ± 0.04 | 0.03 ± 0.01 | 0.74 ± 0.02 |
| heldout_dense | 0.56 ± 0.04 | 0.62 ± 0.05 | 0.02 ± 0.01 | 0.36 ± 0.05 | 0.04 ± 0.01 | 0.74 ± 0.02 |
| heldout_narrow | 0.40 ± 0.05 | 0.45 ± 0.05 | 0.04 ± 0.01 | 0.51 ± 0.05 | 0.04 ± 0.01 | 0.71 ± 0.02 |
| heldout_big | 0.34 ± 0.06 | 0.36 ± 0.06 | 0.04 ± 0.03 | 0.60 ± 0.08 | 0.05 ± 0.02 | 0.78 ± 0.02 |

CBF-RL, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.97 ± 0.02 | 0.97 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.04 ± 0.02 | 0.97 ± 0.00 |
| medium | 0.90 ± 0.02 | 0.91 ± 0.02 | 0.00 ± 0.00 | 0.09 ± 0.02 | 0.07 ± 0.03 | 0.93 ± 0.01 |
| dense | 0.78 ± 0.05 | 0.78 ± 0.05 | 0.00 ± 0.00 | 0.22 ± 0.05 | 0.07 ± 0.02 | 0.87 ± 0.01 |
| narrow | 0.67 ± 0.05 | 0.71 ± 0.05 | 0.01 ± 0.00 | 0.28 ± 0.05 | 0.05 ± 0.02 | 0.83 ± 0.02 |
| dense_noisy | 0.76 ± 0.02 | 0.84 ± 0.04 | 0.00 ± 0.00 | 0.16 ± 0.04 | 0.05 ± 0.02 | 0.73 ± 0.02 |
| heldout_dense | 0.58 ± 0.04 | 0.63 ± 0.05 | 0.00 ± 0.00 | 0.37 ± 0.05 | 0.05 ± 0.01 | 0.74 ± 0.03 |
| heldout_narrow | 0.41 ± 0.04 | 0.47 ± 0.05 | 0.00 ± 0.01 | 0.53 ± 0.05 | 0.06 ± 0.02 | 0.71 ± 0.03 |
| heldout_big | 0.35 ± 0.06 | 0.38 ± 0.06 | 0.01 ± 0.01 | 0.62 ± 0.07 | 0.07 ± 0.03 | 0.78 ± 0.02 |

CBF-RL + adaptive curriculum, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.82 ± 0.07 | 0.87 ± 0.07 | 0.06 ± 0.02 | 0.07 ± 0.06 | 0.02 ± 0.01 | 0.97 ± 0.01 |
| medium | 0.79 ± 0.03 | 0.85 ± 0.03 | 0.07 ± 0.02 | 0.08 ± 0.03 | 0.02 ± 0.01 | 0.93 ± 0.01 |
| dense | 0.68 ± 0.05 | 0.73 ± 0.05 | 0.05 ± 0.01 | 0.22 ± 0.05 | 0.03 ± 0.01 | 0.88 ± 0.01 |
| narrow | 0.63 ± 0.03 | 0.68 ± 0.03 | 0.04 ± 0.02 | 0.27 ± 0.04 | 0.03 ± 0.01 | 0.83 ± 0.02 |
| dense_noisy | 0.69 ± 0.03 | 0.78 ± 0.04 | 0.07 ± 0.02 | 0.15 ± 0.04 | 0.03 ± 0.01 | 0.74 ± 0.02 |
| heldout_dense | 0.53 ± 0.04 | 0.59 ± 0.05 | 0.03 ± 0.02 | 0.38 ± 0.06 | 0.04 ± 0.02 | 0.74 ± 0.01 |
| heldout_narrow | 0.37 ± 0.03 | 0.40 ± 0.04 | 0.03 ± 0.01 | 0.57 ± 0.04 | 0.03 ± 0.02 | 0.73 ± 0.02 |
| heldout_big | 0.32 ± 0.03 | 0.34 ± 0.03 | 0.03 ± 0.02 | 0.62 ± 0.04 | 0.03 ± 0.02 | 0.77 ± 0.02 |

CBF-RL + adaptive curriculum, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.92 ± 0.06 | 0.92 ± 0.06 | 0.00 ± 0.00 | 0.08 ± 0.06 | 0.04 ± 0.02 | 0.97 ± 0.01 |
| medium | 0.90 ± 0.03 | 0.90 ± 0.03 | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.07 ± 0.04 | 0.93 ± 0.01 |
| dense | 0.76 ± 0.05 | 0.76 ± 0.05 | 0.00 ± 0.00 | 0.24 ± 0.05 | 0.07 ± 0.02 | 0.88 ± 0.01 |
| narrow | 0.67 ± 0.03 | 0.71 ± 0.03 | 0.01 ± 0.00 | 0.29 ± 0.02 | 0.05 ± 0.02 | 0.83 ± 0.02 |
| dense_noisy | 0.73 ± 0.04 | 0.83 ± 0.04 | 0.00 ± 0.00 | 0.17 ± 0.04 | 0.05 ± 0.02 | 0.73 ± 0.02 |
| heldout_dense | 0.55 ± 0.05 | 0.60 ± 0.05 | 0.00 ± 0.00 | 0.40 ± 0.05 | 0.06 ± 0.02 | 0.74 ± 0.01 |
| heldout_narrow | 0.37 ± 0.03 | 0.41 ± 0.04 | 0.00 ± 0.00 | 0.59 ± 0.04 | 0.05 ± 0.02 | 0.72 ± 0.01 |
| heldout_big | 0.33 ± 0.03 | 0.35 ± 0.03 | 0.01 ± 0.01 | 0.64 ± 0.03 | 0.04 ± 0.03 | 0.77 ± 0.02 |

CBF-RL + continuous learnability curriculum, filter off:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.79 ± 0.09 | 0.83 ± 0.10 | 0.07 ± 0.02 | 0.10 ± 0.09 | 0.02 ± 0.01 | 0.97 ± 0.00 |
| medium | 0.80 ± 0.04 | 0.86 ± 0.04 | 0.06 ± 0.02 | 0.08 ± 0.03 | 0.03 ± 0.01 | 0.93 ± 0.01 |
| dense | 0.70 ± 0.03 | 0.75 ± 0.03 | 0.05 ± 0.03 | 0.20 ± 0.05 | 0.04 ± 0.02 | 0.89 ± 0.01 |
| narrow | 0.66 ± 0.04 | 0.71 ± 0.04 | 0.07 ± 0.02 | 0.22 ± 0.04 | 0.04 ± 0.01 | 0.84 ± 0.02 |
| dense_noisy | 0.71 ± 0.02 | 0.80 ± 0.03 | 0.07 ± 0.04 | 0.13 ± 0.05 | 0.04 ± 0.02 | 0.74 ± 0.02 |
| heldout_dense | 0.58 ± 0.05 | 0.65 ± 0.07 | 0.04 ± 0.02 | 0.31 ± 0.08 | 0.04 ± 0.02 | 0.75 ± 0.02 |
| heldout_narrow | 0.41 ± 0.03 | 0.48 ± 0.06 | 0.05 ± 0.03 | 0.47 ± 0.08 | 0.05 ± 0.03 | 0.73 ± 0.02 |
| heldout_big | 0.34 ± 0.05 | 0.38 ± 0.06 | 0.07 ± 0.05 | 0.55 ± 0.10 | 0.05 ± 0.03 | 0.80 ± 0.02 |

CBF-RL + continuous learnability curriculum, filter on:

| category | safe success | goal rate | collision | timeout | CBF viol. rate | path eff. |
|---|---|---|---|---|---|---|
| sparse | 0.89 ± 0.10 | 0.89 ± 0.10 | 0.00 ± 0.00 | 0.11 ± 0.10 | 0.03 ± 0.01 | 0.97 ± 0.00 |
| medium | 0.89 ± 0.04 | 0.89 ± 0.03 | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.07 ± 0.03 | 0.93 ± 0.01 |
| dense | 0.78 ± 0.03 | 0.78 ± 0.03 | 0.00 ± 0.00 | 0.22 ± 0.03 | 0.08 ± 0.05 | 0.89 ± 0.02 |
| narrow | 0.71 ± 0.04 | 0.75 ± 0.04 | 0.01 ± 0.01 | 0.25 ± 0.04 | 0.08 ± 0.03 | 0.84 ± 0.02 |
| dense_noisy | 0.75 ± 0.03 | 0.86 ± 0.04 | 0.00 ± 0.00 | 0.14 ± 0.04 | 0.07 ± 0.03 | 0.73 ± 0.02 |
| heldout_dense | 0.60 ± 0.05 | 0.67 ± 0.07 | 0.00 ± 0.00 | 0.32 ± 0.07 | 0.07 ± 0.03 | 0.75 ± 0.01 |
| heldout_narrow | 0.43 ± 0.04 | 0.49 ± 0.06 | 0.01 ± 0.01 | 0.51 ± 0.06 | 0.09 ± 0.06 | 0.73 ± 0.03 |
| heldout_big | 0.36 ± 0.05 | 0.39 ± 0.06 | 0.01 ± 0.01 | 0.59 ± 0.07 | 0.09 ± 0.07 | 0.79 ± 0.02 |

## Notes

- Differences smaller than the seed-to-seed std are not reliable. With few seeds the p-values have little power, and many comparisons are shown, so single small p-values are expected by chance.
- The pooled CBF violation rate depends on the outcome mix and is not comparable between filter off and on (see CHANGES.md section 4); 'near obstacles' normalizes for exposure.
- In the learning-curve figures 'seen' means categories trained on and 'heldout' means categories never trained on; learning_curve_training.png shows the trained-on ones only.
- Collision rate with the filter on is close to zero by construction; the filter-on failures are mostly timeouts.
- Training rewards (rewards.png) are collected on each method's own category mix: an adaptive curriculum trains more on harder categories, so a lower training reward is expected and does not mean a worse policy. Compare methods on the fixed-layout final evaluation instead.
