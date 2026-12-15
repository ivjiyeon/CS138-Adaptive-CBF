# Method comparison (2D)

Seeds with a final evaluation: `sparse_only`=10

Cells: mean over seeds [95% bootstrap CI]. **off** = raw policy action executed (what the policy learned); **on** = CBF filter (and nominal escape) executed at test time. 'seen' = categories the method trained on, 'heldout' = never trained on. Safe success + collision + timeout do not sum to 1 (an episode can reach the goal after entering the unsafe set); goal + collision + timeout do.

## 1. Headline metrics, filter off and on

### Safe success (higher is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained on sparse only | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] |

### Collision rate (lower is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained on sparse only | 0.04 [0.02, 0.06] | 0.01 [0.00, 0.02] | 0.23 [0.16, 0.33] | 0.11 [0.08, 0.13] |

### Timeout rate (lower is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained on sparse only | 0.96 [0.93, 0.98] | 0.99 [0.98, 1.00] | 0.77 [0.67, 0.84] | 0.89 [0.86, 0.92] |

### Goal rate, any safety outcome

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained on sparse only | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] |

### SPL: success weighted by path length (higher is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained on sparse only | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

### Path efficiency of successful episodes (conditional on success)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained on sparse only | 0.91 | 0.91 | 0.85 | 0.80 |

### CBF violation rate of the raw action (lower is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained on sparse only | 0.00 [0.00, 0.01] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.03] | 0.11 [0.05, 0.18] |

## 2. Adaptive curriculum minus each baseline (paired by seed)

> Missing baselines: cbf, cbf_mix_static, cbf_mix_replay, rl. Without the two mix-matched controls a difference to `cbf` can come from category frequency alone (run_controls.sbatch).

_No adaptive runs found._

## 3. Safe success and timeout per category

### safe_success, filter off

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained on sparse only | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |

### safe_success, filter on

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained on sparse only | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

### timeout_rate, filter off

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained on sparse only | 0.96 [0.93, 0.98] | 0.88 [0.81, 0.94] | 0.80 [0.70, 0.87] | 0.80 [0.69, 0.88] | 0.79 [0.70, 0.86] | 0.74 [0.64, 0.82] | 0.69 [0.58, 0.77] | 0.68 [0.57, 0.76] |

### timeout_rate, filter on

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained on sparse only | 0.99 [0.98, 1.00] | 0.96 [0.94, 0.98] | 0.92 [0.90, 0.95] | 0.91 [0.88, 0.94] | 0.90 [0.88, 0.92] | 0.86 [0.83, 0.89] | 0.84 [0.80, 0.88] | 0.82 [0.78, 0.85] |

### collision_rate, filter off

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained on sparse only | 0.04 [0.02, 0.06] | 0.11 [0.06, 0.18] | 0.20 [0.13, 0.29] | 0.20 [0.12, 0.31] | 0.20 [0.14, 0.29] | 0.26 [0.18, 0.36] | 0.31 [0.23, 0.42] | 0.32 [0.24, 0.43] |

### collision_rate, filter on

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained on sparse only | 0.01 [0.00, 0.02] | 0.03 [0.02, 0.05] | 0.07 [0.05, 0.09] | 0.08 [0.06, 0.11] | 0.10 [0.07, 0.12] | 0.13 [0.10, 0.16] | 0.16 [0.12, 0.19] | 0.18 [0.15, 0.21] |

## Reading guide

- Claim 'adaptive helps' only where its difference to `cbf`, `cbf_mix_static` AND `cbf_mix_replay` is positive with an interval excluding 0 (marked *).
- A higher filter-on safe success together with a higher timeout rate means the filter is freezing the robot, not that the policy is safer; look at both.
- `rl` never had the filter during training, so its filter-on row measures a test-time filter bolted onto an unaware policy.
- Path efficiency is conditional on success: compare SPL for an unbiased efficiency number.
