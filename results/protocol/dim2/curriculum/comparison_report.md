# Method comparison (2D)

Seeds with a final evaluation: `curriculum`=10

Cells: mean over seeds [95% bootstrap CI]. **off** = raw policy action executed (what the policy learned); **on** = CBF filter (and nominal escape) executed at test time. 'seen' = categories the method trained on, 'heldout' = never trained on. Safe success + collision + timeout do not sum to 1 (an episode can reach the goal after entering the unsafe set); goal + collision + timeout do.

## 1. Headline metrics, filter off and on

### Safe success (higher is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained with adaptive curriculum | 0.02 [0.00, 0.06] | 0.04 [0.00, 0.12] | 0.01 [0.00, 0.03] | 0.03 [0.00, 0.07] |

### Collision rate (lower is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained with adaptive curriculum | 0.32 [0.23, 0.41] | 0.09 [0.07, 0.11] | 0.64 [0.48, 0.78] | 0.21 [0.15, 0.26] |

### Timeout rate (lower is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained with adaptive curriculum | 0.65 [0.54, 0.76] | 0.86 [0.79, 0.90] | 0.34 [0.19, 0.50] | 0.74 [0.70, 0.78] |

### Goal rate, any safety outcome

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained with adaptive curriculum | 0.03 [0.00, 0.08] | 0.05 [0.00, 0.13] | 0.02 [0.00, 0.05] | 0.05 [0.01, 0.11] |

### SPL: success weighted by path length (higher is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained with adaptive curriculum | 0.02 [0.00, 0.06] | 0.04 [0.00, 0.11] | 0.01 [0.00, 0.03] | 0.03 [0.00, 0.06] |

### Path efficiency of successful episodes (conditional on success)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained with adaptive curriculum | 0.77 [0.68, 0.86] | 0.74 [0.65, 0.82] | 0.77 [0.66, 0.89] | 0.72 [0.66, 0.79] |

### CBF violation rate of the raw action (lower is better)

| method | seen, off | seen, on | heldout, off | heldout, on |
|---|---|---|---|---|
| Trained with adaptive curriculum | 0.05 [0.02, 0.07] | 0.17 [0.11, 0.24] | 0.16 [0.08, 0.26] | 0.42 [0.26, 0.57] |

## 2. Adaptive curriculum minus each baseline (paired by seed)

> Missing baselines: cbf, cbf_mix_static, cbf_mix_replay, rl. Without the two mix-matched controls a difference to `cbf` can come from category frequency alone (run_controls.sbatch).

_No adaptive runs found._

## 3. Safe success and timeout per category

### safe_success, filter off

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained with adaptive curriculum | 0.03 [0.00, 0.09] | 0.02 [0.00, 0.06] | 0.02 [0.00, 0.05] | 0.02 [0.00, 0.06] | 0.02 [0.00, 0.06] | 0.01 [0.00, 0.03] | 0.01 [0.00, 0.03] | 0.02 [0.00, 0.04] |

### safe_success, filter on

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained with adaptive curriculum | 0.04 [0.00, 0.11] | 0.04 [0.00, 0.12] | 0.05 [0.00, 0.13] | 0.05 [0.00, 0.12] | 0.04 [0.00, 0.11] | 0.03 [0.00, 0.08] | 0.03 [0.00, 0.07] | 0.03 [0.01, 0.07] |

### timeout_rate, filter off

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained with adaptive curriculum | 0.88 [0.80, 0.94] | 0.77 [0.68, 0.85] | 0.57 [0.44, 0.70] | 0.46 [0.30, 0.62] | 0.56 [0.42, 0.69] | 0.41 [0.25, 0.57] | 0.33 [0.16, 0.49] | 0.30 [0.15, 0.46] |

### timeout_rate, filter on

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained with adaptive curriculum | 0.94 [0.87, 0.97] | 0.89 [0.83, 0.93] | 0.84 [0.78, 0.88] | 0.81 [0.75, 0.86] | 0.81 [0.74, 0.85] | 0.76 [0.71, 0.81] | 0.73 [0.68, 0.79] | 0.73 [0.69, 0.77] |

### collision_rate, filter off

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained with adaptive curriculum | 0.09 [0.06, 0.12] | 0.20 [0.14, 0.27] | 0.40 [0.29, 0.52] | 0.50 [0.36, 0.66] | 0.41 [0.30, 0.53] | 0.57 [0.42, 0.72] | 0.65 [0.49, 0.81] | 0.68 [0.53, 0.83] |

### collision_rate, filter on

| method | sparse | medium | dense | narrow | dense_noisy | heldout_dense | heldout_narrow | heldout_big |
|---|---|---|---|---|---|---|---|---|
| Trained with adaptive curriculum | 0.02 [0.02, 0.03] | 0.07 [0.05, 0.07] | 0.11 [0.08, 0.13] | 0.14 [0.10, 0.17] | 0.14 [0.10, 0.16] | 0.19 [0.14, 0.24] | 0.22 [0.15, 0.27] | 0.22 [0.15, 0.29] |

## Reading guide

- Claim 'adaptive helps' only where its difference to `cbf`, `cbf_mix_static` AND `cbf_mix_replay` is positive with an interval excluding 0 (marked *).
- A higher filter-on safe success together with a higher timeout rate means the filter is freezing the robot, not that the policy is safer; look at both.
- `rl` never had the filter during training, so its filter-on row measures a test-time filter bolted onto an unaware policy.
- Path efficiency is conditional on success: compare SPL for an unbiased efficiency number.
