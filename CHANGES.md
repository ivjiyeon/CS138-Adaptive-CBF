# Changes after the analysis of `results/`

## Parallel environments, paper preset and diagnostics (latest)
- `src/vector_env.py`, `train_parallel.py`, `PPOAgent.update_parallel/select_actions/estimate_values` (the old `update` is
  bitwise unchanged); about 20k env-steps/s end to end instead of about 2-3k.
- `EnvConfig`: `step_reward`, `timeout_penalty`, `wall_barriers`, `randomize_start_goal`, `min_start_goal_distance`,
  `reward_scale` (defaults keep the old behaviour bitwise); `paper_matched_env_config()`; `cbf.py` optional wall barriers.
- `LearnabilityCurriculum` (continuous difficulty), `CBFNavEnv.reset(options={"category_spec": Category})`.
- Diagnostics: `diagnose_task_pool.py`, `src/pool_analysis.py`, `sample_efficiency_report.py`; scripts `run_parallel_experiments.sbatch`,
  `run_cbf_weight_sweep.sbatch`, `run_diagnostics.sh`, `smoke_test.sh`; `cbf_learnability` registered in the plot method lists.
- Findings: see `DIAGNOSIS.md` (task pool has little headroom; adaptive curriculum is close to uniform; paper reward balance stalls).


Everything below was found by analysing the earlier runs (`runs/`, 3 seeds, 1M steps). Old checkpoints are
**not comparable** with new ones (new normalizer, reward and default settings): retrain everything.

## 1. Bugs / measurement problems fixed

| Problem found in `results/` | Fix | Where |
|---|---|---|
| Sparse-only policy "collapsed" on `medium`/`dense` (0.83 -> 0.03) because the observation normalizer divided padded obstacle slots 3-5 by sqrt(2e-10+1e-8) (~10,000x gain, inputs saturate at +-10). Masking those slots recovered 0.57 (2D medium) and 0.81 (3D medium) with the OLD checkpoints. | Std floor (`minimum_std=0.1`) in `RunningNormalizer`; `observation_mask="auto"` hides obstacle slots that never varied in the training pool | `src/agent.py`, `train.py` |
| Path efficiency > 1 in 32% of rows (episode ends `goal_radius` before the goal) | `(start_goal_distance - goal_radius) / path_length`, capped at 1 | `src/env.py` |
| Timeouts (the dominant failure with the filter on, 31-55% of 2D episodes) were not reported | `timeout_rate` in every evaluation/CSV/plot | `evaluate.py`, `src/plotting.py` |
| CBF filter freezes the robot ("safe but stuck") | Small anti-stall reward term (`stall_penalty_weight=0.02`) | `src/env.py`, `src/config.py` |
| 3D was *easier* than 2D at the same obstacle counts | `obstacle_count_scale` (default 3.0 in 3D) | `src/config.py`, `train.py` |
| Pooled "CBF violation rate" depends on the outcome mix (see section 3) | exposure-aware metrics `violation_rate_near`, `near_obstacle_share`, `episode_violation_rate` | `evaluate.py`, protocol figure |

## 2. Curriculum

* **Adaptive curriculum rewritten** (`src/curriculum.py`): absolute difficulty scores (no max-normalisation),
  `softmax_beta` 3 -> 1, hard probability floor of 10% per category (was 4%), learning-progress term,
  EMA smoothing of probabilities. Updated after **every PPO update** from free training-episode statistics
  (was 24 updates per run from 10-episode evaluations). Old behaviour: easy categories got 8% of the
  training, in 3D `narrow` got 82%.
* **Fixed schedule** no longer starves hard categories (old mix 46/26/16/9/4 % -> 30/22/17/14/17 %).
* **Protocol is now two stages**: (1) train on `sparse` only, (2) continue that policy (warm start from the
  stage-1 checkpoint of the same seed: weights + observation statistics, fresh optimizer, normalizer count capped
  at 100k, observation mask recomputed so all obstacle slots become visible) with the adaptive curriculum
  (`--stage2_curriculum`, `--stage1_steps`, `--stage2_steps`; new `train.py --init_checkpoint`). The experiments
  (`run_experiments.sbatch`) still train every method from scratch.

## 3. Why curriculum + filter showed higher collision / CBF-violation rates in `protocol_comparison.png`

Episode-level diagnosis of the OLD protocol checkpoints (dim2, 3 seeds, 50 layouts x {dense, narrow,
heldout_dense}):

| filter | policy | collision | goal | timeout | mean steps | violation (all steps) | near-obstacle share | violation (near steps) |
|---|---|---|---|---|---|---|---|---|
| off | sparse_only | 0.58 | 0.03 | 0.39 | 152 | 0.144 | 0.32 | 0.43 |
| off | curriculum  | 0.60 | 0.35 | 0.04 | 64  | 0.227 | 0.33 | 0.63 |
| on  | sparse_only | 0.01 | 0.05 | 0.93 | 289 | 0.366 | 0.52 | 0.69 |
| on  | curriculum  | 0.00 | 0.70 | 0.30 | 162 | 0.462 | 0.56 | 0.81 |

1. **Collision rates are essentially equal** (filter off: 0.58 vs 0.60; filter on: 0.00 for the curriculum,
   0.01 for sparse_only), so the collision gap is not a real effect of the curriculum.
2. **The pooled violation rate is a ratio of sums over steps, so it is confounded by the outcome mix.**
   Sparse-only times out 39% (filter off) / 93% (filter on) of the episodes: 300-step episodes in which it
   mostly wanders or sits still, which dilutes the rate. The curriculum policy actually drives to the goal
   (goal rate 0.35 / 0.70), so it spends its steps in clutter. Per outcome the rates are nearly identical
   (goal episodes: 0.137 vs 0.118 filter off).
3. **A real residual effect remains**: when near obstacles the curriculum raw action violates the CBF
   condition more often (0.63 vs 0.43 off, 0.81 vs 0.69 on). The policy was trained *with* the filter active
   and `-0.5 * min(margin, 0)` is small compared with progress reward, so it learned to push toward the goal
   and let the filter correct it (filter-dependence; intervention magnitude 0.19-0.22 vs 0.01-0.08).
4. The sparse-only numbers are also distorted by the normalizer artifact (section 1): it barely moves
   (goal rate 0.03), so it looks "safe".

**Fix:** (a) report exposure-normalised metrics (new panels in `protocol_comparison.png`); (b) give the policy
the filter's correction as supervision: auxiliary loss pulling the policy mean toward the executed
(filtered) action, `--filter_imitation_coef` (default 0.5; the CBF-RL paper's "direct corrective
supervision"). Short test (adaptive curriculum, 1 seed, 307k steps, 40 episodes/category, hard + held-out
categories):

| variant | filter | safe success | collision | timeout | violation near obstacles | intervention |
|---|---|---|---|---|---|---|
| baseline          | off | 0.18 | 0.63 | 0.08 | 0.55 | 0.060 |
| + imitation 0.5   | off | 0.24 | 0.39 | 0.31 | 0.31 | 0.012 |
| + CBF reward x4   | off | 0.12 | 0.08 | 0.81 | 0.14 | 0.004 |
| baseline          | on  | 0.33 | 0.00 | 0.51 | 0.84 | 0.222 |
| + imitation 0.5   | on  | 0.27 | 0.00 | 0.65 | 0.52 | 0.014 |
| + CBF reward x4   | on  | 0.12 | 0.00 | 0.88 | 0.22 | 0.013 |

Raising the CBF reward weight only makes the policy freeze (80-90% timeouts); the imitation loss reduces
violations and collisions without freezing, at the cost of more timeouts when the filter is on. This is a
single short run: confirm with several seeds (`--filter_imitation_coef 0` vs the default 0.5 on `cbf_adaptive`).

## 4. Why the CBF violation rate is always higher with the filter ON (experiments/)

Verified on the old runs: it is higher in 100% of the 2D rows (every method, seed, category; roughly 2x:
mean 0.19 -> 0.41 for RL, 0.15 -> 0.35 for CBF) and in 3D except for trivial `sparse` categories where both are ~0.
Definition: the rate is the fraction of steps whose **raw** action has CBF margin `grad(h).u_raw + alpha*h < 0`, in
both settings. For one checkpoint the two settings differ only in which action is executed, i.e. which states are
visited. Step-level replay of the same layouts (3 methods x 3 seeds x 4 categories, `diagnose_filter_violation.py`):

* **Same states, same rate at the start:** first 20 steps 0.132 (off) vs 0.129 (on). The gap appears only after the
  trajectories diverge: steps >= 60 are 0.082 (off) vs 0.388 (on).
* **Filter ON rides the safe-set boundary.** When the constraint is active the filter enforces
  `dh/dt = -alpha*h`, so h decays toward 0 and the robot slides along the obstacle at the d_min margin: 13% of ON
  steps have 0 <= h < 0.05 (OFF: 1.1%). There the raw goal-directed action violates the condition 97.5% of the time.
* **Filter OFF removes the exposure:** a robot that gets close collides and the episode ends, or it steers away and
  stays far (60% of OFF steps have h > 1, where violations are ~0). With the filter ON it survives and keeps pushing
  against the obstacle (long timeouts stuck near obstacles add many violating steps).
* **Decomposition** (0.148 OFF -> 0.346 ON): ~0.141 comes from the state distribution (ON states, OFF rates),
  ~0.025 from higher rates at equal distance (within-bin), the rest is interaction. So ~70% of the gap is *where* the
  robot is, not a different behaviour at the same place.

Interpretation: it is not evidence that the filter is unsafe (filter-on collisions are ~0). It measures how often the
policy asks the filter for a correction, i.e. filter-dependence; it is not comparable between filter off and on.
Compare methods within one setting; use `violation_rate_near` / `near_obstacle_share` when outcome mixes differ.

## 5. Training / experiment design
`entropy_coef` 0 -> 0.005, `target_kl` early stop, linear LR annealing, 2D default 2M steps, 5 seeds (10 for
final), 200 evaluation episodes, bootstrap CIs in `analyze_results.py`. Experiment methods were reduced to four:
`rl`, `cbf`, `cbf_adaptive`, `cbf_adaptive_pref` (adaptive safety is the project's namesake). The fixed-curriculum
run and the static/ablation controls were dropped; `--curriculum fixed` and `--filter_imitation_coef 0` remain
available in `train.py` for one-off runs. Tests: `python -m unittest discover tests`.

## 6. Reading the 5-seed, 2M-step results (CBF-RL vs CBF-RL + adaptive curriculum)

* **Loss curves are not evidence of over-fitting.** Policy loss drifts to ~0 and value loss rises late because the
  learning rate is annealed to 0 (KL and clip fraction -> 0) and because the return scale grows as the policy
  improves (mean step reward 0.04 -> 0.27, squared return scale x40, while value loss only x2.4). Evaluation
  safe success keeps rising or stays flat in the last 30% of training (slope about +0.05 per 1M steps, seen and
  held-out). PPO uses fresh on-policy data for every update, so its training losses are not a generalization measure.
* **Adaptive vs uniform on held-out categories: no significant difference.** Held-out safe success +0.018 (p=0.35),
  trained-on categories -0.029 (p=0.13), 5 seeds. The old `heldout_generalization.png` used the last periodic
  evaluation (10 episodes per category), so its bars were very noisy; it now uses the 200-episode final evaluation.
  The adaptive curriculum's average mix is only mildly different from uniform (sparse 15% vs 20%, narrow 25%).
  `experiments_report.md` lists every difference with a Welch p-value.

## 7. Not validated
The code is unit-tested; the plotting/report changes were checked on the 5-seed, 2M-step experiment runs. The
defaults (floor 0.10, beta 1, imitation 0.5, stall penalty 0.02, 3D obstacle scale 3) are reasoned choices that were
not tuned. The 2D experiment runs also use settings that differ from the defaults documented above (hidden size 32
with ReLU, 1000 steps per episode, adaptive curriculum that narrows its focus over training).
