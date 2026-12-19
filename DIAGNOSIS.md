# Why the adaptive curriculum does not beat uniform CBF-RL, and how this setup differs from the paper

Evidence comes from the 5-seed, 2M-step runs in `runs/experiments/dim2` and from policy-independent simulations
(`python diagnose_task_pool.py`, full output in `results/diagnosis/task_pool_diagnosis.md`). Nothing was retrained.

## 1. Findings (most important first)

1. **The pool has almost nothing to learn beyond what the CBF filter already does.** A controller with no learning
   ("drive straight at the goal, CBF filter on") reaches the same safe success as the learned filtered policy on the
   SAME evaluation layouts (seed 10000+, 200 layouts):

   | category | feasible ceiling | reactive baseline | CBF-RL (filter on) | adaptive (filter on) |
   |---|---|---|---|---|
   | sparse | 1.00 | 1.00 | 0.92 | 0.86 |
   | medium | 1.00 | 0.96 | 0.85 | 0.84 |
   | dense | 0.99 | 0.91 | 0.79 | 0.77 |
   | narrow | 0.98 | 0.69 | 0.63 | 0.64 |
   | dense_noisy | 0.99 | 0.65 | 0.68 | 0.67 |
   | heldout_dense | 0.95 | 0.51 | 0.52 | 0.53 |
   | heldout_narrow | 0.79 | 0.33 | 0.37 | 0.37 |
   | heldout_big | 0.66 | 0.39 | 0.32 | 0.36 |

2. **The categories are one difficulty axis, and a shallow one.** Shortest safe path / straight distance is 1.01-1.07
   for all trained categories: the robot never needs a detour. Categories differ in obstacle density only
   (unsafe area 5 % -> 31 %). Failures are timeouts (stuck in a local minimum of the greedy + filter behaviour), not
   collisions: raw-action collision is 0.07-0.11 in EVERY category. A feed-forward policy that sees only the 5 nearest
   obstacles and has no memory cannot escape those minima, whatever the sampling order.
3. **The held-out categories are partly unsolvable.** Only 66 % of `heldout_big` and 79 % of `heldout_narrow`
   layouts have a safe path. Their low scores are a ceiling, not a generalization failure.
4. **The adaptive curriculum is nearly uniform.**
   * Its CBF difficulty score is 0.04-0.12 for every category (spread 0.06); softmax(beta=1) alone gives
     0.19-0.20 per category.
   * The floor (0.10 x 5 categories) forces 50 % of all episodes to be uniform.
   * The learning-progress term is noise-dominated: with a constant true success rate it averages 0.45, five times
     the safety score. It decides the mix.
   * Realized average mix: sparse 15 %, medium 17 %, dense 21 %, narrow 25 %, dense_noisy 23 % (TV distance to
     uniform 0.084).
5. **The score ranks categories wrongly.** `narrow` is the hardest trained category (failure 0.40) but has one of the
   lowest violation rates (0.016 in the seed-0 evaluation); Spearman(score, failure) is 0.70 for `cbf` but 0.30 for
   `cbf_adaptive`. CBF violations measure how often the policy leans on the filter, not how hard the task is.
6. **The comparison cannot detect small effects.** Trained-on safe success 0.688 vs 0.659 (p = 0.13), held-out
   0.396 vs 0.414 (p = 0.35); with 5 seeds the smallest detectable effect is about 0.045. Learning-curve AUC
   0.601 vs 0.595 (p = 0.76).
7. **Stage 2 of the protocol is confounded.** Its +0.11 on complex categories (filter off) comes with 2x total
   steps, and stage 1 could see only 2 obstacle slots (observation mask), so much of the gain is simply seeing more
   obstacles. With the filter on, stage 2 is -0.01 vs stage 1.

## 2. Is discrete vs. continuous the problem?

Only a minor part. A continuous axis lets the curriculum ask for "slightly harder than now", but that needs a
reliable signal (finding 4-5) and a difficulty axis with headroom (finding 1-3). With the current pool and signal a
continuous version would also be close to uniform.

## 3. What to change, in order of expected impact

1. **Make the pool relevant.** Add tasks that need learned behaviour: concave traps / U-shaped obstacle clusters,
   layouts with tortuosity >= 1.5, passages only slightly wider than 2 * d_min, random start/goal directions
   (currently start is always on the left face, goal on the right). Reject-sample infeasible layouts or report
   success relative to the feasible fraction. Check every new category with `diagnose_task_pool.py`: keep it only if
   the reactive baseline is clearly below the feasible ceiling.
2. **Give the policy what it needs for those tasks:** previous action / velocity in the observation, or a GRU,
   or a coarse local occupancy / lidar input.
3. **Restore the paper's reward balance** (table below) so the safe-RL gap exists, then ablate `cbf_reward_weight`
   in paper-normalised units, and run `--filter_imitation_coef 0` (the paper has no imitation loss).
4. **Replace the curriculum signal** by success-based learnability on a continuous difficulty
   (`src/continuous_curriculum.py`, unit-tested, NOT yet trained): weight p(1-p) per difficulty bin, 20 % uniform mix.
5. **Evaluate fairly:** 10-20 seeds; report sample efficiency (steps to 50 % success, learning-curve AUC) next to
   final success; add equal-budget controls (sparse-only continued for the same steps; stage 2 with `uniform`).

## 4. Settings vs. the paper (arXiv 2510.14959v6, single-integrator navigation)

| item | paper | this project | verdict |
|---|---|---|---|
| Dynamics | q_{k+1} = q_k + v_k dt | x += (u + noise) dt, dt = 0.1 | same model |
| Barrier h | min over obstacles/walls of dist - radii | min_i dist_i - r_i - d_min, no wall barrier (position is clipped) | equivalent; walls missing |
| Filter | closed form (20), one constraint | cyclic projection over all constraints + speed clip | same for one active constraint; can re-violate after clipping |
| Class-K gain alpha, dt | not stated for this task | alpha = 1, dt = 0.1 (1 - dt*alpha = 0.9 in [0,1)) | satisfies Theorem 1 condition |
| CBF reward | min(a'v - b, 0) + exp(-\|v - v_safe\|^2 / sigma^2) - 1 | same form, sigma = 0.5 | matches |
| CBF reward weight (Table II) | 100 | 0.5 | **differs** (10x weaker relative to full-speed progress: 100/20 = 5 vs 0.5/1) |
| Progress reward | 20 * (d_prev - d_now) / (v_max dt) | 10 * (d_prev - d_now) | scale differs |
| Goal / obstacle / wall reward | +1 / -1 / -1 | +10 / -10 / none | **differs** (about 200x larger relative to progress) |
| Timeout / alive | -10 / +0.01 | none / -0.01, plus stall penalty | differs |
| Policy update | PPO on r_nominal + r_cbf (Alg. 1) | PPO + auxiliary filter-imitation loss (0.5) | **addition**, not in the paper |
| Ablations | Dual, Reward-only, Filter-only, Nominal (+DR) | rl, cbf (= dual), cbf_adaptive, pref | reward-only and filter-only missing |
| Deployment | no runtime filter | evaluated with filter off and on | matches |
| Training scale | 4096 parallel envs, 1500 steps | 1 env, 2M steps, 4096-step rollouts, MLP 2x32 | much smaller batch |
| Noise / DR | N(0,1) scaled to 20 % of v_max | per-category noise 0.0-0.3 | similar |
| Success metric | reach goal; failure = collision | safe success (goal and never h < 0); timeouts fail | stricter, not comparable to Table I |

Consequence: in the paper the nominal policy reaches 51 % and the dual policy 92.7 % (no runtime filter). Here the
trained-on safe success is 0.667 (RL) vs 0.688 (CBF-RL), although RL collides 0.22 vs 0.09. The relatively large
collision penalty makes the plain RL baseline already cautious, so the headroom that safety training and any
curriculum on top of it can exploit is much smaller than in the paper.

## 5. Implementation status (what is actually in the code)

| recommendation / paper difference | status |
|---|---|
| Diagnostics (pool geometry, reactive baseline, signal, effect size) | done: `diagnose_task_pool.py`, `src/pool_analysis.py` |
| Continuous learnability curriculum | done and wired into `train_parallel.py --curriculum learnability` (anchors in `DEFAULT_DIFFICULTY_ANCHORS`); unit-tested, **not yet trained to convergence** |
| Paper reward balance, timeout penalty, alive reward | done: `paper_matched_env_config()` / `--reward_preset paper` (see warning below) |
| Wall barriers + wall collision | done: `EnvConfig.wall_barriers` (in the paper preset) |
| Random start/goal | done: `EnvConfig.randomize_start_goal` (in the paper preset) |
| No filter-imitation loss (paper) | done: preset default 0.0 (`--filter_imitation_coef` still overrides) |
| Parallel environments | done: `src/vector_env.py`, `train_parallel.py --num_envs N` |
| Ablations (reward-only, filter-only) | not done (not requested) |
| Harder pool (traps, detours), memory/GRU in the policy | **not done** |
| More seeds, equal-budget controls | not done (needs your compute); parallel training makes it cheap |
| Closed-form single-constraint filter, MLP size, unknown alpha | kept as is (multi-constraint projection is a superset) |

### Parallel environments
`VectorizedCBFNavEnv` steps N environments with NumPy. Checked in `tests/test_vector_env.py` by replaying identical
layouts and actions through `CBFNavEnv` and the batched env (project, unfiltered, paper+walls+random start/goal and
adaptive-safety configs; every reward, margin, intervention, clearance, flag and observation must match). A deliberately
broken filter makes these tests fail. Throughput on 1 CPU core: single env ~8k steps/s, batched env 200-260k steps/s,
end-to-end training ~15-22k steps/s (2M steps in about 2 minutes instead of 10+). `PPOAgent.update_parallel` computes GAE
per environment and shares the optimizer code with `update()`; `update()` is bitwise unchanged (checked against a
reference captured before the refactor, as is the default environment).
Use `--num_envs 1024 --rollout_horizon 8` or more environments on a bigger machine; PPO batch = num_envs * rollout_horizon.

### Warning: the paper's reward balance did not train well in this task
Training with `--reward_preset paper` (2M steps, 256 envs, 1 seed) gives collisions ~0 but ~40 % timeouts in EVERY
category, even `sparse` (goal rate 0.62; the project preset reaches 0.85-0.93 with the same pipeline). The policy stops
0.4-0.8 away from the goal in open space at zero speed. The same checkpoint reaches the goal 83 % of the time with the
stochastic policy but 62 % with the deterministic mean action, so the stall is a fixed point of the mean action.
Variants tried (1 seed, 1.2M steps, so indicative only): alive reward 0 -> sparse 0.75; alive 0 + goal bonus 20 -> 0.60;
project terminal rewards with the paper's CBF weight ratio (5x progress) and no imitation -> 0.70. None fixes it, which
points at the large CBF weight (and no imitation loss) rather than at a single reward term. Cause not isolated.

### Does the filter-imitation loss fix the stall? No (paper preset), but it matters a lot in the project preset
Safe success, filter off, one seed, same pipeline (`--filter_imitation_coef` 0 vs 0.5):

| preset | imitation | sparse | medium | dense | narrow | dense_noisy | mean |
|---|---|---|---|---|---|---|---|
| paper (2M steps, 60 episodes) | 0 | 0.62 | 0.63 | 0.37 | 0.57 | 0.60 | 0.56 |
| paper | 0.5 | 0.67 | 0.48 | 0.38 | 0.47 | 0.53 | 0.51 |
| project (1.6M steps, 40 episodes) | 0.5 | 0.85 | 0.88 | 0.78 | 0.65 | 0.75 | 0.78 |
| project | 0 | 0.75 | 0.45 | 0.35 | 0.28 | 0.50 | 0.47 |

With the paper's reward balance the stall (about 35-40 % timeouts everywhere) is unchanged by imitation, so it is not the
missing ingredient there. With the project balance, removing imitation costs about 0.3 safe success: the loss is what lets
the policy learn the filter's corrections. It is NOT in the paper's Algorithm 1, so keep it identical across all methods you
compare and state the deviation. `train_parallel.py` therefore defaults to 0.5 for `--reward_preset project` and 0.0 for
`paper`; `run_cbf_weight_sweep.sbatch` runs both values over a CBF-weight grid. Single seeds, so treat the differences
below about 0.1 as noise.
