# Changes in this revision

All old results (`results/experiments/...` and any `runs/` folder) were produced by the previous code
and are **not comparable** with new runs. Re-run everything (`bash submit_all.sh`, then
`bash analyze_runs.sh runs/experiments/dim2`). Old checkpoints still load for evaluation:
`src/config.env_config_from_checkpoint` rebuilds them with the new features switched off.

## Fix first (these change conclusions)

### 1. Observation normalizer (`src/normalization.py`, `src/env.py`)
**Bug:** empty obstacle slots are padded with constants. After training on `sparse` (2 obstacles, 5 slots),
slots 3–5 have zero variance, and the old normalizer divided by `sqrt(var + 1e-8)`. When those slots are
filled on denser layouts, the normalized inputs explode to about 1e4 and are clipped at ±10.
Measured with random actions: after normalizing on `sparse`, **55% of `dense` features were clipped**.
A std floor alone brings this to 11%. Floor plus masked slots gives 0% (max |z| = 3.0).

**Fix:**
- Each slot now carries a `present` flag (`EnvConfig.observe_slot_mask`, default on).
- Obstacle features share one set of statistics across slots, computed **only from present slots**. Padded slots become 0 after normalization, and the flag passes through unnormalized.
- Every divisor is `max(std, 0.1)` (`--std_floor`).

### 2. Path efficiency and timeout rate (`src/env.py`, `evaluate.py`)
**Bug:** the goal counts as reached `goal_radius` (0.4) before its center, but the old efficiency was
`start_goal_distance / travelled`, so values could exceed 1. On a straight run it gave **1.045**.

**Fix:**
- Efficiency is now `min(1, (start_goal_distance − goal_radius) / travelled)`, which gives 0.996 on the same run. It is still conditional on success.
- New `spl` metric: success × efficiency, averaged over all episodes, so it is unbiased.
- New `timeout_rate` metric (goal + collision + timeout = 1). It is now a headline metric in every table and figure.

### 3. Seeds, episodes, intervals
- 10 seeds (`run_experiments.sbatch` 0–49, `run_protocol.sbatch` 0–19).
- 200 final evaluation episodes per category and filter setting.
- `src/stats.py` replaces "± std over 3 seeds" with a 95% percentile bootstrap CI over seeds. Method differences use a **paired** bootstrap (seed k vs seed k).
- Learning curves, bar charts, `summary.csv` and the protocol report all use these intervals. `summary.csv` now comes from `final_evaluation.csv` (filter off and on) rather than the 10-episode last log row.

## Adaptive curriculum (`src/curriculum.py`, `train.py`)
1. **Absolute scores, β = 1.** There is no max-normalization, so a 0.01 vs 0.02 violation rate no longer looks like 0.5 vs 1.0.
2. **Default score `progress_band`:** learning progress `|EMA_fast − EMA_slow|` of safe success (scaled so a 0.1 change = 1, capped at 2), plus a band score that is 1 when success is in [0.3, 0.7] and falls to 0 at 0 and 1. An unlearnable category has neither, so it is not chased. In a synthetic test, the improving categories got 0.26–0.32 and the stuck one stayed at 0.13. `--curriculum_score violation` keeps the old idea, now with absolute values.
3. **Floor and smoothing:** each category keeps ≥ 10% (`--category_floor`), and the probabilities are an EMA (`--probability_smoothing 0.3`).
4. **Signal:** by default, the curriculum updates every 2 PPO updates from the training-episode outcomes, at no extra cost. `--curriculum_signal eval` runs a dedicated unfiltered evaluation instead (20 episodes per category, layouts change every time). With the filter on during training, the `train` signal measures filtered safe success; use `eval` if the curriculum should follow the unfiltered policy.

## CBF-RL training setup (`train.py`, `src/agent.py`, `src/env.py`)
1. **Executed-action PPO** (`--update_action executed`, the default): when the filter or escape changes the action, the buffer stores the executed control (in action units) and its log-probability under the behaviour policy. `--update_action raw` gives the old behaviour.
2. **Anti-stall:**
   - A `stall_penalty` of 0.05 per step applies while executed speed < 10% of max.
   - A **nominal escape**: after 10 stalled steps while the filter is acting, a tangential velocity (half of max speed, toward the goal side) is added to the raw action and re-filtered. It stays on until the filter stops acting.
   - The escape is part of the filter, so it runs in filter-on evaluation, never in filter-off.
   - Test: a greedy go-to-goal robot facing an obstacle froze for 261 steps and timed out without the escape. With it, the robot reached the goal in 112 steps with no collision.
3. **PPO settings:**
   - `entropy_coef 0.005`
   - `target_kl 0.02`: the update stops when a minibatch KL exceeds 1.5 × target. It uses the `(r − 1) − log r` estimator.
   - Linear LR annealing (disable with `--no_lr_anneal`)
   - Default 2.5M steps
   - `train_losses.csv` logs LR, epochs completed, early stops, filter-active, escape and stall fractions, and the timeout fraction.

## Presenting results (`src/report.py`, `run_controls.sbatch`, `submit_all.sh`)
- New controls:
  - `cbf_mix_static` (`--curriculum static --mix_from <adaptive run>`): the adaptive run's overall episode mix.
  - `cbf_mix_replay` (`--curriculum replay`): its probability schedule over time, with no feedback from the policy.
  - Both need `episodes_*` / `sampling_prob_*` columns, which `train.py` now logs per update.
- `comparison_report.md` and `comparison_long.csv`, written by `python -m src.plotting` / `analyze_runs.sh`:
  - Headline tables with **seen off | seen on | heldout off | heldout on** side by side.
  - Paired differences of `cbf_adaptive` (and `_pref`) against `rl`, `cbf`, `cbf_fixed` and both mix controls; `*` marks differences whose CI excludes 0.
  - Per-category tables.
- Figures add timeout-rate panels; the per-run evaluation figure adds timeout and SPL.

## Not verified here
Python packages could not be installed in the environment where these changes were made, so there was no
torch or gymnasium. The environment, normalizer, curriculum, statistics, training loop (with a stand-in
agent), evaluation, plotting, report and protocol code were all run and tested. The PPO update in
`src/agent.py` (KL early stop, LR annealing, checkpoint format) was checked by reading only. Do one short
run first, e.g. `python train.py --total_steps 50000 --out runs/smoke`.

## Q: the `1(active)` term in the CBF-RL paper's rewards
In Table II of CBF-RL (Yang et al.), `r_progress`, `r_alive` and `r_cbf` are multiplied by `1(active)`.
The paper's text doesn't define it in the parts I could read. The natural reading is "this agent's episode
is still running": the paper trains batched environments, and agents that already reached the goal or
collided keep stepping until reset, so their progress, alive and CBF rewards must be masked. Here each
episode terminates on goal or collision and resets immediately, so every reward comes from an active
episode and the indicator is always 1. Nothing is missing from `task_reward`.

The real differences from that table:
- **Timeout penalty.** The paper uses `r_timeout = −10` and this code had none. It is now available as `--timeout_penalty` (default 0, because the time limit is not observed and truncation is bootstrapped).
- **No wall-collision penalty.** The robot is clipped at the world boundary instead.
- **Opposite alive term.** The paper lists `+0.01 · 1(active)`; this code uses `−0.01` per step.
- **Different weights.** The paper uses progress 20 (normalized by `v_max Δt`) and CBF reward weight 100, against 10 (unnormalized) and 0.5 here.
