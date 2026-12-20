# Adaptive CBF navigation

Use **project** for the main training study and **paper** for sensitivity to the environment and rewards. Both names refer to local presets. Their reward weights, imitation loss, wall constraints and start/goal distributions differ. The paper preset is not a published score.

## What the saved experiments show

Filter off, 10 paired seeds, 3 held-out categories, 200 final episodes per category per seed. Values are percentages. Changes are learnability minus uniform in percentage points. Intervals are paired 95% t intervals across seeds, conditional on the evaluation layouts.

| Preset | Final safe success | Change and interval | Collision | Mean safe success over 12 training checkpoints |
|---|---|---|---|---|
| project | 43.27 → 44.33 | +1.07 [−3.01, +5.14] | 3.45 → 5.27 | 30.67 → 31.83 |
| paper | 40.18 → 40.75 | +0.57 [−7.14, +8.27] | 1.43 → 1.07 | 44.47 → 39.86 |

Neither final gain is conclusive. Project timeouts fell from 48.70% to 44.38% alongside more collisions. Paper had fewer collisions but more timeouts. The checkpoint mean change was +1.17 points [−1.13, +3.46] for project and −4.61 [−9.18, −0.04] for paper. These are exploratory comparisons across multiple metrics. The evidence does not establish faster learning. The original uniform control sampled five categories while learnability interpolated obstacle count, radius and noise. This confounds the task distribution with adaptation.

**Around 200k steps** both project policies show a temporary shift in PPO updates. From 188,416 to 262,144 steps, adaptive task reward rose from 0.044 to 0.246 per step and value loss rose from 1.75 to 3.77. Uniform value loss rose from 2.03 to 4.09. Adaptive clip fraction peaked locally around 8% at 213k. A changing return distribution can temporarily outpace the critic. The logs show no scheduled curriculum switch or learning rate jump, and do not identify a unique cause. Periodic evaluation is spaced 163,840 steps apart. Use early_updates.png for the unsmoothed training data.

## Reproduce the analysis

Run at the project root with Python 3.12. All Python application code is under src. The old commands and additional methods are preserved in LEGACY_README.md and src/legacy_analysis.py.

```bash
python -m pip install -r requirements.txt
python -m unittest discover tests
python -m src.analyze_results
```

See results/parallel/{project,paper}/dim2. Start with learning_curve_heldout.png, paired.csv and rate_figures.png. The latter uses fresh filter-off evaluations at ten difficulty midpoints, 32 shared random layouts per point per preset, seed 789321. The same layout bank is reused across policy seeds. Sweep success rose from 73.03% to 76.69% for project and 51.91% to 59.22% for paper. This tests the interpolated training distribution and cannot establish held-out generalization. Category rates remain separate in category_rates.png. The heatmap shows logged sampling probabilities relative to uniform at checkpoints. The old uniform categorical baseline has no continuous bins. Use --methods to select other saved methods. The report includes secondary Welch tests. Use paired.csv for seed-matched inference.

## New controlled experiment

The parallel SLURM script defaults to project_memory_pool, 10 seeds per method. Adjust cluster directives if needed. After the jobs finish, run the last two commands.

```bash
mkdir -p logs
sbatch run_parallel_experiments.sbatch
python -m src.sweep runs/parallel/project_memory_pool/dim2
python -m src.analyze_results --presets project_memory_pool
```

Both arms use --matched_pool --policy_memory --structured_fraction 0.5. Uniform samples the identical continuous generator with equal bin probabilities. Learnability uses estimated success p and weights proportional to p(1−p) with 20% uniform exploration. Both receive the previous executed velocity divided by max speed, zero on reset. Old checkpoints retain their original observation dimensions.

Half of episode starts in expectation use offset gates, detours or concave traps (traps require at least five obstacles). The other half use random layouts with a clear route through at most one waypoint. This conservative check can reject solvable layouts. Structured tasks protect a reference route and use fixed geometry for the trap core. Geometric clearance does not guarantee success under noise. Evaluation retains the original fixed suites. Difficulty is a generator parameter, not a measured difficulty ranking.

To isolate contributions, repeat with distinct RUN_TAG values and EXTRA_FLAGS set to --matched_pool alone, then add just --policy_memory or just --structured_fraction 0.5. Keep evaluation seeds, budgets and presets fixed. Use the held-out checkpoint mean as the primary training metric and report collision and timeout rates alongside final safe success. The new code has undergone short CPU runs only. All packaged performance results use the original policies.
