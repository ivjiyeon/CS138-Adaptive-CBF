# Adaptive CBF navigation

Use **project** for the main training study and **paper** for sensitivity to the environment and rewards. Both names refer to local presets. Their reward weights, imitation loss, wall constraints and start/goal distributions differ. The paper preset is not a published score.

## Earlier discrete-control experiments (historical)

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
python -m src.analyze_results --presets project_memory_pool --filter on
```

See results/parallel/{project,paper}/dim2. Start with learning_curve_heldout.png, paired.csv and rate_figures.png. The latter uses fresh filter-off evaluations at ten difficulty midpoints, 32 shared random layouts per point per preset, seed 789321. The same layout bank is reused across policy seeds. Sweep success rose from 73.03% to 76.69% for project and 51.91% to 59.22% for paper. This tests the interpolated training distribution and cannot establish held-out generalization. Category rates remain separate in category_rates.png. The heatmap shows logged sampling probabilities relative to uniform at checkpoints. The old uniform categorical baseline has no continuous bins. Use --methods to select other saved methods. The report includes secondary Welch tests. Use paired.csv for seed-matched inference.

## Filter-on learning progress and filter-off ablation

The parallel job array runs three methods with ten paired seeds each. The default tag is `project_progress`, separate from the original `project_memory_pool` runs. Each method trains with the CBF filter, previous executed velocity and the same generator. Obstacle count, radius range and noise use independent continuous draws between the original anchors. Count is rounded. The original scalar generator remains available in `src.continuous_curriculum` for historical sweeps.

| Method | Sampling rule | Evaluation |
|---|---|---|
| cbf | Uniform across each of ten bins per axis | Both studies |
| cbf_learnability | Filtered safe success progress and forgetting on training episodes | Main filter-on comparison and filter-off control |
| cbf_progress | Unfiltered progress, paired filter dependence and forgetting on a fixed training probe bank | Filter-off ablation |

The base layout mixture is 50% random and 50% structured, split equally among feasible families. Traps require five obstacles. Layout scores are conditional on obstacle count bin. Adaptive methods start with 15% uniform warm-up. Each axis and conditional layout draw retains 50% of the base distribution, increasing to 60% for the final quarter. These are marginal floors. The joint task distribution can change more.

The main sampler compares two equal halves of up to 200 recent outcomes per cell, starting at 20 samples. The difference in success counts is divided by half-window size plus ten to damp early noise. The ablation compares unfiltered success with a moving average of previous probe results and caps positive filter dependence at 0.2. Probes use 24 examples per bin per axis, reused across axes. Scores combine normalized progress (0.5), forgetting (0.2) and, for the ablation, dependence (0.3). A 0.02 offset keeps zero-score distributions defined. No evaluation outcomes enter the continuous sampler.

```bash
mkdir -p logs
sbatch run_parallel_experiments.sbatch
# After all tasks finish
python -m src.analyze_results --presets project_progress
```

The primary learning metric is held-out safe success AUC, normalized by the interval between the first and last checkpoints. Also inspect final held-out safe success, collision and timeout rates. The analysis writes separate `filter_on` and `filter_off` directories under `results/parallel/project_progress/dim2`. In `paired.csv` the difference is challenger minus reference with paired 95% t intervals over seeds. A positive lower bound on AUC supports faster learning. Treat other comparisons as exploratory. Check seed counts before interpreting results. The ablation consumes additional probe interactions, recorded in `probe_steps` separately from the PPO budget. Counts include padded vector steps after individual probe episodes finish.

New parallel metrics use unprefixed filter-on columns and `off_` columns. The `filter_on` marker distinguishes them from old filter-off-only histories. Legacy filter-on analysis uses saved final evaluations only. The optional `python -m src.sweep runs/parallel/project_progress/dim2 --methods cbf cbf_learnability cbf_progress` command evaluates the original diagonal difficulty sweep in both filter states. Run it before analysis to include those plots.
