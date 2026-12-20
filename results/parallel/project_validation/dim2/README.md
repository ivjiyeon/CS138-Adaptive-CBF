# Matched CPU validation

All 30 runs used the project preset, seeds 0–9, 256 environments, 32 steps per rollout and 80 PPO updates (655,360 steps). Evaluation used four episodes per category every 16 updates and 20 per category for final results. The same layout seeds were used across methods. The full Slurm defaults use a longer budget and more evaluation episodes. The two-seed pilot at this budget is included in the ten seeds.

## Filter on

[Paired results](filter_on/findings.md) · [Held-out learning curves](filter_on/learning_curve_heldout.png) · [Individual seed differences](filter_on/paired_effects.png)

Learnability's held-out AUC exceeded uniform by 1.56 percentage points, with a 95% paired interval from −2.16 to +5.28. Its final safe success was 1.50 points lower. These runs do not establish superiority. Timeouts increased from 53.00% to 60.17% while collisions fell from 2.67% to 1.67%. Inspect stalled trajectories and progress toward the goal before increasing the weight of challenging layouts. This comparison does not establish what caused the timeout increase.

## Filter off

[Paired results](filter_off/findings.md) · [Held-out learning curves](filter_off/learning_curve_heldout.png) · [Individual seed differences](filter_off/paired_effects.png)

The CBF-aware arm gained 0.50 points in final safe success over plain learnability and lost 1.25 points in AUC. Both paired intervals include zero. The extra probes cost 1,920,000 vector steps per seed, including padding. The comparison matches PPO steps only. The ablation changes the feedback source and adds filter dependence together, so it cannot isolate the effect of the dependence term alone.

## Reproduction

Set these variables before submitting the job array on a Slurm host. Use a fresh tag to preserve these runs.

```bash
export RUN_TAG=_validation_replica DEVICE=cpu TOTAL_STEPS=655360 EVAL_EVERY=16 EVAL_EPISODES=4 FINAL_EVAL_EPISODES=20
sbatch --cpus-per-task=1 run_parallel_experiments.sbatch
```

Rebuild the saved comparison from the repository root with `python -m src.analyze_results --presets project_validation`.
