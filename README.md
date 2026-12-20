# Adaptive CBF navigation

Does a curriculum guided by navigation performance and CBF feedback improve held-out safe success over uniform sampling? This experiment compares three PPO training methods in the same 2D environment. It follows the safety metrics and sampling rule in [the proposal](CS138_Project_Proposal_Jiyeon_Siddharth.pdf), sections 3.3–3.4, with an added timeout-aware stage controller.

## Run the experiment

From the repository root, install the dependencies and run the tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash smoke_test.sh
```

The smoke test runs the unit suite, trains all three methods briefly in a temporary directory and evaluates the last checkpoint. It is too short to assess progression.

### Full Slurm study

Check the cluster partition and GPU directives in [the job array](run_parallel_experiments.sbatch). Submit from the repository root.

```bash
mkdir -p logs
sbatch run_parallel_experiments.sbatch
```

The 30 jobs cover seeds 0–9. Task ID is three times the seed plus method index. Each job uses 256 environments and 32 rollout steps. The requested 2,000,000-step budget yields 244 whole PPO updates, or 1,998,848 steps. Checkpoints evaluate ten episodes per reference category every 20 updates and after the final update. Final evaluations use 200 episodes per category and filter state. Use a new `RUN_TAG` for repeat studies to avoid overwriting runs.

After all jobs finish, run [analyze_runs.sh](analyze_runs.sh) from the project root. It reuses saved evaluation CSVs, renders per-run tables and trajectories, and generates paired comparisons for all three methods with the filter on and off.

```bash
bash analyze_runs.sh runs/parallel/project_staged/dim2
```

For just the aggregate reports and plots from saved CSVs, append `--skip-eval --skip-visualization`. The equivalent Python command is `python -m src.analyze_results --presets project_staged`. Use `--force-eval` on the shell script only when you intend to replace the saved evaluation CSVs.

### Reproduce the included one-seed CPU check

The saved check uses a shorter budget and fewer evaluation episodes. This command writes to a separate directory. The Slurm variables supply the task IDs and working directory when using the same script locally.

```bash
export SLURM_SUBMIT_DIR="$PWD" SLURM_CPUS_PER_TASK=1 SLURM_JOB_ID=local
export DEVICE=cpu RUN_TAG=_staged_local TOTAL_STEPS=1048576
export EVAL_EVERY=16 EVAL_EPISODES=3 FINAL_EVAL_EPISODES=10
for id in 0 1 2; do
  SLURM_ARRAY_TASK_ID=$id bash run_parallel_experiments.sbatch || break
done
bash analyze_runs.sh runs/parallel/project_staged_local/dim2 --episodes 10
```

## What changes between methods

All three use `--staged_pool`, the project reward preset, CBF filtering, policy memory, a 0.5 imitation coefficient and a 50% structured layout probability. The reward and imitation weights stay fixed. The sampler draws a bin and then a continuous level uniformly inside it. Obstacle count, radius bounds and noise vary jointly from 2 obstacles, radii 0.4–0.8 and zero noise to 9 obstacles, radii 0.8–1.4 and noise 0.30. Obstacle count is rounded. Each tier covers three of nine equal-width bins. Layouts are randomized at each reset.

| Index | Directory | Sampling |
|---|---|---|
| 0 | `cbf` | Uniform across all nine bins throughout training |
| 1 | `cbf_fixed` | Five stages of equal training duration, uniform within each tier |
| 2 | `cbf_adaptive` | Five stages driven by training outcomes, CBF-weighted sampling within each tier |

| Stage | Easy | Medium | Hard |
|---|---:|---:|---:|
| 0 | 100% | 0% | 0% |
| 1 | 70% | 30% | 0% |
| 2 | 40% | 45% | 15% |
| 3 | 20% | 40% | 40% |
| 4 | 15% | 30% | 55% |

These are probabilities for new episodes. Long episodes can account for more PPO steps. Both stage schedules start with varied easy tasks. The fixed schedule isolates the benefit of ordering tasks. The adaptive comparison also changes the within-tier weights.

### Adaptive rule

At each update the controller checks for 64 fresh completed episodes started during the current stage visit. It reviews the latest 64 and clears the review buffer. Episodes started before a stage change still count toward exposure and per-bin safety estimates. Held-out evaluations never drive the sampler.

Competence is 0.5 × safe success + 0.3 × goal rate + 0.2 × mean progress. Progress is one minus final distance divided by initial distance, clipped to [0, 1]. The following thresholds are experimental defaults.

| Signal | Advance when all hold | Retreat when any holds |
|---|---:|---:|
| Competence | ≥ 0.75 | < 0.50 |
| Safe success | ≥ 65% | < 40% |
| Timeout rate | ≤ 20% | > 40% |
| Raw-action CBF violation rate | ≤ 20% | > 35% |
| Mean squared filter intervention | ≤ 0.05 | > 0.10 |

Two consecutive qualifying reviews move the sampler one stage. An intermediate review resets the streak. The sampler can remain at any stage if the conditions do not hold.

Within each tier, violation rate, violation magnitude and squared intervention are averaged over steps in each bin's recent episodes. Each metric is scaled by the largest sibling-bin value, then the three scaled metrics are averaged. Adaptive sampling mixes 80% softmax of this score with 20% uniform exploration within that tier. Until all three bins have at least five observations, they share the tier mass equally. Configurable options include `--stage_window`, `--stage_exploration` and `--softmax_beta`.

## Read the results

The primary comparison is adaptive versus uniform on **filter-on held-out safe success**. Use the fixed schedule to assess how much a predetermined progression achieves. Filter-off evaluation measures behavior without runtime corrections. The reference suite uses five named categories and three held-out categories. The continuous training generator shares parameters with the reference suite.

- `runs/parallel/project_staged/dim2/<method>/seed<N>/` contains the model, training losses, per-update sampling data in `curriculum.csv`, periodic evaluations in `metrics.csv` and both final filter states in `final_evaluation.csv`.
- `results/parallel/project_staged/dim2/filter_on/` and `filter_off/` contain `findings.md`, `paired.csv`, learning curves and `curriculum_behavior.png`. The latter compares requested probabilities with realized PPO step shares.
- AUC is the step-weighted average safe success from the first to last checkpoint. Final safe success uses the separate final evaluation. Changes are challenger minus reference with paired 95% t intervals over seeds. A single seed has no confidence interval.

The [included CPU check](results/parallel/project_staged_check/dim2/filter_on/findings.md) verifies the training and analysis pipeline. It is a single seed. Earlier `project_validation` and `project_memory_pool` results used different samplers and should be analyzed separately.

## Code map

| Location | Purpose |
|---|---|
| [src/curricula/staged.py](src/curricula/staged.py) | Task sampling, competence, promotion, rollback and CBF scores |
| [src/train_parallel.py](src/train_parallel.py), [src/training_common.py](src/training_common.py) | PPO experiment, shared CLI options and evaluation helpers |
| [src/curricula/continuous_curriculum.py](src/curricula/continuous_curriculum.py) | Difficulty anchors and interpolation shared by the staged sampler and earlier experiments |
| [src/env.py](src/env.py), [src/cbf.py](src/cbf.py) | Single-environment evaluation and safety filter |
| [src/vector_env.py](src/vector_env.py), [src/layouts.py](src/layouts.py) | Parallel navigation and layout generation |
| [src/agent.py](src/agent.py), [src/config.py](src/config.py) | Policy and training configuration |
| [src/evaluate.py](src/evaluate.py), [src/analyze_results.py](src/analyze_results.py), [src/plotting.py](src/plotting.py) | Evaluation, paired comparisons and figures |
| [src/visualization/](src/visualization/), [src/paths.py](src/paths.py) | Trajectory figures and mirrored results paths used by the shell script |
| [tests](tests) | Unit tests, including stage rules and filter selection |
| [archive](archive) | Earlier notes, analysis scripts and other Slurm experiments. Invoke archived scripts from the repository root. |

### Optional and historical modules

The final study uses `src.train_parallel --staged_pool`. Earlier samplers remain in `src/curricula/curriculum.py` and `src/curricula/progress.py`. The optional sweeps and diagnostic utilities live in [src/diagnostics/](src/diagnostics/). The standalone serial trainer, earlier two-stage protocol and reporting tools live in [src/legacy/](src/legacy/). Their module paths changed, for example `python -m src.legacy.train --help` and `python -m src.diagnostics.sweep --help`. For standalone policy figures use `python -m src.visualization.visualize_policy --help`. The archived scripts use these paths. Earlier markdown notes reflect the layout at the time of each experiment.
