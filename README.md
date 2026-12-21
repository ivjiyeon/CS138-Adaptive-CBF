# Adaptive CBF navigation

Does a curriculum guided by navigation performance and CBF feedback improve held-out safe success over uniform sampling? This experiment compares three PPO training methods in the same 2D environment. It follows the safety metrics and sampling rule in [the proposal](CS138_Project_Proposal_Jiyeon_Siddharth.pdf), sections 3.3–3.4, with an added timeout-aware stage controller.

## Versions and current study

| Version | Pools | Main change |
|---|---:|---|
| V1 | 3 | Review recent training completions |
| V2 | 3 | Run independent probes to termination or timeout |
| V3 | 3 | Start adaptive sampling at 70/20/10 |
| V4 | 3 | Increase softmax coefficient to 3 and history to 128 |
| V5 | 3 | Pool two reviews and set tier-specific timeout limits |
| V6 | 8 × 3 | Target skill-specific weaknesses with balanced probes |

The [research paper](report/main_final.pdf) reports V5. V6 uses [eight skills](src/curricula/skills.py) at easy, medium and hard levels. Four families vary clutter, density, obstacle size or disturbance. Four generate gates, detours, alternating barriers and traps. The skill determines layout type, overriding the legacy structured fraction.

- Uniform samples the 24 cells equally. Fixed and adaptive use the same five mixtures from the V5 adaptive schedule. Fixed advances every fifth of training and weights skills equally. Adaptive keeps V5 promotion and rollback rules.
- Each review uses four complete episodes per cell by default (96 total). Set probe episodes per tier to a multiple of eight. Within each tier, adaptive sampling scores the last two reviews using 50% competence deficit, 25% timeout rate and 25% CBF risk. Competence below 35% or timeouts above 65% shift 60% of that score to the same skill one level easier. Softmax and 20% uniform exploration determine skill probabilities. This uses training probes only.
- V6 training and evaluation require a clearance-safe polyline in 2D. A grid search checks multiple turns when the one-bend test fails. The check is sufficient and can miss feasible routes. It does not guarantee success under noise. All new study arms use identical evaluation seeds and certification, including the V5 reference through `--certify_eval_routes`. Keep historical V5 scores separate.
- Aggregate analysis writes skill_per_seed.csv and skill_averages.csv under the dimension directory. Compare the last pooled probe outcomes and final sampling probabilities to the fraction of PPO steps spent on each cell. These are training diagnostics.

After setup, submit the V6 comparison explicitly. The unqualified job script still defaults to V4. Jobs 0–29 cover uniform, fixed and adaptive V6. Optionally extend the array to 0–39 to train the V5 adaptive reference. Staged comparisons default to the three main methods even when V5 is present. Add `--include-v5` to the analysis command for the four-method comparison. Run analysis after the selected jobs finish.

```bash
STAGE_VARIANT=v6 sbatch --array=0-29 run_parallel_experiments.sbatch
bash analyze_runs.sh runs/parallel/project_v6_staged/dim2 --aggregate-only
```

To rebuild the paper from the V5 logs with a TeX installation, run

```bash
python report/figures.py
cd report
pdflatex main_final.tex
bibtex main_final
pdflatex main_final.tex
pdflatex main_final.tex
```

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

### Compare ten seeds across all three methods

After the 30 jobs finish, run the following command from the project root.

```bash
bash analyze_runs.sh runs/parallel/project_v4_staged/dim2 --aggregate-only
```

This reads `metrics.csv` and `final_evaluation.csv` for seed0 through seed9 in each of `cbf`, `cbf_fixed` and `cbf_adaptive`. It skips model loading and per-seed figures. Missing or unexpected seed folders and missing CSVs are reported before aggregation. Each seed contributes equally after averaging its evaluation categories. Checkpoint schedules and evaluation categories must match.

Open [the results folder](results/parallel/) and select `project_v4_staged/dim2/filter_on/` for the main comparison or `filter_off/` for the secondary analysis.

| File | Contents |
|---|---|
| `method_comparison.png` | Side-by-side final safe success and held-out learning AUC with standard deviations |
| `method_averages.csv` | One row per method with seed count, means and standard deviations |
| `learning_curve_averages.csv` | Reference and held-out safe success by training step and method |
| `learning_curve_heldout.png` | Mean learning curves with one standard deviation shaded |
| `findings.md`, `paired.csv` | Method averages and pairwise differences with paired 95% intervals |

For per-seed evaluation and trajectory figures as well, omit `--aggregate-only`. The script reuses saved evaluation CSVs unless you pass `--force-eval`. The Python equivalent for aggregate analysis is `python -m src.analyze_results --presets project_v4_staged`. Preset names ending in `_staged` require ten seeds by default. For an intentional smaller check use a separate preset or pass `--expected-seeds N` to Python.

### Reproduce the included one-seed CPU check

The saved check uses a shorter budget and fewer evaluation episodes. This command writes to a separate directory. The Slurm variables supply the task IDs and working directory when using the same script locally.

```bash
export SLURM_SUBMIT_DIR="$PWD" SLURM_CPUS_PER_TASK=1 SLURM_JOB_ID=local
export DEVICE=cpu STAGE_VARIANT=v1 RUN_TAG=_staged_local TOTAL_STEPS=1048576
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

### Curriculum variants

The default job array uses V4. Set `STAGE_VARIANT=v2 sbatch run_parallel_experiments.sbatch` or use `v3` for ablations. Each array writes its own `project_vN_staged` folder. The earlier `project_staged` results remain separate. Keep the same paired seeds, reward settings, policy memory and PPO budget across experiments.

| Variant | Adaptive promotion data | Initial easy / medium / hard | Softmax coefficient | History per bin |
|---|---|---|---:|---:|
| V1 (historical) | Recent training completions, mixed tiers | 100 / 0 / 0 | 1 | 64 |
| V2 | Complete reviews by tier | 100 / 0 / 0 | 1 | 64 |
| V3 | V2 plus early exploration | 70 / 20 / 10 | 1 | 64 |
| V4 | V3 plus stronger CBF weighting and longer history | 70 / 20 / 10 | 3 | 128 |
| V5 (opt-in) | V4 with two-review pooling and tier-specific timeout limits | 70 / 20 / 10 | 3 | 128 |

| Stage | Fixed and adaptive V1–V2 (%) | Adaptive V3–V5 (%) | Tier reviewed for advancement |
|---|---|---|---|
| 0 | 100 / 0 / 0 | 70 / 20 / 10 | Easy |
| 1 | 70 / 30 / 0 | 50 / 35 / 15 | Medium |
| 2 | 40 / 45 / 15 | 30 / 45 / 25 | Hard |
| 3 | 20 / 40 / 40 | 20 / 35 / 45 | Hard |
| 4 | 15 / 30 / 55 | 15 / 30 / 55 | Hard for retention |

Probabilities apply to new episodes. Longer tasks can consume a larger fraction of PPO steps. V3 through V5 expose the policy to harder tasks early while keeping advancement tied to the current target tier.

### Timeout-aware reviews (V2–V5)

At the first PPO update boundary after each 100,000-step interval, all three methods evaluate the current deterministic policy on fresh, matched training-distribution layouts, with 32 episodes per tier. The CBF and previous executed velocity settings match training. These episodes are separate from PPO and held-out evaluations. The review waits for **every original episode** to succeed, collide or time out. Each slot contributes only its first terminal outcome. This prevents quick successes from hiding episodes still running at the 1,000-step limit. Only adaptive uses the results to change stages.

Use `--stage_review_steps` and `--stage_probe_episodes` to change the interval and batch size. The standard budget includes 19 reviews, with up to 1,824,000 additional simulator steps per run including padding. The curves count PPO steps only. `probe_episode_steps` excludes padding and `probe_steps` includes it.

Competence is 0.5 × safe success + 0.3 × goal rate + 0.2 × mean progress. Progress is one minus final distance divided by initial distance, clipped to [0, 1]. The following thresholds apply to V2 through V4. V5 changes how promotion is evaluated as described below.

| Signal | Advance when all hold | Retreat when any holds |
|---|---:|---:|
| Competence | ≥ 0.75 | < 0.50 |
| Safe success | ≥ 65% | < 40% |
| Timeout rate | ≤ 20% | > 40% |
| Raw-action CBF violation rate | ≤ 20% | > 35% |
| Mean squared filter intervention | ≤ 0.05 | > 0.10 |

In V2 through V4, two consecutive qualifying reviews move the sampler one stage. An intermediate review resets the streak. Safe success below 40% or timeout above 40% on any earlier tier also counts toward retreat. The sampler can remain at any stage if the conditions do not hold.

Within each tier, violation rate, violation magnitude and squared intervention are averaged over steps in each bin's recent episodes. Each metric is scaled by the largest sibling-bin value, then the three scaled metrics are averaged. Adaptive sampling mixes 80% softmax of this score with 20% uniform exploration within that tier. Until all three bins have at least five observations, they share the tier mass equally. Configurable options include `--stage_window`, `--stage_exploration` and `--softmax_beta`.

### Calibrate progression with training probes

The optional V5 controller pools two consecutive complete, equal-size reviews within the same stage. At 32 episodes per review that gives 64 observations of the target tier. The easy timeout limit stays at 20% (at most 12 of 64), while medium and hard use 25% (at most 16 of 64). Pooled competence must reach 0.75 and pooled safe success must reach 65%. Each review must still pass the original CBF violation and intervention thresholds. A failed safety check, severe regression, or stage change clears the window. The two-review rollback rule is unchanged. In V5 a positive stage streak counts eligible reviews in the window. A full window can still miss a performance cutoff.

```bash
STAGE_VARIANT=v5 sbatch run_parallel_experiments.sbatch
# After the jobs finish
python -m src.diagnostics.calibrate_stages runs/parallel/project_v5_staged/dim2
bash analyze_runs.sh runs/parallel/project_v5_staged/dim2 --aggregate-only
```

The diagnostic only reads adaptive `curriculum.csv` files. It writes `progression.csv` and `v4_threshold_checks.csv` under `results/calibration/`, overridable with `--output`. The latter applies the original individual V4 limits to each review for comparison. Several checks may fail together. Calibrate with separate training seeds, then freeze the settings before evaluating generalization. Reaching stage 4 alone does not establish better learning.

## Read the results

The primary comparison is adaptive versus uniform on **filter-on held-out safe success**. Use the fixed schedule to assess how much a predetermined progression achieves. Filter-off evaluation measures behavior without runtime corrections. The reference suite uses five named categories and three held-out categories. The continuous training generator shares parameters with the reference suite.

- `runs/parallel/project_v4_staged/dim2/<method>/seed<N>/` contains the model, training losses, per-update sampling data in `curriculum.csv`, periodic evaluations in `metrics.csv` and both final filter states in `final_evaluation.csv`.
- `results/parallel/project_v4_staged/dim2/filter_on/` and `filter_off/` contain `findings.md`, `paired.csv`, learning curves and `curriculum_behavior.png`. The latter compares requested probabilities with realized PPO step shares.
- AUC is the step-weighted average safe success from the first to last checkpoint. Final safe success uses the separate final evaluation. Changes are challenger minus reference with paired 95% t intervals over seeds. A single seed has no confidence interval.

The dimension-level `stage_reviews.csv` records one row per review. Compare `review_stage` (stage evaluated) and `stage` (stage after updating) for adaptive runs. Tier IDs 0, 1 and 2 mean easy, medium and hard. `stage_summary.csv` gives stage durations, promotions, rollbacks, probe cost and first checkpoint at or above 40% held-out safe success per seed. A blank crossing means the threshold was never reached. Uniform uses stage −1 throughout.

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
