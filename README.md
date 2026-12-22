# Adaptive curricula for safety-filtered robot navigation

This CS 138 project compares uniform sampling, fixed scheduling and adaptive sampling for PPO with a control barrier function (CBF) filter. All three methods use the same continuous 2D navigation generator, previous executed velocity as policy memory, and the same training budget. The primary outcome is held-out safe success with the filter enabled.

## Setup

Run from the repository root with Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash smoke_test.sh
```

The smoke test runs the unit tests and short CPU jobs in a temporary folder.

## Train and evaluate

Check the GPU partition and constraints in [the Slurm script](run_parallel_experiments.sbatch) for your cluster. Submit once to run three methods with ten matched seeds each.

```bash
mkdir -p logs
sbatch run_parallel_experiments.sbatch
```

The array uses job indices 0–29. Job index divided by three gives the seed (rounded down). The remainder selects the method in the order below. Each job trains for 244 PPO updates of 8,192 transitions and saves a final evaluation with 200 episodes per category for each filter state. Resubmitting an index replaces that run.

| Run directory | Episode sampler |
|---|---|
| `cbf` | Uniform over nine equal difficulty bins |
| `cbf_fixed` | Five scheduled mixtures with equal time per stage and uniform selection within tiers |
| `cbf_adaptive` | Five mixtures with probe-based transitions and CBF-weighted selection within tiers |

Difficulty interpolates obstacle count, radius range and velocity noise. Half of training layouts are structured. Random training layouts use a one-bend feasibility check. The independent stage probes use the same training distribution. Every 100,000 steps, each method evaluates 32 complete episodes per difficulty tier. Only adaptive sampling uses these outcomes to change stages. The [controller](src/curricula/staged.py) pools two eligible reviews and checks safety at each review.

Checkpoint and final evaluations use shared layout seeds across methods. They require a geometric route with clearance and allow multi-turn paths. This check may exclude some feasible paths and does not guarantee success under noise.

## Analyze

After all 30 jobs finish, run

```bash
bash analyze_runs.sh
```

The script checks the seed sets and reads saved CSVs. It writes means, standard deviations, paired confidence intervals, figures and stage diagnostics. Use `--filter on` to generate only the primary comparison.

| Path | Contents |
|---|---|
| `runs/dim2/<method>/seed<N>/` | Checkpoint, metrics, curriculum, optimization logs and final evaluation |
| `runs/dim2/results/filter_on/` | Primary comparisons, including `learning_curve_comparison.png` (learning curves and paired AUC/final-success differences) and `evaluation_metrics.png` (all headline metrics in the evaluation section) |
| `runs/dim2/results/filter_off/` | Secondary evaluation without the safety filter |
| `runs/dim2/results/` | stage_summary.csv and stage_reviews.csv |

### Final policy examples

Figure 3 in the report uses `runs/dim2/results/filter_on/training_diagnostics.png` directly. The three panels show actor loss, critic MSE and mean reward per step. Both filter folders use the same training logs. The dotted line assumes 256 environments and a 1,000-step episode limit.

Analysis also writes `actor_critic_losses.png` and a matched trajectory grid with a CSV of outcomes under each filter state. The default uses seed 0 checkpoints, five difficulty midpoints and layout seeds 10000–10004. Each column uses the same layout and noise seed across methods. The examples are separate from the benchmark statistics. To change the number of columns, use `bash analyze_runs.sh --policy-columns 7`. Use `--policy-seed` and `--layout-seed` to change seeds, or `--policy-columns 0` to skip replay. Missing checkpoints leave CSV-based analysis available.

## Report and presentation

The [seven-page paper](report/main_final.pdf) and [LaTeX source](report/main_final.tex) report the 30 runs in `runs/dim2/` with route-certified evaluation. The [five-minute PowerPoint](report/presentation.pptx) includes timed speaker notes. A [PDF copy](report/presentation.pdf) is also available.

To regenerate the paper figures and print the paired differences, run the commands below from the repository root. The statistics in the text and slides are specific to this run set.

```bash
python report/figures.py
cd report
pdflatex main_final.tex
bibtex main_final
pdflatex main_final.tex
pdflatex main_final.tex
```
