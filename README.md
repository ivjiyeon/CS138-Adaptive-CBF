# Adaptive CBF Navigation

This project trains PPO agents to navigate a point robot through spherical obstacles in 2D or 3D. It compares plain reinforcement learning with control-barrier-function (CBF) filtering and an adaptive curriculum that focuses training on difficult environment categories.

> **Read `CHANGES.md` first.** It lists the bugs found by analysing the first set of results (observation-normalizer
> artifact, path-efficiency > 1, outcome-mix-confounded violation rate, adaptive-curriculum collapse, ...), how
> they were fixed, and what has not been re-validated. Old `runs/` are not comparable with new code; retrain.
> `python analyze_results.py --project_root . --output_dir results_analysis` makes the cross-method tables,
> failure-mode figure and bootstrap significance tests. `python -m unittest discover tests` runs the regression tests.

The environment, safety filter, curriculum, PPO agent, plotting, and experiment utilities are implemented as separate Python modules. Library code lives in `src/`; the root folder holds the command-line entry points.

`src/` (library code)

- `src/env.py`: Gymnasium point-navigation environment
- `src/cbf.py`: CBF constraints and minimum-deviation safety filter
- `src/curriculum.py`: uniform, fixed-stage, and adaptive category sampling
- `src/agent.py`: compact PPO implementation
- `src/config.py`: environment, category, and reward settings
- `src/paths.py`: `runs/` -> `results/` folder mirroring and run discovery
- `src/plotting.py`: all result figures (learning curves, loss plots, generalization, filter gap, per-run evaluation report, protocol comparison)
- `src/visualize_env.py`: draw the environment and category layouts (`python -m src.visualize_env`)
- `src/visualize_policy.py`: trajectories and safety time series of a trained checkpoint (`python -m src.visualize_policy`)

Root folder (entry points)

- `train.py`: training, per-update loss logging, and periodic evaluation
- `evaluate.py`: checkpoint evaluation with the CBF filter on/off; also writes the per-run report figure and LaTeX table
- `run_protocol.py`: the sparse-only -> dense -> curriculum experiment (see below)
- `analyze_runs.sh`: runs all evaluation, visualization, and plotting for a `runs/` folder (see below)
- `run_experiments.sbatch`, `run_protocol.sbatch`: SLURM job arrays

## Requirements

- Python 3
- NumPy
- Gymnasium
- PyTorch
- Matplotlib (figures and visualization)

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Folder layout: `runs/` and `results/` mirror each other

Training jobs write to `runs/`; evaluation, visualization, and plots are written to `results/` using the **same sub-folder structure**:

```text
runs/experiments/dim2/cbf_adaptive/seed0/   model.pt, metrics.csv, train_losses.csv, final_evaluation.csv
results/experiments/dim2/cbf_adaptive/seed0/   eval_*.png/.tex, policy_*_trajectories.png, policy_*_safety_timeseries.png
results/experiments/dim2/                       comparison figures of all methods (learning curves, loss plots, ...)

runs/protocol/dim2/sparse_only/seed0/       (same files)
results/protocol/dim2/sparse_only/seed0/
results/protocol/dim2/                          protocol report, summary CSV, comparison figures
```

- `run_experiments.sbatch` writes to `runs/experiments/dim<D>/<method>/seed<N>/`.
- `run_protocol.sbatch` / `run_protocol.py` write to `runs/protocol/dim<D>/<policy>/seed<N>/`.
- Runs started by hand with `--out runs/<name>` are mirrored the same way (`results/<name>`).
- If you ran `run_experiments.sbatch` before this layout existed, move the old folders: `mkdir -p runs/experiments && mv runs/dim2 runs/experiments/` (and `runs/dim3` if present).

## Quick start

Train plain PPO with uniform category sampling:

```bash
python train.py --safety none --curriculum uniform --out runs/rl
```

Train PPO with CBF filtering and uniform sampling:

```bash
python train.py --safety cbf --curriculum uniform --out runs/cbf
```

Train PPO with CBF filtering and a fixed easy-to-hard curriculum:

```bash
python train.py --safety cbf --curriculum fixed --out runs/cbf_fixed
```

Train PPO with CBF filtering and adaptive category sampling:

```bash
python train.py --safety cbf --curriculum adaptive --out runs/cbf_adaptive
```

The adaptive-safety variant also lets the policy predict a preferred extra clearance:

```bash
python train.py --safety cbf --curriculum adaptive \
  --adaptive_safety --out runs/cbf_adaptive_pref
```

By default, training runs in 2D for 1,000,000 environment steps. Use `--space_dim 3` for 3D spheres:

```bash
python train.py --space_dim 3 --safety cbf --curriculum adaptive \
  --out runs/dim3/cbf_adaptive
```

Run `python train.py --help` to view all training options.

## Curriculum and category options

A **curriculum mode** controls which of the training categories are sampled when a new episode starts. Categories describe the layout of an episode, including its number and size of obstacles and whether dynamics noise is applied.

### Curriculum modes

- `--curriculum uniform`: sample all training categories uniformly. This is the baseline and maintains a fixed mix of easy and difficult environments.
- `--curriculum fixed`: use a hand-designed easy-to-hard schedule. Training begins with `sparse`, then progressively unlocks `medium`, `dense`, `narrow`, and `dense_noisy` according to training progress.
- `--curriculum adaptive`: estimate each category's difficulty from the unfiltered (raw-action) CBF statistics of recent *training* episodes (updated after every PPO update; periodic evaluation is only the fallback for categories with too few episodes). Difficulty = absolute, clipped violation rate / violation magnitude / intervention magnitude, plus a learning-progress term (change of the success-rate EMA). Probabilities are a softmax over these scores, mixed with a hard per-category floor and smoothed over time.
- `--curriculum static`: constant mix given with `--static_probabilities p1 ... pN`; the matched control for an adaptive run.

Adaptive sampling uses:

- `--softmax_beta` (default `1.0`): softmax temperature; higher values concentrate the distribution.
- `--min_category_probability` (default `0.10`): hard floor for every category, so easy categories are never forgotten.
- `--progress_weight` (default `1.0`), `--probability_smoothing` (default `0.5`), `--min_episodes_for_estimate` (default `5`).

Training-safety options: `--safety none|cbf|cbf_reward_only`, `--cbf_reward_weight`, `--filter_imitation_coef` (default `0.5`, pulls the policy toward the filtered action), `--stall_penalty_weight`, `--obstacle_count_scale` (default 1 in 2D, 3 in 3D), `--observation_mask auto|none`.

Held-out categories are never sampled by any curriculum mode. They are reserved for periodic and final evaluation to measure generalization.

### Training categories

The categories defined in `src/config.py` are:

| Category | Obstacles | Radius range | Dynamics noise (`std`) |
|---|---:|---|---:|
| `sparse` | 2 | 0.4-0.8 | 0.00 |
| `medium` | 5 | 0.4-0.9 | 0.00 |
| `dense` | 9 | 0.4-1.0 | 0.00 |
| `narrow` | 7 | 0.8-1.4 | 0.10 |
| `dense_noisy` | 9 | 0.4-1.0 | 0.30 |

The held-out categories are `heldout_dense` (12 obstacles, radius 0.5-1.2, noise 0.20), `heldout_narrow` (10 obstacles, radius 1.0-1.6, noise 0.20), and `heldout_big` (8 obstacles, radius 1.4-2.0, noise 0.10).

## Evaluation

Evaluate a saved checkpoint on every training and held-out category:

```bash
python evaluate.py --checkpoint runs/experiments/dim2/cbf_adaptive/seed0/model.pt --episodes 50 \
    --output_csv runs/experiments/dim2/cbf_adaptive/seed0/final_evaluation.csv
```

Each category is reported twice:

- `filter off`: the raw PPO action is executed
- `filter on`: the CBF-filtered action is executed

Reported metrics include collision rate, goal rate, safe success, CBF violation rate and magnitude, filter intervention magnitude, and path efficiency. Unless `--skip_figures` is given, `evaluate.py` also saves a bar-chart figure and a LaTeX table in the mirrored results folder (here `results/experiments/dim2/cbf_adaptive/seed0/`). With `--reuse_csv`, an existing `--output_csv` is read instead of running the episodes again, so the figure and table can be regenerated in seconds.

## Training outputs

Training writes the following files to `--out`:

- `model.pt`: PPO weights, running observation statistics, and environment configuration
- `metrics.csv`: periodic seen-category and held-out-category metrics (including the evaluation losses) plus curriculum sampling probabilities
- `train_losses.csv`: one row per PPO update (policy loss, value loss, entropy, approximate KL, clip fraction, policy std, mean rewards)

Here *seen* means categories the policy was trained on and *heldout* means categories it never trained on.
Use `--train_categories sparse` (any names from the training categories) to restrict training to a subset.

The evaluation environment uses deterministic seeds and never changes the training environment instance.

## Analyze finished runs (evaluation + visualization + plots)

After the SLURM jobs have finished, `analyze_runs.sh` creates every evaluation figure, trajectory visualization, and comparison plot for a folder of runs. Run it from the project root:

```bash
bash analyze_runs.sh all                                  # every run below runs/
bash analyze_runs.sh runs/protocol/dim2                   # the protocol runs of one dimension
bash analyze_runs.sh runs/experiments                     # all dimensions of the broad experiment
bash analyze_runs.sh runs/experiments/dim2/cbf/seed0      # a single run
```

The argument is `all` or any folder inside `runs/`. Results are written to the mirrored folder inside `results/` (see the folder layout above). For every `model.pt` found it creates:

- `eval_<run>.png` / `eval_<run>.tex`: per-category bar charts (CBF filter off vs. on) and a LaTeX table
- `policy_<run>_trajectories.png`: trajectories of the trained policy with the filter off and on
- `policy_<run>_safety_timeseries.png`: clearance, CBF margin, and filter intervention over time

and, once per `dim<N>` folder:

- below `runs/experiments`: `dim<N>_learning_curves.png`, `dim<N>_training_losses.png`, `dim<N>_evaluation_losses.png`, `dim<N>_heldout_generalization.png`, `dim<N>_curriculum_behavior.png`, `dim<N>_filter_gap.png`, `dim<N>_safety_vs_efficiency.png`, and `dim<N>_summary.csv`
- below `runs/protocol`: the protocol report and comparison figure (see the protocol section) plus the same plots as above

Options:

| Option | Meaning |
|---|---|
| `--episodes N` | evaluation episodes per category (default 50) |
| `--seed N` | layout seed of the trajectory figures (default 0) |
| `--categories "dense heldout_dense"` | categories drawn in the trajectory figure |
| `--force-eval` | run the evaluation episodes again; by default the `final_evaluation.csv` written by the SLURM job is reused and only the figures are redrawn |
| `--skip-eval`, `--skip-visualization`, `--skip-plots` | skip that part |

A failing step is reported and skipped; the script continues with the remaining runs and exits with status 1 at the end if anything failed. Set `PYTHON=/path/to/python` to choose the interpreter.

### Running the individual tools

```bash
python -m src.visualize_env --category dense --seed 0     # raw vs. CBF-filtered go-to-goal robot (results/environment/)
python -m src.visualize_env --all_categories              # layout of every category
python -m src.visualize_policy --checkpoint runs/experiments/dim2/cbf_adaptive/seed0/model.pt \
    --categories dense heldout_dense                      # trained policy: trajectories + safety time series
python -m src.plotting --runs_dir runs/experiments --space_dim 2   # comparison figures of one dim folder
```

`python -m src.plotting` writes learning curves, held-out generalization, curriculum behavior, filter-on/off gap, safety-vs-efficiency, a summary CSV, and two loss figures:

- `training_losses.png`: policy loss, value loss, entropy, policy std, approximate KL, clip fraction, mean task / CBF reward per update.
- `evaluation_losses.png`: evaluation-time critic loss (MSE between the critic's value estimates and the
  discounted returns actually obtained by the unfiltered policy), mean episode return, and mean per-step CBF penalty.

## Protocol: sparse-only -> dense -> curriculum

`run_protocol.py` runs the three-stage experiment:

1. Train a policy only on `sparse` and evaluate it there.
2. Run that same policy on `dense` (and every other category) and record the results.
3. Train a new policy with the **adaptive** curriculum (`--stage3_curriculum adaptive`, default; `fixed` gives the
   hand-designed easy-to-hard schedule), evaluate it on the complex categories, and compare it with the stage-1 policy.

```bash
python run_protocol.py --mode all --seeds 3 --total_steps 1000000     # everything, sequentially
sbatch run_protocol.sbatch                                            # or on the cluster (10 tasks = 2 policies x 5 seeds)
bash analyze_runs.sh runs/protocol/dim2                               # after all tasks finished (report + all figures)
```

Outputs: `runs/protocol/dim2/<sparse_only|curriculum>/seed*/`. In `results/protocol/dim2/`, the Markdown
report `protocol_report.md` (tables for each stage, mean ± std over seeds), `protocol_summary.csv`, and
`protocol_comparison.png` are written. Policy-specific learning-curve and loss figures are written to
`results/protocol/dim2/sparse_only/` and `results/protocol/dim2/curriculum/`. The per-run evaluation and
trajectory figures are in `results/protocol/dim2/<policy>/seed<N>/`.

## Experiment scripts

`run_experiments.sbatch` defines 15 training jobs: five methods across three seeds, written to `runs/experiments/dim<D>/<method>/seed<N>/`. Each job also writes a final evaluation table (`final_evaluation.txt` / `.csv`); figures are created afterwards with `bash analyze_runs.sh runs/experiments/dim2`.

### Protocol vs. broad experiment

The repository provides two different experiment entry points:

- `run_protocol.py` / `run_protocol.sbatch` run a focused transfer-learning experiment. They compare a policy trained only on `sparse` against a new policy trained with the adaptive curriculum. The sparse-only policy is also evaluated on `dense`, `narrow`, noisy, and held-out categories to measure transfer. This uses 2 policies x 5 seeds = 10 runs.
- `run_experiments.sbatch` runs a broader method comparison. It compares 9 configurations across 5 seeds: plain RL, uniform CBF, fixed-curriculum CBF, adaptive-curriculum CBF, adaptive + preferred safety margin, and four controls/ablations (`cbf_static` matched mix, `cbf_filter_only`, `cbf_reward_only`, `cbf_adaptive_noimit`). This uses 9 methods x 5 seeds = 45 runs.

Use `run_protocol.py` to answer the specific question "Does curriculum training transfer better than training only on sparse environments?" Use `run_experiments.sbatch` to compare the overall performance of all implemented safety and curriculum methods.

The protocol runs in three modes:

```bash
python run_protocol.py --mode train --policy sparse_only --seed 0
python run_protocol.py --mode train --policy curriculum --seed 0
python run_protocol.py --mode all --seeds 3 --total_steps 1000000
python run_protocol.py --mode report --seeds 3
```

`--mode train` trains one policy/seed, `--mode all` trains both policies across the requested seeds and generates the report, and `--mode report` aggregates already-finished runs (without `--seeds`, every finished seed folder is used; `analyze_runs.sh` calls this mode for you).

The broad experiment writes to `runs/experiments/` and `results/experiments/`; the protocol writes to `runs/protocol/` and `results/protocol/`.

Note: results in `runs/` that were produced before the reward-scaling fix (`progress_reward_weight`) and the
separate gradient clipping in `src/agent.py` are not comparable with new runs; re-run them.

For 2D:

```bash
mkdir -p logs runs
sbatch run_experiments.sbatch
bash analyze_runs.sh runs/experiments/dim2      # when the jobs have finished
```

For 3D:

```bash
sbatch --export=ALL,SPACE_DIM=3 run_experiments.sbatch
bash analyze_runs.sh runs/experiments/dim3
```

The protocol is submitted the same way with `sbatch run_protocol.sbatch` and analyzed with `bash analyze_runs.sh runs/protocol/dim2`.

The SLURM partition, account, environment modules, and Python virtual environment must be configured for the target cluster before submitting.
