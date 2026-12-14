# Adaptive CBF Navigation

This project trains PPO agents to navigate a point robot through spherical obstacles in 2D or 3D. It compares plain reinforcement learning with control-barrier-function (CBF) filtering and an adaptive curriculum that focuses training on difficult environment categories.

The environment, safety filter, curriculum, PPO agent, and experiment utilities are implemented as separate Python modules:

- `src/env.py`: Gymnasium point-navigation environment (also a visualization tool: `python -m src.env`)
- `src/cbf.py`: CBF constraints and minimum-deviation safety filter
- `src/curriculum.py`: uniform, fixed-stage, and adaptive category sampling
- `src/agent.py`: compact PPO implementation
- `src/config.py`: environment, category, and reward settings
- `train.py`: training, per-update loss logging, and periodic evaluation
- `evaluate.py`: checkpoint evaluation (filter on/off), report figure, LaTeX table, evaluation losses
- `visualize_policy.py`: trajectories and safety time series of a trained checkpoint
- `plot_results.py`: figures over many runs (learning curves, generalization, filter gap, **loss plots**)
- `run_protocol.py`: the sparse-only -> dense -> curriculum experiment (see below)
- `run_experiments.sbatch`, `run_protocol.sbatch`: SLURM job arrays

## Requirements

- Python 3
- NumPy
- Gymnasium
- PyTorch

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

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
- `--curriculum adaptive`: estimate each category's difficulty from periodic unfiltered-policy evaluations. Categories with higher CBF violation rates or larger CBF violation/intervention magnitudes receive higher sampling probabilities.

Adaptive sampling uses:

- `--softmax_beta`: the softmax temperature controlling how strongly difficult categories are favored. Higher values make the distribution more concentrated.
- `--uniform_exploration`: the fraction of sampling mass reserved for uniform exploration (default `0.2`). This prevents easy categories from being ignored entirely.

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
python evaluate.py --checkpoint runs/cbf_adaptive/model.pt --episodes 50
```

Each category is reported twice:

- `filter off`: the raw PPO action is executed
- `filter on`: the CBF-filtered action is executed

Reported metrics include collision rate, goal rate, safe success, CBF violation rate and magnitude, filter intervention magnitude, and path efficiency.

## Training outputs

Training writes the following files to `--out`:

- `model.pt`: PPO weights, running observation statistics, and environment configuration
- `metrics.csv`: periodic seen-category and held-out-category metrics (including the evaluation losses) plus curriculum sampling probabilities
- `train_losses.csv`: one row per PPO update (policy loss, value loss, entropy, approximate KL, clip fraction, policy std, mean rewards)

Here *seen* means categories the policy was trained on and *heldout* means categories it never trained on.
Use `--train_categories sparse` (any names from the training categories) to restrict training to a subset.

The evaluation environment uses deterministic seeds and never changes the training environment instance.

## Visualization and plots

```bash
python -m src.env --category dense --seed 0            # raw vs. CBF-filtered go-to-goal robot, saved in results/
python -m src.env --all_categories                     # layout of every category
python visualize_policy.py --checkpoint runs/dim2/cbf_adaptive/seed0/model.pt \
    --categories dense heldout_dense                   # trained policy: trajectories + safety time series
python evaluate.py --checkpoint runs/dim2/cbf_adaptive/seed0/model.pt \
    --output_csv runs/dim2/cbf_adaptive/seed0/final_evaluation.csv   # also writes results/eval_<run>.png/.tex
python plot_results.py --runs_dir runs --space_dim 2   # all multi-run figures in results/
```

`plot_results.py` writes (in `results/`): learning curves, held-out generalization, curriculum behavior,
filter-on/off gap, safety-vs-efficiency, a summary CSV, and two loss figures:

- `dim2_training_losses.png`: policy loss, value loss, entropy, policy std, approximate KL, clip fraction, mean task / CBF reward per update.
- `dim2_evaluation_losses.png`: evaluation-time critic loss (MSE between the critic's value estimates and the
  discounted returns actually obtained by the unfiltered policy), mean episode return, and mean per-step CBF penalty.

## Protocol: sparse-only -> dense -> curriculum

`run_protocol.py` runs the three-stage experiment:

1. Train a policy only on `sparse` and evaluate it there.
2. Run that same policy on `dense` (and every other category) and record the results.
3. Train a new policy with the easy-to-hard `fixed` curriculum (sparse -> medium -> dense -> narrow -> dense_noisy),
   evaluate it on the complex categories, and compare it with the stage-1 policy.

```bash
python run_protocol.py --mode all --seeds 3 --total_steps 1000000     # everything, sequentially
sbatch run_protocol.sbatch                                            # or on the cluster (6 tasks)
python run_protocol.py --mode report --seeds 3                        # after all tasks finished
```

Outputs: `runs/protocol/dim2/<sparse_only|curriculum>/seed*/`, and in `results/protocol/` the Markdown
report `dim2_protocol_report.md` (tables for each stage, mean ± std over seeds), `dim2_protocol_summary.csv`,
`dim2_protocol_comparison.png`, plus the learning-curve and loss figures of both policies.

## Experiment scripts

`run_experiments.sbatch` defines 15 training jobs: five methods across three seeds. It also produces a final evaluation table (`final_evaluation.txt` / `.csv`) and a report figure + LaTeX table (`results/per_run/`) for every run.

### Protocol vs. broad experiment

The repository provides two different experiment entry points:

- `run_protocol.py` / `run_protocol.sbatch` run a focused transfer-learning experiment. They compare a policy trained only on `sparse` against a new policy trained with an easy-to-hard curriculum. The sparse-only policy is also evaluated on `dense`, `narrow`, noisy, and held-out categories to measure transfer. This uses 2 policies x 3 seeds = 6 runs.
- `run_experiments.sbatch` runs a broader method comparison. It compares 5 configurations across 3 seeds: plain RL, uniform CBF, fixed-curriculum CBF, adaptive-curriculum CBF, and adaptive-curriculum CBF with a preferred safety margin. This uses 5 methods x 3 seeds = 15 runs.

Use `run_protocol.py` to answer the specific question "Does curriculum training transfer better than training only on sparse environments?" Use `run_experiments.sbatch` to compare the overall performance of all implemented safety and curriculum methods.

The protocol runs in three modes:

```bash
python run_protocol.py --mode train --policy sparse_only --seed 0
python run_protocol.py --mode train --policy curriculum --seed 0
python run_protocol.py --mode all --seeds 3 --total_steps 1000000
python run_protocol.py --mode report --seeds 3
```

`--mode train` trains one policy/seed, `--mode all` trains both policies across the requested seeds and generates the report, and `--mode report` aggregates already-finished runs.

Note: results in `runs/` that were produced before the reward-scaling fix (`progress_reward_weight`) and the
separate gradient clipping in `src/agent.py` are not comparable with new runs; re-run them.

For 2D:

```bash
mkdir -p logs runs
sbatch run_experiments.sbatch
```

For 3D:

```bash
sbatch --export=ALL,SPACE_DIM=3 run_experiments.sbatch
```

The SLURM partition, account, environment modules, and Python virtual environment must be configured for the target cluster before submitting.
