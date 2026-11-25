# Adaptive CBF Navigation

This project trains PPO agents to navigate a point robot through spherical obstacles in 2D or 3D. It compares plain reinforcement learning with control-barrier-function (CBF) filtering and an adaptive curriculum that focuses training on difficult environment categories.

The environment, safety filter, curriculum, PPO agent, and experiment utilities are implemented as separate Python modules:

- `env.py`: Gymnasium point-navigation environment
- `cbf.py`: CBF constraints and minimum-deviation safety filter
- `curriculum.py`: uniform, fixed-stage, and adaptive category sampling
- `agent.py`: compact PPO implementation
- `train.py`: training and periodic evaluation
- `evaluate.py`: checkpoint evaluation with the CBF filter enabled or disabled
- `config.py`: environment, category, and reward settings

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
- `metrics.csv`: periodic seen-category and held-out-category metrics plus curriculum sampling probabilities

The evaluation environment uses deterministic seeds and never changes the training environment instance.

## Experiment scripts

`run_experiments.sbatch` defines 15 training jobs: five methods across three seeds. It also produces a final evaluation table for every run.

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
