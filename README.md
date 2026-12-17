# Adaptive Curriculum CBF-RL with Adaptive Safety

PPO agents navigate a point robot through spherical obstacles (2D or 3D). The project compares plain RL with
control-barrier-function (CBF) filtering during training, and with an adaptive curriculum that samples
environment categories according to how unsafe the current policy is on them.

> **Read `CHANGES.md` first**: it lists the bugs found in the first results, how they were fixed, and what is
> not yet re-validated. Results in `runs/` made with older code are not comparable; retrain.

## Methods compared (`run_experiments.sbatch`)

| Run name | Training safety | Category sampling | Policy outputs |
|---|---|---|---|
| `rl` | none | uniform | velocity |
| `cbf` | CBF filter + CBF reward | uniform | velocity |
| `cbf_adaptive` | CBF filter + CBF reward | **adaptive curriculum** | velocity |
| `cbf_adaptive_pref` | CBF filter + CBF reward | adaptive curriculum | velocity + preferred extra clearance (**adaptive safety**) |

4 methods x 5 seeds = 20 runs (use 10 seeds for final numbers). Other options (`--curriculum fixed`,
`--filter_imitation_coef 0`, ...) stay available in `train.py` for one-off ablations.

## Code

```text
train.py        training, per-update loss logging, periodic evaluation
evaluate.py     evaluate a checkpoint on all categories with the CBF filter off and on
run_protocol.py sparse-only -> dense -> adaptive-curriculum transfer experiment
analyze_runs.sh all evaluation, visualization and plotting for a runs/ folder
analyze_results.py            cross-method tables, failure-mode figure, bootstrap significance tests
diagnose_filter_violation.py  why the violation rate is higher with the filter on
run_experiments.sbatch, run_protocol.sbatch   SLURM job arrays
tests/          python -m unittest discover tests
src/            env.py (Gymnasium env) | cbf.py (CBF + safety filter) | curriculum.py | agent.py (PPO)
                config.py (settings, categories) | plotting.py | paths.py | visualize_env.py | visualize_policy.py
```

Install: `python -m pip install -r requirements.txt` (NumPy, Gymnasium, PyTorch, Matplotlib, pandas, SciPy).

## Quick start

```bash
python train.py --safety none --curriculum uniform  --out runs/rl
python train.py --safety cbf  --curriculum uniform  --out runs/cbf
python train.py --safety cbf  --curriculum adaptive --out runs/cbf_adaptive
python train.py --safety cbf  --curriculum adaptive --adaptive_safety --out runs/cbf_adaptive_pref
python train.py --space_dim 3 ...                    # 3D spheres (obstacle counts x3 by default)
python train.py --help                               # all options
```

Defaults: 2D, 2M steps (3D: 1M), rollout 4096 steps, PPO with entropy bonus 0.005, KL early stop and linear LR decay.

## Curriculum

Training categories (held-out ones are never sampled; they only measure generalization):

| Category | Obstacles | Radius | Dynamics noise |
|---|---:|---|---:|
| `sparse` | 2 | 0.4-0.8 | 0.00 |
| `medium` | 5 | 0.4-0.9 | 0.00 |
| `dense` | 9 | 0.4-1.0 | 0.00 |
| `narrow` | 7 | 0.8-1.4 | 0.10 |
| `dense_noisy` | 9 | 0.4-1.0 | 0.30 |
| held-out: `heldout_dense` / `heldout_narrow` / `heldout_big` | 12 / 10 / 8 | 0.5-1.2 / 1.0-1.6 / 1.4-2.0 | 0.20 / 0.20 / 0.10 |

`--curriculum uniform` samples all categories equally. `--curriculum fixed` unlocks them easy to hard.
`--curriculum adaptive` scores every category from the raw-action CBF statistics of recent training episodes
(violation rate, violation magnitude, intervention magnitude, each clipped by an absolute scale) plus a
learning-progress term, then takes a softmax with a hard per-category floor and smoothing over time. It is
refreshed after every PPO update. Options: `--softmax_beta 1.0`, `--min_category_probability 0.10`,
`--progress_weight 1.0`, `--probability_smoothing 0.5`.

Other safety/training options: `--cbf_reward_weight`, `--filter_imitation_coef 0.5` (pulls the policy toward
the action the filter executed), `--stall_penalty_weight 0.02` (penalizes standing still), `--obstacle_count_scale`,
`--observation_mask auto` (hides obstacle slots that never varied during training), `--train_categories ...`.

## Evaluation

```bash
python evaluate.py --checkpoint runs/experiments/dim2/cbf_adaptive/seed0/model.pt --episodes 200 \
    --output_csv runs/experiments/dim2/cbf_adaptive/seed0/final_evaluation.csv
```

Every category is evaluated with the filter **off** (raw action executed) and **on** (filtered action executed).
Metrics: `safe_success`, `goal_rate`, `collision_rate`, `timeout_rate` (episode neither collided nor reached the goal),
`violation_rate`, `violation_magnitude`, `intervention_magnitude`, `path_efficiency`, and the exposure-aware
`near_obstacle_share`, `violation_rate_near`, `episode_violation_rate`.

**How to read `violation_rate`.** It is always measured on the *raw* policy action, but it is not comparable
between filter off and on: with the filter on the robot survives and slides along the safe-set boundary
(h ~ 0), where the raw goal-directed action violates the CBF condition almost every step, so the rate roughly
doubles (see `CHANGES.md` section 4). Compare methods within the same filter setting, and use
`violation_rate_near` when outcome mixes differ.

## Experiments

```bash
mkdir -p logs runs
sbatch run_experiments.sbatch                           # 2D; --export=ALL,SPACE_DIM=3 for 3D
bash analyze_runs.sh runs/experiments/dim2              # after the jobs finish (figures, tables, summary CSV)
python analyze_results.py --project_root . --output_dir results_analysis
python diagnose_filter_violation.py --runs_dir runs/experiments --methods rl cbf cbf_adaptive
```

**Protocol** (`run_protocol.py`, `run_protocol.sbatch`; one job per seed, 5 seeds): two stages.
1. **Stage 1 (`sparse_only`)**: train on `sparse` only and evaluate on every category (results saved).
2. **Stage 2 (`curriculum`)**: continue *that same policy* (weights and observation statistics of the same seed)
   with the adaptive curriculum over all training categories (`--stage2_curriculum fixed` for the hand-designed
   schedule), evaluate, and compare with stage 1.

Stage 2 runs `--stage2_steps` *additional* steps, so it has had more training in total than stage 1; its
`metrics.csv` counts steps from 0 again. The experiments above, in contrast, train every method from scratch.

```bash
python run_protocol.py --mode all --seeds 3 --stage1_steps 1000000 --stage2_steps 1000000   # or: sbatch run_protocol.sbatch
bash analyze_runs.sh runs/protocol/dim2                              # report + protocol_comparison.png
```

Edit the partition, account and environment lines of the `.sbatch` files for your cluster.

## Outputs

`runs/` (training) and `results/` (figures, tables) mirror each other:

```text
runs/experiments/dim2/cbf_adaptive/seed0/   model.pt, metrics.csv, train_losses.csv, final_evaluation.csv
results/experiments/dim2/cbf_adaptive/seed0/ eval_*.png/.tex, policy_*_trajectories.png, policy_*_safety_timeseries.png
results/experiments/dim2/                    experiments_report.md (tables, differences, p-values), rate_figures.png,
                                             learning_curve_training.png, rewards.png, heldout_generalization.png,
                                             training_losses.png, evaluation_losses.png, curriculum_behavior.png,
                                             filter_gap.png, safety_vs_efficiency.png, summary.csv
runs|results/protocol/dim2/<sparse_only|curriculum>/seed0/   protocol_report.md, protocol_comparison.png, ...
```

`analyze_runs.sh <all | folder inside runs/>` takes `--episodes N` (default 200), `--force-eval` (re-run episodes
instead of reusing `final_evaluation.csv`), `--skip-eval`, `--skip-visualization`, `--skip-plots`.
Single tools: `python -m src.visualize_env --all_categories`, `python -m src.visualize_policy --checkpoint ...`,
`python -m src.plotting --runs_dir runs/experiments --space_dim 2`. The comparison figures and the report draw only
`cbf` (CBF-RL) and `cbf_adaptive` (CBF-RL + adaptive curriculum) by default; the first method is the reference of the
report's differences. Choose others with `--methods rl cbf cbf_adaptive cbf_adaptive_pref`.
