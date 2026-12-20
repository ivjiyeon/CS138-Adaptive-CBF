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
python -m src.train --safety none --curriculum uniform  --out runs/rl
python -m src.train --safety cbf  --curriculum uniform  --out runs/cbf
python -m src.train --safety cbf  --curriculum adaptive --out runs/cbf_adaptive
python -m src.train --safety cbf  --curriculum adaptive --adaptive_safety --out runs/cbf_adaptive_pref
python -m src.train --space_dim 3 ...                    # 3D spheres (obstacle counts x3 by default)
python -m src.train --help                               # all options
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
python -m src.evaluate --checkpoint runs/experiments/dim2/cbf_adaptive/seed0/model.pt --episodes 200 \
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
python -m src.legacy_analysis --project_root . --output_dir results_analysis
python -m src.diagnose_filter_violation --runs_dir runs/experiments --methods rl cbf cbf_adaptive
```

Both experiment arrays default PPO inference and optimization to the allocated GPU (`DEVICE=cuda`); the
NumPy environment simulation remains on CPU. Set `DEVICE=cpu` when submitting to use CPU PPO instead.
The single-environment and 256-environment runs are not otherwise identical: they use different rollout
batch sizes and PPO update/evaluation frequencies, so compare them as full training configurations, not
as an isolated test of environment count.

To isolate the effect of environment count, run the same parallel trainer with equal PPO batch sizes,
steps, minibatches, seeds, and evaluation intervals:

```bash
sbatch --export=ALL,NUM_ENVS=1,ROLLOUT_HORIZON=8192,RUN_TAG=_env1 run_parallel_experiments.sbatch
sbatch --export=ALL,NUM_ENVS=256,ROLLOUT_HORIZON=32,RUN_TAG=_env256 run_parallel_experiments.sbatch
```

Both settings collect 8,192 transitions per update and evaluate every 20 updates (163,840 transitions).
The main difference is one long trajectory versus 256 shorter concurrent trajectories per update.

**Protocol** (`run_protocol.py`, `run_protocol.sbatch`; one job per seed, 5 seeds): two stages.
1. **Stage 1 (`sparse_only`)**: train on `sparse` only and evaluate on every category (results saved).
2. **Stage 2 (`curriculum`)**: continue *that same policy* (weights and observation statistics of the same seed)
   with the adaptive curriculum over all training categories (`--stage2_curriculum fixed` for the hand-designed
   schedule), evaluate, and compare with stage 1.

Stage 2 runs `--stage2_steps` *additional* steps, so it has had more training in total than stage 1; its
`metrics.csv` counts steps from 0 again. The experiments above, in contrast, train every method from scratch.

```bash
python -m src.run_protocol --mode all --seeds 3 --stage1_steps 1000000 --stage2_steps 1000000   # or: sbatch run_protocol.sbatch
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
`cbf` (CBF-RL), `cbf_adaptive` (discrete adaptive curriculum), and `cbf_learnability` (continuous learnability
curriculum) by default when those runs exist; `cbf` is the reference in the report's differences. Choose others with
`--methods rl cbf cbf_adaptive cbf_learnability cbf_adaptive_pref`.


## Parallel training, paper-matched settings and cluster scripts

New files (see `DIAGNOSIS.md` for the analysis behind them and for the open stall problem of the paper preset):

| file | purpose |
|---|---|
| `src/vector_env.py` | N environments stepped together with NumPy (`VectorizedCBFNavEnv`), identical to `CBFNavEnv` (tested in 2D and 3D) |
| `train_parallel.py` | PPO on `--num_envs` parallel environments; `--reward_preset project|paper`; `--curriculum uniform|fixed|adaptive|learnability` |
| `src/continuous_curriculum.py` | continuous-difficulty, learnability-based curriculum (`LearnabilityCurriculum`) |
| `src/pool_analysis.py`, `diagnose_task_pool.py` | task-pool diagnostics (feasibility ceiling, path tortuosity, learning-free baseline, signal checks) |
| `sample_efficiency_report.py` | AUC, steps-to-level and final success with Welch tests across seeds |
| `run_parallel_experiments.sbatch` | job array 5 methods x seeds with `train_parallel.py` |
| `run_cbf_weight_sweep.sbatch` | job array: CBF reward weight x imitation loss x seeds |
| `run_diagnostics.sh`, `smoke_test.sh` | diagnostics report; 3-minute installation check |

Quick start on the cluster (after creating `.venv` and installing `requirements.txt`):

```bash
bash smoke_test.sh                              # unit tests + tiny parallel runs
mkdir -p logs runs
sbatch run_cbf_weight_sweep.sbatch              # find a reward balance that does not stall
sbatch run_parallel_experiments.sbatch          # 5 methods x 5 seeds (--array=0-49 for 10 seeds)
bash analyze_runs.sh runs/parallel/project/dim2
bash run_diagnostics.sh runs/parallel/project/dim2 cbf cbf_adaptive
```

Environment variables of the sbatch files: `DEVICE`, `REWARD_PRESET`, `SPACE_DIM`, `NUM_ENVS`, `ROLLOUT_HORIZON`,
`TOTAL_STEPS`, `EVAL_EVERY`, `EVAL_EPISODES`, `FINAL_EVAL_EPISODES`, `RUN_TAG`, `EXTRA_FLAGS` (passed through
`--export=ALL,NAME=value`).
`train.py` and `run_experiments.sbatch` preserve the single-environment training setup by default.
