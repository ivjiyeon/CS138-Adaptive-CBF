# CBF-RL and Curriculum Experiment Checklist (filled in)

Legend: [x] done and tested, [ ] not done. "Evidence" cites what was actually run; every training result below is a
single seed, so differences under about 0.1 safe success are noise. Details and tables: `DIAGNOSIS.md`.

## Differences from the paper to account for

- [x] **Reward balance:** implemented as an option, but it does not work well here, so it is not the default.
  `--reward_preset paper` / `paper_matched_env_config()` uses CBF weight 100 and progress 20 (ratio 5; `reward_scale=0.05`
  keeps the numbers small). Evidence: with it the policy stalls 0.4-0.8 from the goal (about 35-40 % timeouts in EVERY
  category, even `sparse`; safe success 0.56 on average vs 0.78 with the project preset). Open question, see the sweep below.
- [x] **Terminal rewards:** implemented in the paper preset: goal/collision +-1, timeout -10, alive +0.01, no stall penalty
  (`EnvConfig.step_reward`, `timeout_penalty`). Whether this explains why plain RL is already cautious was NOT tested
  (no plain-RL run under the paper preset). Probes with alive 0, with goal bonus 20, and with the paper's CBF ratio only did not
  remove the stall.
- [x] **Filter imitation:** now a switch (`--filter_imitation_coef`), tested both ways. It does not help the paper preset
  (mean 0.51 with vs 0.56 without) but is worth about +0.3 safe success in the project preset (0.78 vs 0.47). Defaults: 0.5 for
  `--reward_preset project`, 0.0 for `paper`. It is still not in the paper's Algorithm 1: keep it identical for every method
  you compare and report it as a deviation.
- [ ] **Missing ablations:** reward-only and filter-only runs were not added (you said they are not needed).
- [ ] **Barrier/filter limitations:**
  - [x] Wall barrier added (`EnvConfig.wall_barriers`, on in the paper preset, plus wall collision). Tested in `tests/test_vector_env.py`.
  - [ ] Speed clipping after the projection can still re-violate constraints: unchanged.
- [ ] **Scale and metric differences:**
  - [x] Parallel environments: `src/vector_env.py` + `train_parallel.py --num_envs N` (stepping about 260k steps/s on one core,
    training about 15-22k steps/s; equivalence to `CBFNavEnv` tested in 2D and 3D). Training was only run with 256 environments;
    the paper's 4096 is supported but untested end to end.
  - [ ] Metric: still safe success (stricter than the paper). `goal_rate` is reported next to it, so a paper-style number can be read off.

## Experiments to run, in order

- [x] Implemented a diverse 2D training pool in src/layouts.py. Full performance run pending.
  - [x] Tool to judge candidates: `diagnose_task_pool.py` measures feasibility ceiling, path ratio and the learning-free baseline.
  - [x] Varied start/goal directions: `EnvConfig.randomize_start_goal` (option; in the paper preset).
  - [x] Concave traps with path ratio above 1.5, offset gates, detours and route checks for the mixed training pool.
- [x] Previous executed control is available to the actor and critic via --policy_memory.
- [ ] **Restore the paper's reward balance.** Preset and sweep script are ready, the sweep has not been run.
  - [x] `run_cbf_weight_sweep.sbatch`: CBF weight {0.5, 1, 2, 5} x imitation {0.5, 0} x 3 seeds.
  - [x] `--filter_imitation_coef 0` available everywhere.
  - [ ] Run it on the cluster and pick the largest weight that does not stall.
- [x] **Replace the curriculum signal.** `LearnabilityCurriculum` is implemented, unit-tested, wired into
  `train_parallel.py --curriculum learnability` and smoke-tested for 60k steps (its sampling probabilities move away from
  uniform). It has NOT been trained to convergence or compared over seeds yet.
- [ ] **Evaluate fairly.** Tooling done, experiments not run.
  - [x] `sample_efficiency_report.py`: AUC, steps-to-50 %, final success, Welch tests, minimum detectable effect
    (reproduces the earlier numbers: AUC 0.601 vs 0.595, p = 0.76).
  - [x] `run_parallel_experiments.sbatch`: 5 methods x seeds (`--array=0-49` for 10 seeds).
  - [ ] Run 10-20 seeds on the cluster.
  - [ ] Equal-budget controls (sparse-only continued for the same steps; stage 2 with `uniform`) are not implemented.
