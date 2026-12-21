"""Aggregate matched training seeds and compare methods for each filter state."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.curricula.skills import SKILLS
from src.curricula.staged import TIERS
from src.paths import results_directory_for
from src.plotting import DEFAULT_GRAPH_METHODS, make_all_plots, method_label, method_color
from matplotlib import pyplot as plt


STAGED_METHODS = ("cbf", "cbf_fixed", "cbf_adaptive")


def check_seeds(directory, methods, expected):
    """Check the exact job array before writing any results."""
    required = {f"seed{i}" for i in range(expected)}
    problems = []
    for method in methods:
        folders = {p.name for p in (directory/method).glob("seed*") if p.is_dir()}
        for label, names in (("missing", required-folders), ("unexpected", folders-required)):
            if names:
                problems.append(f"{method} {label} {', '.join(sorted(names))}")
        for seed in sorted(required & folders):
            for filename in ("metrics.csv", "final_evaluation.csv"):
                path = directory/method/seed/filename
                if not path.is_file() or not path.stat().st_size:
                    problems.append(f"Missing or empty {path}")
    if problems:
        raise ValueError("Incomplete seed comparison. " + " | ".join(problems))


def write_averages(frame, curves, output, state):
    """Give every training seed equal weight, after averaging categories per seed."""
    groups = frame.groupby(level='method', sort=False)
    means = groups.mean()
    sd = groups.std(ddof=0)
    stats = means.add_suffix('_mean').join(sd.add_suffix('_std'))
    stats.insert(0, 'num_seeds', groups.size())
    stats.to_csv(output/'method_averages.csv')
    if curves:
        grouped = pd.concat(curves).groupby(['method', 'step'], sort=False)
        history = grouped.mean().add_suffix('_mean').join(grouped.std(ddof=0).add_suffix('_std'))
        history.insert(0, 'num_seeds', grouped.size())
        history.to_csv(output/'learning_curve_averages.csv')
    panels = [('seen_safe_success','Reference safe success'),
              ('heldout_safe_success','Held-out safe success'),
              ('heldout_auc','Held-out learning AUC')]
    panels = [(key, title) for key, title in panels if key in means]
    fig, axes = plt.subplots(1, len(panels), figsize=(5*len(panels),4), squeeze=False, layout='constrained')
    for ax, (metric,title) in zip(axes[0],panels):
        bars = ax.bar(means.index, means[metric]*100, yerr=sd[metric]*100, capsize=4,
                      color=[method_color(m) for m in means.index])
        ax.bar_label(bars, fmt='%.1f%%', padding=4)
        ax.set(title=title, ylim=(0,115), yticks=range(0,101,20), ylabel='Percent')
        ax.tick_params(axis='x',labelsize=9)
    count = int(groups.size().iloc[0])
    fig.suptitle(f"Filter {state.upper()} · " + (f"Mean ± SD across {count} matched seeds" if count>1 else "Single seed"))
    fig.savefig(output/'method_comparison.png',dpi=160)
    plt.close(fig)
    return means, sd


def plot_paired(frame, summary, output, state):
    """Show individual paired differences so seed variability remains visible."""
    metrics = [('heldout_auc', 'Learning curve AUC'),
               ('heldout_safe_success', 'Final safe success')]
    panels = [(key, label) for key, label in metrics if key in frame]
    if summary.empty or not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6*len(panels), 4.6),
                             squeeze=False, layout='constrained')
    for axis, (metric, title) in zip(axes[0], panels):
        labels = []
        data = frame[metric].unstack('method')
        axis.axvline(0, color='.4', linestyle='--', linewidth=1)
        for y, row in enumerate(summary[summary.metric == metric].itertuples()):
            delta = 100*(data[row.challenger]-data[row.reference]).dropna().to_numpy()
            labels.append(method_label(row.challenger)+'\nvs '+method_label(row.reference))
            color = method_color(row.challenger)
            axis.scatter(delta, y+np.linspace(-.14,.14,len(delta)), color=color, alpha=.5, s=22)
            if row.seeds > 1:
                axis.hlines(y, 100*row.low, 100*row.high, color=color, linewidth=2)
            axis.scatter(100*row.delta, y, color=color, marker='D', edgecolors='white', zorder=4)
        axis.set_yticks(range(len(labels)), labels, fontsize=8)
        axis.set_ylim(len(labels)-.5, -.5)
        axis.set(title=title, xlabel='Paired change (percentage points)')
        axis.grid(axis='x', alpha=.15)
    fig.suptitle(f'Held-out performance · filter {state.upper()}\nDots show seeds, diamonds show means and lines show 95% paired intervals')
    fig.savefig(output/'paired_effects.png', dpi=160)
    plt.close(fig)


def write_findings(summary, output, state, frame, means, sd):
    """Keep the primary learning result distinct from the final checkpoint."""
    lines = [f'# Held-out evaluation with the filter {state}', '']
    lines += ['## Method averages', '', 'Each seed has equal weight. Values show mean ± standard deviation across seeds.', '',
              '| Method | Seeds | Reference safe success | Held-out safe success | Held-out AUC |',
              '|---|---:|---:|---:|---:|']
    for method in means.index:
        count = len(frame.loc[method])
        cells = []
        for metric in ('seen_safe_success','heldout_safe_success','heldout_auc'):
            value = f'{means.loc[method,metric]:.2%}' if metric in means else 'Unavailable'
            if count > 1 and metric in means:
                value += f' ± {sd.loc[method,metric]:.2%}'
            cells.append(value)
        lines.append(f'| {method} | {count} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Paired comparisons', '']
    if 'heldout_auc' in frame:
        lines += ['AUC is mean safe success over the interval from the first checkpoint to the last, '
                  'weighted by training steps. Final safe success uses the separate final evaluation.', '']
    else:
        lines += ['The saved checkpoints lack this filter state. Only final evaluations are available.', '']
    lines += ['Changes are challenger minus reference in percentage points. Intervals are paired over '
              'training seeds and conditional on the fixed evaluation layouts.', '',
              '| Reference | Challenger | Metric | Pairs | Reference mean | Challenger mean | Change | 95% interval |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for row in summary.itertuples():
        if row.metric not in ('heldout_auc', 'heldout_safe_success', 'heldout_collision_rate', 'heldout_timeout_rate'):
            continue
        interval = f'[{100*row.low:+.2f}, {100*row.high:+.2f}]' if row.seeds > 1 else 'Unavailable'
        metric = row.metric.removeprefix('heldout_').replace('_', ' ').replace('auc', 'AUC')
        lines.append(f'| {method_label(row.reference)} | {method_label(row.challenger)} | {metric} | '
                     f'{row.seeds} | {row.baseline:.2%} | {row.adaptive:.2%} | {100*row.delta:+.2f} | {interval} |')
    if 'probe_steps' in frame:
        for method, steps in frame.probe_steps.groupby(level='method'):
            if steps.mean() > 0:
                lines += ['', f'{method_label(method)} used an additional {steps.mean():,.0f} vector environment '
                          'steps per seed on average for curriculum probes. This includes padded steps. '
                          'The curves use PPO steps only.']
    (output/'findings.md').write_text('\n'.join(lines)+'\n')


def compare(root, output, methods, state="on"):
    rows = []
    curves = []
    schedules = set()
    suites = set()
    seeds = set()
    for method in methods:
        folders = sorted((root/method).glob('seed*'))
        if not folders:
            raise ValueError(f"No seeds under {root/method}")
        seeds.add(tuple(folder.name for folder in folders))
        for folder in folders:
            final = pd.read_csv(folder/'final_evaluation.csv')
            metrics = pd.read_csv(folder/'metrics.csv')
            selected = final[final['filter'] == state]
            suites.add(tuple(sorted(zip(selected.category, selected.split))))
            row = dict(method=method, seed=folder.name)
            if 'filter_on' in metrics and not metrics.filter_on.eq(1).all():
                raise ValueError(f"Invalid filter_on marker in {folder}")
            for split in ('seen', 'heldout'):
                group = selected[selected.split == split]
                if group.empty or group.category.duplicated().any():
                    raise ValueError(f"Missing or duplicated {state} {split} results in {folder}")
                for key in ('safe_success','goal_rate','collision_rate','violation_rate',
                            'timeout_rate','intervention_magnitude'):
                    if not np.isfinite(group[key]).all():
                        raise ValueError(f"Invalid {key} in {folder}")
                    row[f'{split}_{key}'] = group[key].mean()
            if 'filter_on' in metrics or state == 'off':
                prefix = 'off_' if state == 'off' and 'filter_on' in metrics else ''
                steps = metrics.step.to_numpy()
                if not len(steps) or np.any(np.diff(steps) <= 0):
                    raise ValueError(f"Invalid checkpoint schedule in {folder}")
                schedules.add(tuple(steps))
                history = {'method': method, 'step': steps}
                for split in ('seen','heldout'):
                    values = metrics[prefix+split+'_safe_success'].to_numpy()
                    if not np.isfinite(values).all():
                        raise ValueError(f"Invalid safe success in {folder}")
                    history[split+'_safe_success'] = values
                    row[split+'_checkpoint_mean'] = values.mean()
                    if len(steps)>1:
                        row[split+'_auc'] = (np.diff(steps) @ ((values[1:]+values[:-1])/2)
                                             / (steps[-1]-steps[0]))
                curves.append(pd.DataFrame(history))
            if 'probe_steps' in metrics:
                row['probe_steps'] = metrics.probe_steps.iloc[-1]
            rows.append(row)
    if len(seeds)>1 or len(suites)>1:
        raise ValueError("Paired runs must share the same seeds and evaluation categories")
    if curves and len(curves) != len(rows):
        raise ValueError("Missing checkpoint history for some seeds in the selected filter state")
    if len(schedules)>1:
        raise ValueError("Checkpoint schedules differ across runs")
    output.mkdir(parents=True,exist_ok=True)
    frame = pd.DataFrame(rows).set_index(['method','seed'])
    frame.to_csv(output/'per_seed.csv')
    records = []
    for reference, method in combinations(methods,2):
        for metric in frame:
            pair = frame[metric].unstack('method')[[reference,method]].dropna()
            delta = pair[method]-pair[reference]
            if delta.empty:
                continue
            half = t.ppf(.975,len(delta)-1)*delta.sem() if len(delta)>1 else np.nan
            records.append(dict(filter=state, reference=reference, challenger=method,
                                metric=metric, seeds=len(delta), baseline=pair[reference].mean(),
                                adaptive=pair[method].mean(), delta=delta.mean(),
                                low=delta.mean()-half, high=delta.mean()+half))
    summary = pd.DataFrame(records)
    summary.to_csv(output/'paired.csv',index=False)
    if not summary.empty:
        print(summary[summary.metric.str.contains('safe_success|auc')].round(4).to_string(index=False))
    means, sd = write_averages(frame, curves, output, state)
    write_findings(summary, output, state, frame, means, sd)
    plot_paired(frame, summary, output, state)
    return summary


def write_stage_diagnostics(directory, output, methods):
    """Use each complete review once. A stage in curriculum.csv starts at its logged step."""
    summaries, reviews, skills = [], [], []
    for method in methods:
        for path in sorted((directory/method).glob('seed*/curriculum.csv')):
            history = pd.read_csv(path)
            if 'review_count' not in history:
                continue
            metrics = pd.read_csv(path.with_name('metrics.csv'))
            seed = path.parent.name
            end = int(metrics.step.iloc[-1])
            durations = np.diff(np.r_[history.step.to_numpy(), end])
            if (durations <= 0).any() or history.step.iloc[0] != 0:
                raise ValueError(f"Invalid stage schedule in {path}")
            stages = history.stage.to_numpy()
            changes = np.diff(stages)
            row = dict(method=method, seed=seed, variant=int(history.variant_id.iloc[-1]),
                       promotions=int((changes>0).sum()), rollbacks=int((changes<0).sum()),
                       last_stage=stages[-1], ppo_steps=end,
                       probe_steps=history.probe_steps.iloc[-1],
                       probe_episode_steps=history.probe_episode_steps.iloc[-1])
            for i in range(5):
                row[f'stage_{i}_steps'] = durations[stages==i].sum()
            for state, prefix in [('on',''), ('off','off_')]:
                reached = metrics.loc[metrics[prefix+'heldout_safe_success'] >= .4, 'step']
                row[f'first_40pct_{state}'] = reached.min() if len(reached) else np.nan
            summaries.append(row)
            columns = ['step','review_count','review_stage','review_tier','stage','stage_streak','competence']
            columns += [col for col in history if col.startswith(('probe_', 'review_')) and col not in columns]
            events = history.loc[history.review_count.diff()>0, columns].copy()
            events.insert(0, 'seed', seed)
            events.insert(0, 'method', method)
            reviews.append(events)
            if "prob_skill_sparse" in history and not events.empty:
                for t, tier in enumerate(TIERS):
                    for j, skill in enumerate(SKILLS):
                        cell = f"{tier}_{skill}"
                        steps = metrics[f"steps_difficulty_bin{t*len(SKILLS)+j}"].iloc[-1]
                        skills.append(dict(method=method, seed=seed, tier=tier, skill=skill,
                            last_safe_success=events[f"probe_{cell}_safe_success"].iloc[-1],
                            last_timeout=events[f"probe_{cell}_timeout"].iloc[-1],
                            last_violation=events[f"probe_{cell}_violation_rate"].iloc[-1],
                            last_probability=history[f"prob_{cell}"].iloc[-1],
                            step_share=steps/end))
    if skills:
        frame = pd.DataFrame(skills)
        frame.to_csv(output/'skill_per_seed.csv', index=False)
        grouped = frame.groupby(['method', 'tier', 'skill'], sort=False)
        means = grouped.mean(numeric_only=True)
        means.insert(0, 'seeds', grouped.size())
        means.to_csv(output/'skill_averages.csv')
    if summaries:
        pd.DataFrame(summaries).to_csv(output/'stage_summary.csv', index=False)
        pd.concat(reviews, ignore_index=True).to_csv(output/'stage_reviews.csv', index=False)


def analyze_dimension(directory, output, methods=None, filter_state="both", expected_seeds=None):
    """Analyze the exact dim<N> directory selected by the shell or preset CLI."""
    if not directory.name.startswith("dim") or not directory.name[3:].isdigit():
        raise ValueError(f"Expected a dim<N> directory, got {directory}")
    space_dim = int(directory.name[3:])
    staged = (any(directory.glob("*/seed*/curriculum.csv")) or
              all((directory/m).is_dir() for m in STAGED_METHODS) or directory.parent.name.endswith("_staged"))
    if expected_seeds is None and directory.parent.name.endswith("_staged"):
        expected_seeds = 10
    for state in (("on", "off") if filter_state == "both" else (filter_state,)):
        selected = methods or (list(STAGED_METHODS) if staged else list(DEFAULT_GRAPH_METHODS))
        if not methods and staged and (directory/"cbf_adaptive_v5").is_dir():
            selected = ["cbf", "cbf_fixed", "cbf_adaptive_v5", "cbf_adaptive"]
        if not methods and not staged and state == "off" and (directory/"cbf_progress").is_dir():
            selected.append("cbf_progress")
        if expected_seeds is not None:
            check_seeds(directory, selected, expected_seeds)
        destination = output/f"filter_{state}"
        compare(directory, destination, selected, state)
        make_all_plots(str(directory.parent), space_dim, str(destination), method_names=selected,
                       filter_state=state, write_report=False)
    if staged:
        write_stage_diagnostics(directory, output, selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_root', type=Path, default=Path('.'))
    parser.add_argument('--output_dir', type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--presets', nargs='+')
    source.add_argument('--dimension_dir', type=Path, help="Analyze a single dim<N> folder")
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--expected-seeds', type=int, help='Require seed0 through seedN-1 for every method')
    parser.add_argument('--filter', choices=['on','off','both'], default='both')
    parser.add_argument('--space_dim', type=int, default=2)
    args = parser.parse_args()
    if args.dimension_dir:
        output = args.output_dir or Path(results_directory_for(str(args.dimension_dir)))
        analyze_dimension(args.dimension_dir, output, args.methods, args.filter, args.expected_seeds)
        raise SystemExit(0)
    if not args.presets:
        available = args.project_root/'runs'/'parallel'
        args.presets = [next((name for name in ('project_v6_staged','project_v5_staged','project_v4_staged','project_staged','project_staged_check','project_progress','project_validation','project_memory_pool')
                              if (available/name/f'dim{args.space_dim}').is_dir()), 'project_staged')]
    for preset in args.presets:
        source = args.project_root/'runs'/'parallel'/preset
        dim = f'dim{args.space_dim}'
        output = (args.output_dir or args.project_root/'results'/'parallel')/preset/dim
        analyze_dimension(source/dim, output, args.methods, args.filter, args.expected_seeds)
