"""Aggregate matched training seeds and compare methods for each filter state."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.plotting import make_all_plots, method_label, method_color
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


def plot_learning_comparison(curves, frame, summary, output, state):
    """Plot checkpoint learning curves and adaptive paired differences from saved CSV results."""
    history = pd.concat(curves, ignore_index=True)
    fig, (curve_axis, difference_axis) = plt.subplots(
        1, 2, figsize=(10, 4.2), gridspec_kw={'width_ratios': [1.35, 1]},
        layout='constrained')
    for method, values in history.groupby('method', sort=False):
        grouped = values.groupby('step')['heldout_safe_success']
        steps = grouped.mean().index.to_numpy()
        means = grouped.mean().to_numpy() * 100
        deviations = grouped.std(ddof=1).fillna(0).to_numpy() * 100
        color = method_color(method)
        curve_axis.plot(steps / 1e6, means, color=color, label=method_label(method), linewidth=1.8)
        curve_axis.fill_between(steps / 1e6, means - deviations, means + deviations,
                                color=color, alpha=.12)
    curve_axis.set(xlabel='PPO steps (millions)', ylabel='Safe success (%)',
                   ylim=(0, 100), title='A  Held-out performance at PPO checkpoints')
    curve_axis.legend(frameon=False, fontsize=8, loc='lower right')

    comparisons = (
        ('heldout_safe_success', 'cbf', 'Final safe success: adaptive vs uniform'),
        ('heldout_safe_success', 'cbf_fixed', 'Final safe success: adaptive vs fixed'),
        ('heldout_auc', 'cbf', 'Learning AUC: adaptive vs uniform'),
        ('heldout_auc', 'cbf_fixed', 'Learning AUC: adaptive vs fixed'),
    )
    difference_axis.axvline(0, color='.4', linestyle='--', linewidth=1)
    for y, (metric, reference, label) in enumerate(comparisons):
        result = summary[(summary.metric == metric) &
                         (summary.reference == reference) &
                         (summary.challenger == 'cbf_adaptive')]
        if result.empty:
            continue
        result = result.iloc[0]
        differences = (frame[metric].unstack('method')['cbf_adaptive']
                       - frame[metric].unstack('method')[reference]).dropna().to_numpy() * 100
        difference_axis.scatter(differences, y + np.linspace(-.12, .12, len(differences)),
                                color=method_color('cbf_adaptive'), alpha=.45, s=18)
        xerr = None
        if result.seeds > 1 and np.isfinite([result.low, result.high]).all():
            xerr = [[max(0, (result.delta - result.low) * 100)],
                    [max(0, (result.high - result.delta) * 100)]]
        difference_axis.errorbar(
            result.delta * 100, y, xerr=xerr,
            fmt='D', color=method_color('cbf_adaptive'), markeredgecolor='white',
            capsize=3, linewidth=1.5, zorder=3)
    difference_axis.set(
        yticks=range(len(comparisons)), yticklabels=[item[2] for item in comparisons],
        ylim=(len(comparisons) - .5, -.5),
        xlabel='Paired change (percentage points)',
        title='B  Paired differences (95% CI)')
    difference_axis.tick_params(axis='y', labelsize=8)
    difference_axis.grid(axis='x', alpha=.15)
    seed_count = frame.index.get_level_values('seed').nunique()
    fig.suptitle(f'Held-out evaluation · filter {state.upper()} · {seed_count} matched seeds')
    fig.savefig(output/'learning_curve_comparison.png', dpi=180)
    plt.close(fig)


def plot_key_metrics(frame, output):
    """Plot all headline evaluation metrics using per-seed final and checkpoint results."""
    metric_specs = (
        ('seen_safe_success', 'Seen safe success (filter on)'),
        ('heldout_safe_success', 'Held-out safe success (filter on)'),
        ('heldout_goal_rate', 'Held-out goal rate'),
        ('heldout_collision_rate', 'Held-out collision rate'),
        ('heldout_timeout_rate', 'Held-out timeout rate'),
        ('seen_filter_off_safe_success', 'Seen safe success (filter off)'),
        ('heldout_filter_off_safe_success', 'Held-out safe success (filter off)'),
        ('heldout_auc', 'Learning-curve AUC'),
    )
    methods = list(frame.index.get_level_values('method').unique())
    metric_specs = [(key, label) for key, label in metric_specs if key in frame]
    y = np.arange(len(metric_specs))
    height = .22
    fig, axis = plt.subplots(figsize=(10, 5.6), layout='constrained')
    for method_index, method in enumerate(methods):
        offset = (method_index - (len(methods) - 1) / 2) * height
        means = [frame.xs(method, level='method')[metric].mean() * 100
                 for metric, _label in metric_specs]
        deviations = [frame.xs(method, level='method')[metric].std(ddof=0) * 100
                      for metric, _label in metric_specs]
        axis.barh(y + offset, means, height=height, xerr=deviations,
                  color=method_color(method), label=method_label(method),
                  error_kw={'capsize': 2, 'linewidth': 1})
    axis.set(yticks=y, yticklabels=[label for _metric, label in metric_specs],
             xlim=(0, 100), xlabel='Percent (mean ± SD across seeds)',
             title='Headline evaluation metrics')
    axis.invert_yaxis()
    axis.grid(axis='x', alpha=.2)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc='lower right')
    fig.savefig(output/'evaluation_metrics.png', dpi=180)
    plt.close(fig)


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
            if state == 'on':
                for split in ('seen', 'heldout'):
                    filter_off = final[(final['filter'] == 'off') & (final['split'] == split)]
                    if filter_off.empty or filter_off.category.duplicated().any():
                        raise ValueError(f"Missing or duplicated off {split} results in {folder}")
                    if not np.isfinite(filter_off['safe_success']).all():
                        raise ValueError(f"Invalid filter-off {split} safe success in {folder}")
                    row[f'{split}_filter_off_safe_success'] = filter_off['safe_success'].mean()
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
    if state == 'on':
        if curves:
            plot_learning_comparison(curves, frame, summary, output, state)
        plot_key_metrics(frame, output)
    return summary


def write_stage_diagnostics(directory, output, methods):
    """Use each complete review once. A stage in curriculum.csv starts at its logged step."""
    summaries, reviews = [], []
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
            row = dict(method=method, seed=seed,
                       promotions=int((changes>0).sum()), rollbacks=int((changes<0).sum()),
                       last_stage=stages[-1], ppo_steps=end,
                       probe_steps=history.probe_steps.iloc[-1],
                       probe_episode_steps=history.probe_episode_steps.iloc[-1])
            # Completed episodes exclude open rollouts. Step counts include them.
            for key, share in [('episodes', 'completed_episode_share'), ('steps', 'step_share')]:
                bins = [f'{key}_difficulty_bin{i}' for i in range(9)]
                if all(col in metrics for col in bins):
                    counts = metrics[bins].iloc[-1].to_numpy().reshape(3, 3).sum(axis=1)
                    for tier, count in zip(('easy', 'medium', 'hard'), counts):
                        row[f'{tier}_{share}'] = count/counts.sum() if counts.sum() else np.nan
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
    if summaries:
        pd.DataFrame(summaries).to_csv(output/'stage_summary.csv', index=False)
        pd.concat(reviews, ignore_index=True).to_csv(output/'stage_reviews.csv', index=False)


def analyze_dimension(directory, output=None, methods=None, filter_state="both", expected_seeds=None,
                      policy_columns=5, policy_seed=0, layout_seed=10000):
    """Analyze the exact dim<N> directory selected by the shell or preset CLI."""
    if not directory.name.startswith("dim") or not directory.name[3:].isdigit():
        raise ValueError(f"Expected a dim<N> directory, got {directory}")
    if output is None:
        output = directory / "results"
    space_dim = int(directory.name[3:])
    selected = methods or list(STAGED_METHODS)
    if policy_columns < 0:
        raise ValueError("Policy column count must be nonnegative")
    checkpoints = [directory/m/f"seed{policy_seed}"/"model.pt" for m in selected]
    for state in (("on", "off") if filter_state == "both" else (filter_state,)):
        if expected_seeds is not None:
            check_seeds(directory, selected, expected_seeds)
        destination = output/f"filter_{state}"
        compare(directory, destination, selected, state)
        make_all_plots(str(directory.parent), space_dim, str(destination), method_names=selected,
                       filter_state=state)
        if policy_columns and all(p.is_file() for p in checkpoints):
            from src.visualization.policy_comparison import plot_final_policies
            print("saved", plot_final_policies(directory, destination, selected, state,
                                                policy_columns, policy_seed, layout_seed))
        elif policy_columns:
            print(f"Skipping trajectories. Missing checkpoints: {[str(p) for p in checkpoints if not p.is_file()]}")
    write_stage_diagnostics(directory, output, selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimension_dir', type=Path, default=Path('runs/dim2'))
    parser.add_argument('--output_dir', type=Path, help='Override the results folder inside the selected dimension directory')
    parser.add_argument('--expected-seeds', type=int, default=10)
    parser.add_argument('--filter', choices=['on','off','both'], default='both')
    parser.add_argument('--policy-columns', type=int, default=5,
                        help='Number of evenly spaced difficulty samples (0 for CSV-only runs)')
    parser.add_argument('--policy-seed', type=int, default=0, help='Training seed for illustrative trajectories')
    parser.add_argument('--layout-seed', type=int, default=10000, help='First trajectory layout seed')
    args = parser.parse_args()
    analyze_dimension(args.dimension_dir, args.output_dir, filter_state=args.filter,
                      expected_seeds=args.expected_seeds, policy_columns=args.policy_columns,
                      policy_seed=args.policy_seed, layout_seed=args.layout_seed)
