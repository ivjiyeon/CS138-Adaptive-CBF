"""Paired filter-on comparison and independent filter-off ablation."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.paths import results_directory_for
from src.plotting import DEFAULT_GRAPH_METHODS, make_all_plots, method_label, method_color
from matplotlib import pyplot as plt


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


def write_findings(summary, output, state, frame):
    """Keep the primary learning result distinct from the final checkpoint."""
    lines = [f'# Held-out evaluation with the filter {state}', '']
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
                          'steps per seed on average for paired training probes. This includes padded steps. '
                          'The curves use PPO steps only.']
    (output/'findings.md').write_text('\n'.join(lines)+'\n')


def compare(root, output, methods, state="on"):
    rows = []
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
            for split in ('seen', 'heldout'):
                group = selected[selected.split == split]
                if group.empty or group.category.duplicated().any():
                    raise ValueError(f"Missing or duplicated {state} {split} results in {folder}")
                for key in ('safe_success','goal_rate','collision_rate','violation_rate',
                            'timeout_rate','intervention_magnitude'):
                    row[f'{split}_{key}'] = group[key].mean()
            if 'filter_on' in metrics or state == 'off':
                prefix = 'off_' if state == 'off' and 'filter_on' in metrics else ''
                steps = metrics.step.to_numpy()
                if not len(steps) or np.any(np.diff(steps) <= 0):
                    raise ValueError(f"Invalid checkpoint schedule in {folder}")
                schedules.add(tuple(steps))
                for split in ('seen','heldout'):
                    values = metrics[prefix+split+'_safe_success'].to_numpy()
                    row[split+'_checkpoint_mean'] = values.mean()
                    if len(steps)>1:
                        row[split+'_auc'] = (np.diff(steps) @ ((values[1:]+values[:-1])/2)
                                             / (steps[-1]-steps[0]))
            if 'probe_steps' in metrics:
                row['probe_steps'] = metrics.probe_steps.iloc[-1]
            rows.append(row)
    if len(seeds)>1 or len(suites)>1:
        raise ValueError("Paired runs must share the same seeds and evaluation categories")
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
    write_findings(summary, output, state, frame)
    plot_paired(frame, summary, output, state)
    return summary


def analyze_dimension(directory, output, methods=None, filter_state="both"):
    """Analyze the exact dim<N> directory selected by the shell or preset CLI."""
    if not directory.name.startswith("dim") or not directory.name[3:].isdigit():
        raise ValueError(f"Expected a dim<N> directory, got {directory}")
    space_dim = int(directory.name[3:])
    staged = any(directory.glob("*/seed*/curriculum.csv"))
    for state in (("on", "off") if filter_state == "both" else (filter_state,)):
        selected = methods or (["cbf", "cbf_adaptive", "cbf_fixed"] if staged else list(DEFAULT_GRAPH_METHODS))
        if not methods and not staged and state == "off" and (directory/"cbf_progress").is_dir():
            selected.append("cbf_progress")
        destination = output/f"filter_{state}"
        compare(directory, destination, selected, state)
        make_all_plots(str(directory.parent), space_dim, str(destination), method_names=selected,
                       filter_state=state, write_report=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_root', type=Path, default=Path('.'))
    parser.add_argument('--output_dir', type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--presets', nargs='+')
    source.add_argument('--dimension_dir', type=Path, help="Analyze a single dim<N> folder")
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--filter', choices=['on','off','both'], default='both')
    parser.add_argument('--space_dim', type=int, default=2)
    args = parser.parse_args()
    if args.dimension_dir:
        output = args.output_dir or Path(results_directory_for(str(args.dimension_dir)))
        analyze_dimension(args.dimension_dir, output, args.methods, args.filter)
        raise SystemExit(0)
    if not args.presets:
        available = args.project_root/'runs'/'parallel'
        args.presets = [next((name for name in ('project_staged','project_staged_check','project_progress','project_validation','project_memory_pool')
                              if (available/name/f'dim{args.space_dim}').is_dir()), 'project_staged')]
    for preset in args.presets:
        source = args.project_root/'runs'/'parallel'/preset
        dim = f'dim{args.space_dim}'
        output = (args.output_dir or args.project_root/'results'/'parallel')/preset/dim
        analyze_dimension(source/dim, output, args.methods, args.filter)
