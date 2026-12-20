"""Rebuild comparisons from saved CSVs without retraining."""
import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import t
from src.plotting import DEFAULT_GRAPH_METHODS, make_all_plots


def compare(root, output, methods):
    rows = []
    for method in methods:
        for folder in sorted((root/method).glob('seed*')):
            final = pd.read_csv(folder/'final_evaluation.csv')
            metrics = pd.read_csv(folder/'metrics.csv')
            held = final[(final['filter']=='off') & (final.split=='heldout')]
            row = dict(method=method, seed=folder.name,
                       success=held.safe_success.mean(), collision=held.collision_rate.mean(),
                       violation=held.violation_rate.mean(), timeout=held.timeout_rate.mean(),
                       checkpoint_mean=metrics.heldout_safe_success.mean(),
                       first=metrics.heldout_safe_success.iloc[0])
            if (folder/'difficulty.csv').exists():
                row['probe_success'] = pd.read_csv(folder/'difficulty.csv').safe_success.mean()
            rows.append(row)
    frame = pd.DataFrame(rows).set_index(['method','seed'])
    frame.to_csv(output/'per_seed.csv')
    records = []
    for method in methods[1:]:
        for metric in frame:
            pair = frame[metric].unstack('method').reindex(columns=[methods[0],method]).dropna()
            delta = pair[method]-pair[methods[0]]
            if len(delta)<2:
                continue
            half = t.ppf(.975,len(delta)-1)*delta.sem()
            records.append(dict(reference=methods[0], challenger=method, metric=metric, seeds=len(delta),
                                baseline=pair.iloc[:,0].mean(), adaptive=pair.iloc[:,1].mean(),
                                delta=delta.mean(), low=delta.mean()-half, high=delta.mean()+half))
    summary = pd.DataFrame(records)
    summary.to_csv(output/'paired.csv',index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_root', type=Path, default=Path('.'))
    parser.add_argument('--output_dir', type=Path)
    parser.add_argument('--presets', nargs='+', default=['project','paper'])
    parser.add_argument('--methods', nargs='+', default=DEFAULT_GRAPH_METHODS)
    parser.add_argument('--space_dim', type=int, default=2)
    args = parser.parse_args()
    for preset in args.presets:
        source = args.project_root/'runs'/'parallel'/preset
        dim = f'dim{args.space_dim}'
        output = (args.output_dir or args.project_root/'results'/'parallel')/preset/dim
        output.mkdir(parents=True,exist_ok=True)
        print(preset)
        compare(source/dim, output, args.methods)
        make_all_plots(str(source), args.space_dim, str(output), method_names=args.methods)
