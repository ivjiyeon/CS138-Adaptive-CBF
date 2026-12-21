"""Inspect stage decisions using only training-distribution curriculum.csv files."""
import argparse
from pathlib import Path

import pandas as pd

from src.curricula.staged import TIERS


def summarize(path):
    history = pd.read_csv(path)
    if 'review_count' not in history:
        raise ValueError(f'{path} has no complete review batches. Use V2 or later.')
    # The same last review is logged at every PPO update until the next one.
    reviews = history.loc[history.review_count.diff() > 0].copy()
    if reviews.empty:
        raise ValueError(f'No completed reviews in {path}')
    if reviews.review_count.tolist() != list(range(1, len(reviews)+1)):
        raise ValueError(f'Incomplete sequence of reviews in {path}')
    run = dict(preset=path.parents[3].name, seed=path.parent.name,
               variant=int(history.variant_id.iloc[0]))
    transitions = reviews.stage - reviews.review_stage
    summary = dict(**run, reviews=len(reviews), promotions=int((transitions>0).sum()),
                   rollbacks=int((transitions<0).sum()), last_stage=int(history.stage.iloc[-1]))
    for stage in range(1,5):
        summary[f'first_stage_{stage}'] = history.loc[history.stage == stage,'step'].min()
    # Diagnostic counts compare each single review with the original V4 rule.
    # Multiple conditions may fail together. They are not disjoint counts.
    tiers = TIERS
    gates = []
    for tier, group in reviews.groupby('review_tier'):
        gates.append(dict(**run, tier=tiers[int(tier)], reviews=len(group),
                          mean_timeout=group.review_timeout.mean(),
                          mean_safe_success=group.review_safe_success.mean(),
                          timeout_failures=(group.review_timeout>.20).sum(),
                          competence_failures=(group.competence<.75).sum(),
                          success_failures=(group.review_safe_success<.65).sum(),
                          violation_failures=(group.review_violation_rate>.20).sum(),
                          intervention_failures=(group.review_intervention_magnitude>.05).sum()))
    return summary, gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dimensions', nargs='+', type=Path, help='One or more dim2 directories')
    parser.add_argument('--output', type=Path, default=Path('results/calibration'))
    args = parser.parse_args()
    runs, gates = [], []
    for directory in args.dimensions:
        paths = sorted((directory/'cbf_adaptive').glob('seed*/curriculum.csv'))
        if not paths:
            parser.error(f'No adaptive curriculum logs under {directory}')
        for path in paths:
            run, rows = summarize(path)
            runs.append(run)
            gates.extend(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(runs)
    table.to_csv(args.output/'progression.csv', index=False)
    pd.DataFrame(gates).to_csv(args.output/'v4_threshold_checks.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
