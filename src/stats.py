"""Bootstrap confidence intervals over seeds (replaces "mean +- std over 3 seeds").

The unit of replication is the training seed: each seed gives one number per metric (already
averaged over 200+ evaluation episodes, so episode noise is small). We report the mean over seeds
with a 95% percentile-bootstrap interval of that mean, and for method comparisons a PAIRED
bootstrap of the per-seed difference (seed k of method A vs seed k of method B share the seed of
the layout sampler and network initialization, so pairing removes shared variance).

With few seeds percentile intervals are too narrow; use >= 10 seeds (the default of the sbatch
scripts now). Pure numpy.
"""
import numpy as np

DEFAULT_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95


def bootstrap_mean_ci(values, num_resamples=DEFAULT_RESAMPLES, confidence=DEFAULT_CONFIDENCE, seed=0):
    """Mean of per-seed values and a percentile-bootstrap interval of that mean.

    Args:
        values: array-like, shape (num_seeds,) or (num_seeds, num_points). NaN entries are dropped
            (per column for 2D input).
        num_resamples: int. Bootstrap resamples.
        confidence: float. Coverage of the interval.
        seed: int. Seed of the resampling generator (results are reproducible).

    Returns:
        (mean, low, high): floats for 1D input, np.ndarrays of shape (num_points,) for 2D input.
        NaN where there is no valid value; low == high == mean for a single seed.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 2:
        results = [bootstrap_mean_ci(values[:, column], num_resamples, confidence, seed)
                   for column in range(values.shape[1])]
        return tuple(np.array(part) for part in zip(*results)) if results else (
            np.array([]), np.array([]), np.array([]))
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean_value = float(values.mean())
    if values.size == 1:
        return mean_value, mean_value, mean_value
    generator = np.random.default_rng(seed)
    resampled_means = values[generator.integers(0, values.size, (num_resamples, values.size))].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(resampled_means, [tail, 1.0 - tail])
    return mean_value, float(low), float(high)


def paired_bootstrap_difference(values_a, values_b, num_resamples=DEFAULT_RESAMPLES,
                                confidence=DEFAULT_CONFIDENCE, seed=0):
    """Mean difference B - A over paired seeds with a bootstrap interval.

    Args:
        values_a, values_b: dict seed -> value (only seeds present and finite in BOTH are used),
            or equal-length arrays already aligned by seed.
        num_resamples, confidence, seed: see bootstrap_mean_ci.

    Returns:
        (mean_difference, low, high, num_pairs). The difference is significant at the chosen
        level if the interval excludes 0.
    """
    if isinstance(values_a, dict):
        common = sorted(set(values_a) & set(values_b))
        values_a = np.array([values_a[key] for key in common], dtype=float)
        values_b = np.array([values_b[key] for key in common], dtype=float)
    differences = np.asarray(values_b, dtype=float) - np.asarray(values_a, dtype=float)
    differences = differences[~np.isnan(differences)]
    mean_value, low, high = bootstrap_mean_ci(differences, num_resamples, confidence, seed)
    return mean_value, low, high, int(differences.size)


def format_ci(mean_value, low, high, digits=2):
    """Args:
        mean_value, low, high: floats from bootstrap_mean_ci.
        digits: int. Decimal places.

    Returns:
        str like "0.62 [0.55, 0.69]", just "0.62" for a single seed, "--" if undefined.
    """
    if mean_value is None or np.isnan(mean_value):
        return "--"
    if np.isclose(low, high) and np.isclose(low, mean_value):
        return f"{mean_value:.{digits}f}"
    return f"{mean_value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def format_difference(mean_value, low, high, digits=2):
    """Args:
        mean_value, low, high: floats from paired_bootstrap_difference.
        digits: int. Decimal places.

    Returns:
        str like "+0.12 [+0.03, +0.21]*" ("*" when the interval excludes 0), "--" if undefined.
    """
    if mean_value is None or np.isnan(mean_value):
        return "--"
    marker = "*" if (low > 0 or high < 0) else ""
    return f"{mean_value:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]{marker}"
