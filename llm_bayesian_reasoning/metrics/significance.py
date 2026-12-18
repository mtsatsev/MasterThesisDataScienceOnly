import numpy as np


def paired_bootstrap_interval(
    differences: list[float],
    samples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """
    Return a percentile bootstrap confidence interval for the mean difference.

    The queries are resampled with replacement; the interval holds the middle
    `confidence` share of the resampled means, with an equal tail on each side.
    The fixed seed makes the same differences always give the same interval.

    Args:
        differences (list[float]):
            The per-query differences, e.g. estimator minus baseline.
        samples (int):
            How many resamples to draw, at least 1.
        confidence (float):
            The interval's coverage, strictly between 0 and 1.
        seed (int):
            The random seed.

    Returns:
        tuple[float, float]: The lower and upper end of the interval.
    """
    if not differences:
        raise ValueError("There are no differences to resample")
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")

    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    resampled = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[resampled].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def paired_randomization_test(
    first: list[float],
    second: list[float],
    samples: int = 10_000,
    seed: int = 0,
) -> float:
    """
    Return the two-sided p-value that two paired score lists differ by chance.

    Under the null hypothesis each query's difference is as likely to have the
    opposite sign, so the signs are flipped at random `samples` times; the
    p-value is the share of flips whose mean difference is at least as far from
    zero as the observed one, counting the observed one too so it is never 0.

    Args:
        first (list[float]):
            The per-query scores of one system.
        second (list[float]):
            The scores of the other system on the same queries, in the same order.
        samples (int):
            How many random sign flips to draw, at least 1.
        seed (int):
            The random seed.

    Returns:
        float: The p-value, in (0, 1].
    """
    if len(first) != len(second):
        raise ValueError(
            f"Got {len(first)} and {len(second)} scores; they must be paired per query"
        )
    if not first:
        raise ValueError("There are no queries to compare")
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")

    differences = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(samples, len(differences)))
    flipped = np.abs((signs * differences).mean(axis=1))
    extreme = np.count_nonzero(flipped >= observed)
    return float((extreme + 1) / (samples + 1))
