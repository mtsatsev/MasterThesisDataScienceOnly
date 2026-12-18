from pydantic import BaseModel, ConfigDict, Field

from llm_bayesian_reasoning.metrics.per_query import QueryMetrics
from llm_bayesian_reasoning.metrics.significance import (
    paired_bootstrap_interval,
    paired_randomization_test,
)


class Comparison(BaseModel):
    """One estimator against a baseline on one metric, paired per query."""

    model_config = ConfigDict(extra="forbid")

    n: int = Field(description="Number of queries compared")
    mean: float = Field(description="Mean score of the estimator")
    baseline_mean: float = Field(description="Mean score of the baseline")
    difference: float = Field(
        description="Mean difference between estimator and baseline"
    )
    ci_low: float = Field(
        description="Lower bound of the 95% confidence interval for the difference"
    )
    ci_high: float = Field(
        description="Upper bound of the 95% confidence interval for the difference"
    )
    p_value: float = Field(description="Raw p-value from the paired randomization test")
    wins: int = Field(
        description="Number of queries where the estimator outperformed the baseline"
    )
    ties: int = Field(
        description="Number of queries where the estimator and baseline tied"
    )
    losses: int = Field(
        description="Number of queries where the estimator underperformed the baseline"
    )


def _rows_by_query(rows: list[QueryMetrics], side: str) -> dict[int, QueryMetrics]:
    """Return the rows keyed by query id, rejecting a repeated query."""
    by_query = {}
    for row in rows:
        if row.query_id in by_query:
            raise ValueError(f"{side} rows repeat query id {row.query_id}")
        by_query[row.query_id] = row
    return by_query


def compare(
    rows: list[QueryMetrics],
    baseline_rows: list[QueryMetrics],
    metric: str,
    samples: int = 10_000,
    seed: int = 0,
) -> Comparison:
    """
    Compare an estimator with a baseline on one metric, query by query.

    Rows are paired by query id and taken in ascending query id order, so the
    bootstrap interval and the randomization p-value do not depend on the order
    the rows were loaded in. The p-value is raw; adjust it across a table with
    holm_adjusted.

    Args:
        rows (list[QueryMetrics]):
            The estimator's per-query metrics.
        baseline_rows (list[QueryMetrics]):
            The baseline's per-query metrics on the same queries.
        metric (str):
            The metric key, e.g. "reranked_NDCG@10".
        samples (int):
            Resamples for the interval and sign flips for the p-value.
        seed (int):
            The random seed for both.

    Returns:
        Comparison: Means, their difference with a 95% interval, the p-value,
            and per-query wins, ties and losses.
    """
    ours = _rows_by_query(rows, "Estimator")
    theirs = _rows_by_query(baseline_rows, "Baseline")
    if set(ours) != set(theirs):
        raise ValueError(
            f"Query ids on only one side: {sorted(set(ours) ^ set(theirs))}"
        )
    if not ours:
        raise ValueError("There are no queries to compare")
    query_ids = sorted(ours)
    for query_id in query_ids:
        if (
            metric not in ours[query_id].metrics
            or metric not in theirs[query_id].metrics
        ):
            raise ValueError(f"Unknown metric {metric!r}")

    scores = [ours[query_id].metrics[metric] for query_id in query_ids]
    baseline = [theirs[query_id].metrics[metric] for query_id in query_ids]
    differences = [score - other for score, other in zip(scores, baseline)]
    ci_low, ci_high = paired_bootstrap_interval(differences, samples=samples, seed=seed)
    return Comparison(
        n=len(query_ids),
        mean=sum(scores) / len(scores),
        baseline_mean=sum(baseline) / len(baseline),
        difference=sum(differences) / len(differences),
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=paired_randomization_test(scores, baseline, samples=samples, seed=seed),
        wins=sum(difference > 0 for difference in differences),
        ties=sum(difference == 0 for difference in differences),
        losses=sum(difference < 0 for difference in differences),
    )
