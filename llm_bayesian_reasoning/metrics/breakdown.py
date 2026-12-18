from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from llm_bayesian_reasoning.metrics.comparison import Comparison, compare
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics

QUEST_STRUCTURES = {
    "_": "single",
    "_ that are also _": "AND",
    "_ that are also both _ and _": "AND",
    "_ or _": "OR",
    "_ or _ or _": "OR",
    "_ that are not _": "NOT",
    "_ that are also _ but not _": "NOT",
}
STRUCTURE_ORDER = ["single", "AND", "OR", "NOT"]


def structure_of(template: str) -> str:
    """
    Return the logical structure of a QUEST template.

    A template with a negation counts as NOT even when it also has a conjunction,
    since negation is the harder operator.

    Args:
        template (str):
            One of the seven QUEST templates, e.g. "_ that are also _ but not _".

    Returns:
        str: "single", "AND", "OR" or "NOT".
    """
    if template not in QUEST_STRUCTURES:
        raise ValueError(f"Unknown QUEST template {template!r}")
    return QUEST_STRUCTURES[template]


class GroupComparison(BaseModel):
    """An estimator against a baseline on one group of queries, with the group's
    retrieval and oracle means for scale."""

    model_config = ConfigDict(extra="forbid")

    group: str
    retrieval: float
    oracle: float
    comparison: Comparison


GROUP_KEYS: dict[str, Callable[[QueryMetrics], str]] = {
    "structure": lambda row: structure_of(row.template),
    "template": lambda row: row.template,
    "domain": lambda row: row.domain,
}


def breakdown(
    rows: list[QueryMetrics],
    baseline_rows: list[QueryMetrics],
    by: str,
    metric: str,
    samples: int = 10_000,
    seed: int = 0,
) -> list[GroupComparison]:
    """
    Compare an estimator with a baseline within each group of queries.

    Structures come in the order single, AND, OR, NOT; templates and domains in
    alphabetical order; groups without queries are left out. The retrieval and
    oracle means use the metric's counterparts, e.g. "retrieval_NDCG@10" and
    "oracle_NDCG@10" for "reranked_NDCG@10".

    Args:
        rows (list[QueryMetrics]):
            The estimator's per-query metrics.
        baseline_rows (list[QueryMetrics]):
            The baseline's per-query metrics on the same queries.
        by (str):
            "structure", "template" or "domain".
        metric (str):
            A reranked metric key, e.g. "reranked_NDCG@10".
        samples (int):
            Resamples and sign flips per group comparison.
        seed (int):
            The random seed of each group comparison.

    Returns:
        list[GroupComparison]: One comparison per group.
    """
    if by not in GROUP_KEYS:
        raise ValueError(f"Unknown grouping {by!r}; use structure, template or domain")
    if not metric.startswith("reranked_"):
        raise ValueError(f"Metric {metric!r} must be a reranked metric")
    suffix = metric.removeprefix("reranked_")

    group_of = GROUP_KEYS[by]
    query_ids: dict[str, set[int]] = {}
    for row in baseline_rows:
        query_ids.setdefault(group_of(row), set()).add(row.query_id)
    if by == "structure":
        names = [name for name in STRUCTURE_ORDER if name in query_ids]
    else:
        names = sorted(query_ids)

    groups = []
    for name in names:
        ids = query_ids[name]
        baseline_group = [row for row in baseline_rows if row.query_id in ids]
        groups.append(
            GroupComparison(
                group=name,
                retrieval=sum(r.metrics[f"retrieval_{suffix}"] for r in baseline_group)
                / len(baseline_group),
                oracle=sum(r.metrics[f"oracle_{suffix}"] for r in baseline_group)
                / len(baseline_group),
                comparison=compare(
                    [row for row in rows if row.query_id in ids],
                    baseline_group,
                    metric,
                    samples=samples,
                    seed=seed,
                ),
            )
        )
    return groups
