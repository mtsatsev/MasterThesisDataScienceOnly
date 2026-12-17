from llm_bayesian_reasoning.metrics.per_query import per_query_metrics
from llm_bayesian_reasoning.pipeline.score_pool import QueryResult
from llm_bayesian_reasoning.records.query_record import QueryRecord


def evaluate_results(
    results: list[QueryResult], records: list[QueryRecord], ks: list[int]
) -> dict[str, float]:
    """
    Return each metric of the retrieval, reranked and oracle orders, averaged.

    Args:
        results (list[QueryResult]):
            One result per evaluated query.
        records (list[QueryRecord]):
            The records holding the relevant entities, a superset of the results.
        ks (list[int]):
            The cutoffs, each at least 1.

    Returns:
        dict[str, float]: The mean of each metric over the results, keyed as
            "<ordering>_<metric>@<k>" or "<ordering>_MRR".
    """
    if not ks:
        raise ValueError("At least one cutoff is needed")
    for k in ks:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
    if not results:
        raise ValueError("There are no results to evaluate")

    rows = per_query_metrics(results, records, ks)
    return {
        key: sum(row.metrics[key] for row in rows) / len(rows)
        for key in rows[0].metrics
    }
