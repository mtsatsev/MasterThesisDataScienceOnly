from pydantic import BaseModel, ConfigDict

from llm_bayesian_reasoning.metrics.ranking_metrics import (
    f1_at_k,
    ndcg_at_k,
    oracle_ranking,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from llm_bayesian_reasoning.pipeline.score_pool import QueryResult
from llm_bayesian_reasoning.records.query_record import QueryRecord

METRICS_AT_K = {
    "P": precision_at_k,
    "R": recall_at_k,
    "F1": f1_at_k,
    "NDCG": ndcg_at_k,
}


class QueryMetrics(BaseModel):
    """Every metric of one query, with the query's template and domain for grouping."""

    model_config = ConfigDict(extra="forbid")

    query_id: int
    template: str
    domain: str
    metrics: dict[str, float]


def per_query_metrics(
    results: list[QueryResult], records: list[QueryRecord], ks: list[int]
) -> list[QueryMetrics]:
    """
    Return each metric of the retrieval, reranked and oracle orders, per query.

    The keys are those of evaluate_results, which averages these rows.

    Args:
        results (list[QueryResult]):
            One result per evaluated query.
        records (list[QueryRecord]):
            The records holding the relevant entities, a superset of the results.
        ks (list[int]):
            The cutoffs, each at least 1.

    Returns:
        list[QueryMetrics]: One row per result, in results order, keyed as
            "<ordering>_<metric>@<k>" or "<ordering>_MRR".
    """
    records_by_id = {record.query_id: record for record in records}
    query_ids = set()
    rows = []
    for result in results:
        if result.query_id in query_ids:
            raise ValueError(f"Results repeat query id {result.query_id}")
        query_ids.add(result.query_id)
        if result.query_id not in records_by_id:
            raise ValueError(f"No record has query id {result.query_id}")
        record = records_by_id[result.query_id]
        relevant = record.relevant_entities

        orderings = {
            "retrieval": result.retrieved,
            "reranked": [scored.entity for scored in result.reranked],
            "oracle": oracle_ranking(result.retrieved, relevant),
        }
        metrics = {}
        for ordering, ranked in orderings.items():
            for name, metric in METRICS_AT_K.items():
                for k in ks:
                    metrics[f"{ordering}_{name}@{k}"] = metric(ranked, relevant, k)
            metrics[f"{ordering}_MRR"] = reciprocal_rank(ranked, relevant)
        rows.append(
            QueryMetrics(
                query_id=result.query_id,
                template=record.template,
                domain=record.domain,
                metrics=metrics,
            )
        )
    return rows
