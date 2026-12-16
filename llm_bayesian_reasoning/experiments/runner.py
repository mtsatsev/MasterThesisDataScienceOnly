from llm_bayesian_reasoning.estimators.atom_estimator import AtomEstimator
from llm_bayesian_reasoning.experiments.results_store import ResultsStore
from llm_bayesian_reasoning.pipeline.score_pool import score_pool
from llm_bayesian_reasoning.records.query_record import QueryRecord
from llm_bayesian_reasoning.retrievers.retriever import Retriever
from llm_bayesian_reasoning.retrievers.top_candidates import check_top_n


def run_experiment(
    records: list[QueryRecord],
    retriever: Retriever,
    estimators: dict[str, tuple[AtomEstimator, ResultsStore]],
    top_n: int,
) -> None:
    """
    Retrieve each query once and let every estimator score that same pool.

    Queries an estimator already has are skipped for it, and a query every
    estimator has is not retrieved at all. Each result is stored as soon as it
    is made, so an interrupted run resumes where it stopped.

    Args:
        records (list[QueryRecord]):
            The queries, in the order to run them.
        retriever (Retriever):
            The retriever that gives each query its candidate pool.
        estimators (dict[str, tuple[AtomEstimator, ResultsStore]]):
            A dictionary mapping each estimator name to the estimator and the
            store for its results.
        top_n (int):
            The pool size, at least 1.
    """
    check_top_n(top_n)
    if not estimators:
        raise ValueError("At least one estimator is needed")

    completed = {
        name: store.completed_query_ids() for name, (_, store) in estimators.items()
    }
    for record in records:
        missing = [
            name for name in estimators if record.query_id not in completed[name]
        ]
        if not missing:
            continue
        pool = retriever.retrieve(record.query, top_n)
        for name in missing:
            estimator, store = estimators[name]
            store.append(score_pool(record, pool, estimator))
