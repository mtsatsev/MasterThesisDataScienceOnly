from pathlib import Path

from llm_bayesian_reasoning.experiments.config import ExperimentConfig
from llm_bayesian_reasoning.experiments.results_store import ResultsStore
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics, per_query_metrics
from llm_bayesian_reasoning.records.query_record import load_query_records

SHARED_SETTINGS = ["records_path", "ks"]


def load_run_metrics(run_dirs: list[Path]) -> dict[str, list[QueryMetrics]]:
    """
    Return the per-query metrics of every estimator in one or more run folders.

    Args:
        run_dirs (list[Path]):
            Folders written by run_experiments.py. Their records and cutoffs must
            match, and no estimator name may be in two of them.

    Returns:
        dict[str, list[QueryMetrics]]: The rows per estimator, in run order and
            then config order.
    """
    if not run_dirs:
        raise ValueError("No run folders were given")
    configs = []
    for run_dir in run_dirs:
        path = run_dir / "config.json"
        if not path.exists():
            raise ValueError(f"{path} does not exist")
        configs.append(
            ExperimentConfig.model_validate_json(path.read_text(encoding="utf-8"))
        )
    first = configs[0]
    for run_dir, config in zip(run_dirs, configs):
        for setting in SHARED_SETTINGS:
            if getattr(config, setting) != getattr(first, setting):
                raise ValueError(
                    f"Runs {run_dirs[0]} and {run_dir} differ in {setting}"
                )

    records = load_query_records(first.records_path)
    per_query: dict[str, list[QueryMetrics]] = {}
    origins: dict[str, Path] = {}
    for run_dir, config in zip(run_dirs, configs):
        for estimator in config.estimators:
            name = estimator.name
            if name in per_query:
                raise ValueError(
                    f"Estimator {name!r} is in both {origins[name]} and {run_dir}"
                )
            results = ResultsStore(run_dir / f"{name}.jsonl").load()
            if not results:
                raise ValueError(f"Estimator {name!r} of run {run_dir} has no results")
            per_query[name] = per_query_metrics(results, records, first.ks)
            origins[name] = run_dir
    return per_query


def common_queries(
    per_query: dict[str, list[QueryMetrics]],
) -> dict[str, list[QueryMetrics]]:
    """
    Keep only the queries that every estimator has results for.

    Args:
        per_query (dict[str, list[QueryMetrics]]):
            The rows per estimator, e.g. of runs that are still going.

    Returns:
        dict[str, list[QueryMetrics]]: The same estimators, each with its rows of
            the shared queries in their original order.
    """
    shared = set.intersection(
        *({row.query_id for row in rows} for rows in per_query.values())
    )
    if not shared:
        raise ValueError("No query has results from every estimator")
    return {
        name: [row for row in rows if row.query_id in shared]
        for name, rows in per_query.items()
    }
