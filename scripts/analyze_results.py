#!/usr/bin/env python3
"""
Compare the estimators of one or more runs with a baseline, as thesis tables.

    uv run python scripts/analyze_results.py \
        results/e5_llama_bf16_full_a results/e5_llama_bf16_full_b

Runs may still be going: only queries that every estimator has finished are used.
Writes per_query.csv, and a structure, template and domain table as .csv and .tex.
No model is loaded.
"""

import argparse
import csv
from pathlib import Path

from llm_bayesian_reasoning.metrics.breakdown import GROUP_KEYS, structure_of
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics
from llm_bayesian_reasoning.metrics.run_loading import common_queries, load_run_metrics
from llm_bayesian_reasoning.metrics.tables import result_table, to_csv, to_latex


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("run_dirs", type=Path, nargs="+", help="The run folders.")
    parser.add_argument("--metric", default="reranked_NDCG@10")
    parser.add_argument("--baseline", default="true_false")
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    return parser.parse_args()


def _write_per_query(per_query: dict[str, list[QueryMetrics]], path: Path) -> None:
    metric_names = list(next(iter(per_query.values()))[0].metrics)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["estimator", "query_id", "structure", "template", "domain", *metric_names]
        )
        for name, rows in per_query.items():
            for row in rows:
                writer.writerow(
                    [
                        name,
                        row.query_id,
                        structure_of(row.template),
                        row.template,
                        row.domain,
                        *(row.metrics[metric] for metric in metric_names),
                    ]
                )


def main() -> None:
    arguments = _parse_arguments()

    loaded = load_run_metrics(arguments.run_dirs)
    per_query = common_queries(loaded)
    seen = {row.query_id for rows in loaded.values() for row in rows}
    first_rows = next(iter(per_query.values()))
    print(f"{len(per_query)} estimators, kept {len(first_rows)} of {len(seen)} queries")
    if arguments.metric not in first_rows[0].metrics:
        raise SystemExit(
            f"Unknown metric {arguments.metric!r}; the runs have: "
            + ", ".join(name for name in first_rows[0].metrics if "reranked" in name)
        )

    arguments.out.mkdir(parents=True, exist_ok=True)
    _write_per_query(per_query, arguments.out / "per_query.csv")
    metric = arguments.metric.removeprefix("reranked_")
    for by in GROUP_KEYS:
        table = result_table(
            per_query,
            arguments.baseline,
            arguments.metric,
            by=by,
            samples=arguments.samples,
            seed=arguments.seed,
        )
        latex = to_latex(
            table,
            caption=f"{metric} per estimator, overall and by query {by} "
            f"({len(first_rows)} queries).",
            label=f"tab:results-{by}",
        )
        (arguments.out / f"{by}.csv").write_text(to_csv(table), encoding="utf-8")
        (arguments.out / f"{by}.tex").write_text(latex + "\n", encoding="utf-8")
    print(f"Tables: {arguments.out}")


if __name__ == "__main__":
    main()
