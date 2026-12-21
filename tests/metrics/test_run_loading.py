import tempfile
import unittest
from pathlib import Path
from typing import Any

from llm_bayesian_reasoning.experiments.config import ExperimentConfig
from llm_bayesian_reasoning.experiments.results_store import ResultsStore
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics, per_query_metrics
from llm_bayesian_reasoning.metrics.run_loading import (
    common_queries,
    load_run_metrics,
)
from llm_bayesian_reasoning.pipeline.score_pool import QueryResult
from llm_bayesian_reasoning.ranking.rerank import ScoredCandidate
from llm_bayesian_reasoning.records.atoms import Atom
from llm_bayesian_reasoning.records.query_record import QueryRecord

BOOK = Atom(name="a0", text="{X} is a book", negated_text="{X} is not a book")
RECORDS = [
    QueryRecord(
        query_id=query_id,
        query=f"Query {query_id}",
        atoms=[BOOK],
        formula="(a0)",
        relevant_entities=["B"],
        template="_",
        domain="books",
    )
    for query_id in [1, 2, 3]
]


def result(query_id: int, reranked: list[str]) -> QueryResult:
    return QueryResult(
        query_id=query_id,
        retrieved=sorted(reranked),
        reranked=[
            ScoredCandidate(
                entity=entity,
                probability=1 - position / 10,
                atom_probabilities={"a0": 1 - position / 10},
            )
            for position, entity in enumerate(reranked)
        ],
        content_free_scores={"a0": 0.5},
    )


def metrics_row(query_id: int) -> QueryMetrics:
    return QueryMetrics(
        query_id=query_id, template="_", domain="books", metrics={"m": 0.5}
    )


class RunFolders(unittest.TestCase):
    """Writes run folders shaped like those of run_experiments.py."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.records_path = self.root / "records.jsonl"
        self.records_path.write_text(
            "".join(record.model_dump_json() + "\n" for record in RECORDS),
            encoding="utf-8",
        )

    def make_run(
        self,
        name: str,
        results: dict[str, list[QueryResult]],
        **changes: Any,
    ) -> Path:
        fields = {
            "name": name,
            "records_path": str(self.records_path),
            "output_dir": str(self.root / "results"),
            "retriever": {"kind": "e5", "index_path": "index/e5"},
            "top_n": 2,
            "ks": [1, 10],
            "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "estimators": [
                {"name": estimator, "kind": estimator} for estimator in results
            ],
        }
        fields.update(changes)
        config = ExperimentConfig(**fields)
        config.run_dir.mkdir(parents=True)
        (config.run_dir / "config.json").write_text(
            config.model_dump_json(), encoding="utf-8"
        )
        for estimator, estimator_results in results.items():
            store = ResultsStore(config.run_dir / f"{estimator}.jsonl")
            for query_result in estimator_results:
                store.append(query_result)
        return config.run_dir


class TestLoadRunMetricsMerge(RunFolders):
    def test_when_two_runs_are_loaded_then_estimators_come_in_run_then_config_order(
        self,
    ):
        run_a = self.make_run(
            "a", {"yes_no": [result(1, ["A", "B"])], "true_false": [result(1, ["B"])]}
        )
        run_b = self.make_run("b", {"three_way": [result(1, ["B", "A"])]})

        per_query = load_run_metrics([run_a, run_b])

        self.assertEqual(list(per_query), ["yes_no", "true_false", "three_way"])

    def test_when_loaded_then_rows_are_the_per_query_metrics_of_the_stored_results(
        self,
    ):
        results = [result(2, ["A", "B"]), result(1, ["B", "A"])]
        run = self.make_run("a", {"yes_no": results}, ks=[2])

        per_query = load_run_metrics([run])

        self.assertEqual(per_query["yes_no"], per_query_metrics(results, RECORDS, [2]))


class TestLoadRunMetricsErrors(RunFolders):
    def test_when_a_folder_has_no_config_then_error_names_the_file(self):
        missing = self.root / "results" / "missing"

        with self.assertRaisesRegex(ValueError, "missing/config.json"):
            load_run_metrics([missing])

    def test_when_two_runs_have_the_same_estimator_then_error_names_it_and_both_runs(
        self,
    ):
        run_a = self.make_run("a", {"yes_no": [result(1, ["A"])]})
        run_b = self.make_run("b", {"yes_no": [result(1, ["A"])]})

        with self.assertRaisesRegex(ValueError, r"'yes_no'.*results/a.*results/b"):
            load_run_metrics([run_a, run_b])

    def test_when_runs_differ_in_records_or_ks_then_error_names_the_setting(self):
        other_records = self.root / "other.jsonl"
        other_records.write_text(self.records_path.read_text(encoding="utf-8"))
        changes = {
            "records_path": {"records_path": str(other_records)},
            "ks": {"ks": [5]},
        }
        run_a = self.make_run("a", {"yes_no": [result(1, ["A"])]})

        for setting, change in changes.items():
            with self.subTest(setting=setting):
                run_b = self.make_run(
                    f"b_{setting}", {"three_way": [result(1, ["A"])]}, **change
                )
                with self.assertRaisesRegex(ValueError, setting):
                    load_run_metrics([run_a, run_b])

    def test_when_an_estimator_has_no_results_then_error_names_it_and_its_run(self):
        run = self.make_run("a", {"yes_no": [result(1, ["A"])], "three_way": []})

        with self.assertRaisesRegex(ValueError, r"'three_way'.*results/a"):
            load_run_metrics([run])

    def test_when_no_runs_are_given_then_error_says_so(self):
        with self.assertRaisesRegex(ValueError, "No run folders"):
            load_run_metrics([])


class TestCommonQueries(unittest.TestCase):
    def test_when_estimators_cover_different_queries_then_only_shared_ones_remain(
        self,
    ):
        per_query = {
            "yes_no": [metrics_row(3), metrics_row(1), metrics_row(2)],
            "three_way": [metrics_row(1), metrics_row(3)],
        }

        common = common_queries(per_query)

        self.assertEqual(
            {name: [row.query_id for row in rows] for name, rows in common.items()},
            {"yes_no": [3, 1], "three_way": [1, 3]},
        )

    def test_when_every_estimator_has_every_query_then_rows_are_unchanged(self):
        per_query = {
            "yes_no": [metrics_row(1), metrics_row(2)],
            "three_way": [metrics_row(2), metrics_row(1)],
        }

        self.assertEqual(common_queries(per_query), per_query)

    def test_when_estimators_share_no_query_then_error_says_so(self):
        per_query = {"yes_no": [metrics_row(1)], "three_way": [metrics_row(2)]}

        with self.assertRaisesRegex(ValueError, "No query has results from every"):
            common_queries(per_query)
