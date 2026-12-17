import unittest

from pydantic import ValidationError

from llm_bayesian_reasoning.metrics.evaluate_results import evaluate_results
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics, per_query_metrics
from llm_bayesian_reasoning.pipeline.score_pool import QueryResult
from llm_bayesian_reasoning.ranking.rerank import ScoredCandidate
from llm_bayesian_reasoning.records.atoms import Atom
from llm_bayesian_reasoning.records.query_record import QueryRecord

BOOK = Atom(name="a0", text="{X} is a book", negated_text="{X} is not a book")


def record(
    query_id: int, relevant: list[str], template: str = "_", domain: str = "books"
) -> QueryRecord:
    return QueryRecord(
        query_id=query_id,
        query=f"Query {query_id}",
        atoms=[BOOK],
        formula="(a0)",
        relevant_entities=relevant,
        template=template,
        domain=domain,
    )


def result(query_id: int, retrieved: list[str], reranked: list[str]) -> QueryResult:
    return QueryResult(
        query_id=query_id,
        retrieved=retrieved,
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


RECORDS = [
    record(1, ["B", "D", "X"], template="_ or _", domain="films"),
    record(2, ["Q"], template="_ that are not _", domain="plants"),
    record(3, ["Z"]),
]
RESULTS = [
    result(1, ["A", "B", "C", "D"], ["D", "A", "B", "C"]),
    result(2, ["P", "Q"], ["P", "Q"]),
    result(3, [], []),
]


class TestPerQueryMetricsRows(unittest.TestCase):
    def test_when_results_are_given_then_there_is_one_row_per_result_in_order(self):
        rows = per_query_metrics([RESULTS[1], RESULTS[0]], RECORDS, [1, 10])

        self.assertEqual([row.query_id for row in rows], [2, 1])

    def test_when_a_row_is_made_then_it_carries_the_query_template_and_domain(self):
        rows = per_query_metrics(RESULTS[:2], RECORDS, [1])

        self.assertEqual(
            [(row.template, row.domain) for row in rows],
            [("_ or _", "films"), ("_ that are not _", "plants")],
        )

    def test_when_there_are_no_results_then_there_are_no_rows(self):
        self.assertEqual(per_query_metrics([], RECORDS, [1]), [])


class TestPerQueryMetricsMatchAverages(unittest.TestCase):
    def test_when_a_row_is_made_then_it_has_the_same_metrics_as_the_averages(self):
        (row,) = per_query_metrics(RESULTS[:1], RECORDS, [1, 10])

        self.assertEqual(
            set(row.metrics), set(evaluate_results(RESULTS[:1], RECORDS, [1, 10]))
        )

    def test_when_one_query_is_given_then_its_row_equals_its_average(self):
        (row,) = per_query_metrics(RESULTS[:1], RECORDS, [1, 3])

        self.assertEqual(row.metrics, evaluate_results(RESULTS[:1], RECORDS, [1, 3]))

    def test_when_rows_are_averaged_then_they_equal_the_evaluated_averages(self):
        rows = per_query_metrics(RESULTS, RECORDS, [1, 3, 10])
        averages = evaluate_results(RESULTS, RECORDS, [1, 3, 10])

        for key, average in averages.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(
                    sum(row.metrics[key] for row in rows) / len(rows), average
                )

    def test_when_a_query_retrieved_nothing_then_its_row_is_zero(self):
        rows = per_query_metrics(RESULTS, RECORDS, [1])

        self.assertEqual(set(rows[2].metrics.values()), {0.0})


class TestPerQueryMetricsErrors(unittest.TestCase):
    def test_when_a_result_has_no_record_then_error_names_the_query(self):
        with self.assertRaisesRegex(ValueError, "query id 9"):
            per_query_metrics([result(9, ["A"], ["A"])], RECORDS, [1])

    def test_when_a_query_has_two_results_then_error_names_the_query(self):
        with self.assertRaisesRegex(ValueError, "query id 1"):
            per_query_metrics([RESULTS[0], RESULTS[0]], RECORDS, [1])

    def test_when_a_cutoff_is_below_one_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "k.*0"):
            per_query_metrics(RESULTS, RECORDS, [0])


class TestQueryMetricsModel(unittest.TestCase):
    def test_when_a_row_is_written_to_json_then_reading_it_back_gives_an_equal_row(
        self,
    ):
        (row,) = per_query_metrics(RESULTS[:1], RECORDS, [1])

        self.assertEqual(QueryMetrics.model_validate_json(row.model_dump_json()), row)

    def test_when_a_row_has_an_unknown_field_then_error_names_it(self):
        with self.assertRaisesRegex(ValidationError, "estimator"):
            QueryMetrics(
                query_id=1, template="_", domain="books", metrics={}, estimator="x"
            )
