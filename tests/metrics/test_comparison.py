import unittest

from pydantic import ValidationError

from llm_bayesian_reasoning.metrics.comparison import Comparison, compare
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics
from llm_bayesian_reasoning.metrics.significance import (
    paired_bootstrap_interval,
    paired_randomization_test,
)

METRIC = "reranked_NDCG@10"


def row(query_id: int, ndcg: float, mrr: float = 0.5) -> QueryMetrics:
    return QueryMetrics(
        query_id=query_id,
        template="_",
        domain="books",
        metrics={METRIC: ndcg, "reranked_MRR": mrr},
    )


# Per query (ids 1-4): estimator 0.5, 0.3, 0.4, 0.2 vs baseline 0.4, 0.3, 0.1, 0.3.
# Differences 0.1, 0.0, 0.3, -0.1: two wins, one tie, one loss.
ESTIMATOR = [row(1, 0.5), row(2, 0.3), row(3, 0.4), row(4, 0.2, mrr=1.0)]
BASELINE = [row(1, 0.4), row(2, 0.3), row(3, 0.1), row(4, 0.3)]
DIFFERENCES = [0.1, 0.0, 0.3, -0.1]


class TestCompareMatchesQueries(unittest.TestCase):
    def test_when_rows_come_in_another_order_then_the_comparison_is_the_same(self):
        self.assertEqual(
            compare(list(reversed(ESTIMATOR)), BASELINE, METRIC),
            compare(ESTIMATOR, list(reversed(BASELINE)), METRIC),
        )

    def test_when_rows_are_compared_then_each_query_is_paired_with_itself(self):
        comparison = compare(ESTIMATOR, list(reversed(BASELINE)), METRIC)

        self.assertEqual(
            (comparison.wins, comparison.ties, comparison.losses), (2, 1, 1)
        )

    def test_when_a_query_is_missing_from_one_side_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "4"):
            compare(ESTIMATOR, BASELINE[:3], METRIC)

    def test_when_a_query_appears_twice_on_one_side_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "query id 2"):
            compare(ESTIMATOR + [row(2, 0.9)], BASELINE + [row(5, 0.1)], METRIC)


class TestCompareSummary(unittest.TestCase):
    def test_when_rows_are_compared_then_means_and_difference_are_reported(self):
        comparison = compare(ESTIMATOR, BASELINE, METRIC)

        self.assertEqual(comparison.n, 4)
        self.assertAlmostEqual(comparison.mean, 0.35)
        self.assertAlmostEqual(comparison.baseline_mean, 0.275)
        self.assertAlmostEqual(comparison.difference, 0.075)

    def test_when_rows_are_compared_then_wins_ties_and_losses_are_counted(self):
        comparison = compare(ESTIMATOR, BASELINE, METRIC)

        self.assertEqual(
            (comparison.wins, comparison.ties, comparison.losses), (2, 1, 1)
        )

    def test_when_rows_are_compared_then_the_interval_bootstraps_the_differences(
        self,
    ):
        comparison = compare(ESTIMATOR, BASELINE, METRIC, samples=500, seed=4)
        low, high = paired_bootstrap_interval(DIFFERENCES, samples=500, seed=4)

        self.assertAlmostEqual(comparison.ci_low, low)
        self.assertAlmostEqual(comparison.ci_high, high)

    def test_when_rows_are_compared_then_p_comes_from_the_randomization_test(self):
        comparison = compare(ESTIMATOR, BASELINE, METRIC, samples=500, seed=4)

        self.assertEqual(
            comparison.p_value,
            paired_randomization_test(
                [0.5, 0.3, 0.4, 0.2], [0.4, 0.3, 0.1, 0.3], samples=500, seed=4
            ),
        )

    def test_when_another_metric_is_asked_then_it_is_the_one_compared(self):
        comparison = compare(ESTIMATOR, BASELINE, "reranked_MRR")

        self.assertAlmostEqual(comparison.difference, 0.125)
        self.assertEqual(
            (comparison.wins, comparison.ties, comparison.losses), (1, 3, 0)
        )

    def test_when_no_seed_is_given_then_the_comparison_is_reproducible(self):
        self.assertEqual(
            compare(ESTIMATOR, BASELINE, METRIC), compare(ESTIMATOR, BASELINE, METRIC)
        )


class TestCompareErrors(unittest.TestCase):
    def test_when_the_metric_is_unknown_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "reranked_NDCG@99"):
            compare(ESTIMATOR, BASELINE, "reranked_NDCG@99")

    def test_when_there_are_no_rows_then_error_is_raised(self):
        with self.assertRaisesRegex(ValueError, "no"):
            compare([], [], METRIC)


class TestComparisonModel(unittest.TestCase):
    def test_when_a_comparison_is_written_to_json_then_it_reads_back_equal(self):
        comparison = compare(ESTIMATOR, BASELINE, METRIC)

        self.assertEqual(
            Comparison.model_validate_json(comparison.model_dump_json()), comparison
        )

    def test_when_a_comparison_has_an_unknown_field_then_error_names_it(self):
        fields = compare(ESTIMATOR, BASELINE, METRIC).model_dump()

        with self.assertRaisesRegex(ValidationError, "adjusted"):
            Comparison(**fields, adjusted=0.1)
