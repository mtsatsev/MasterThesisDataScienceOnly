import unittest

from llm_bayesian_reasoning.metrics.breakdown import breakdown, structure_of
from llm_bayesian_reasoning.metrics.comparison import compare
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics

METRIC = "reranked_NDCG@10"
TEMPLATES = {
    "_": "single",
    "_ that are also _": "AND",
    "_ that are also both _ and _": "AND",
    "_ or _": "OR",
    "_ or _ or _": "OR",
    "_ that are not _": "NOT",
    "_ that are also _ but not _": "NOT",
}


def row(
    query_id: int,
    template: str,
    domain: str,
    reranked: float,
    retrieval: float = 0.2,
    oracle: float = 0.8,
) -> QueryMetrics:
    return QueryMetrics(
        query_id=query_id,
        template=template,
        domain=domain,
        metrics={
            METRIC: reranked,
            "retrieval_NDCG@10": retrieval,
            "oracle_NDCG@10": oracle,
        },
    )


# (query id, template, domain, estimator score, baseline score, retrieval, oracle)
QUERIES = [
    (1, "_", "films", 0.5, 0.4, 0.3, 0.9),
    (2, "_ or _", "books", 0.3, 0.3, 0.1, 0.5),
    (3, "_ or _ or _", "films", 0.6, 0.2, 0.2, 0.7),
    (4, "_ that are not _", "plants", 0.1, 0.3, 0.0, 0.4),
    (5, "_ that are also _", "books", 0.7, 0.5, 0.4, 1.0),
    (6, "_ that are also _ but not _", "animals", 0.4, 0.2, 0.2, 0.6),
]
ROWS = [row(q, t, d, est, ret, ora) for q, t, d, est, _, ret, ora in QUERIES]
BASELINE = [row(q, t, d, base, ret, ora) for q, t, d, _, base, ret, ora in QUERIES]


class TestStructureOf(unittest.TestCase):
    def test_when_a_quest_template_is_given_then_its_structure_is_returned(self):
        for template, structure in TEMPLATES.items():
            with self.subTest(template=template):
                self.assertEqual(structure_of(template), structure)

    def test_when_a_template_is_unknown_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "'_ xor _'"):
            structure_of("_ xor _")


class TestBreakdownGroups(unittest.TestCase):
    def test_when_grouped_by_structure_then_groups_are_single_and_or_not(self):
        groups = breakdown(ROWS, BASELINE, "structure", METRIC)

        self.assertEqual([g.group for g in groups], ["single", "AND", "OR", "NOT"])

    def test_when_a_structure_has_no_queries_then_it_is_left_out(self):
        groups = breakdown(ROWS[1:], BASELINE[1:], "structure", METRIC)

        self.assertEqual([g.group for g in groups], ["AND", "OR", "NOT"])

    def test_when_grouped_by_template_then_templates_are_alphabetical(self):
        groups = breakdown(ROWS, BASELINE, "template", METRIC)

        self.assertEqual(
            [g.group for g in groups], sorted({query[1] for query in QUERIES})
        )

    def test_when_grouped_by_domain_then_domains_are_alphabetical(self):
        groups = breakdown(ROWS, BASELINE, "domain", METRIC)

        self.assertEqual(
            [g.group for g in groups], ["animals", "books", "films", "plants"]
        )

    def test_when_grouped_then_each_group_holds_only_its_own_queries(self):
        groups = {g.group: g for g in breakdown(ROWS, BASELINE, "structure", METRIC)}

        self.assertEqual(
            {name: group.comparison.n for name, group in groups.items()},
            {"single": 1, "AND": 1, "OR": 2, "NOT": 2},
        )


class TestBreakdownValues(unittest.TestCase):
    def test_when_grouped_then_each_comparison_equals_compare_on_that_group(self):
        groups = {
            g.group: g
            for g in breakdown(ROWS, BASELINE, "domain", METRIC, samples=300, seed=5)
        }
        film_ids = {1, 3}

        self.assertEqual(
            groups["films"].comparison,
            compare(
                [r for r in ROWS if r.query_id in film_ids],
                [r for r in BASELINE if r.query_id in film_ids],
                METRIC,
                samples=300,
                seed=5,
            ),
        )

    def test_when_grouped_then_retrieval_and_oracle_are_the_group_means(self):
        groups = {g.group: g for g in breakdown(ROWS, BASELINE, "structure", METRIC)}

        self.assertAlmostEqual(groups["OR"].retrieval, (0.1 + 0.2) / 2)
        self.assertAlmostEqual(groups["OR"].oracle, (0.5 + 0.7) / 2)

    def test_when_another_metric_is_asked_then_its_counterparts_are_used(self):
        rows = [
            QueryMetrics(
                query_id=1,
                template="_",
                domain="films",
                metrics={"reranked_MRR": 0.5, "retrieval_MRR": 0.25, "oracle_MRR": 1.0},
            )
        ]

        (group,) = breakdown(rows, rows, "structure", "reranked_MRR")

        self.assertEqual((group.retrieval, group.oracle), (0.25, 1.0))


class TestBreakdownErrors(unittest.TestCase):
    def test_when_grouping_is_unknown_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "'length'"):
            breakdown(ROWS, BASELINE, "length", METRIC)

    def test_when_the_metric_is_not_a_reranked_metric_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "'retrieval_NDCG@10'"):
            breakdown(ROWS, BASELINE, "structure", "retrieval_NDCG@10")

    def test_when_a_template_is_unknown_then_error_names_it(self):
        rows = [row(9, "_ xor _", "films", 0.5)]

        with self.assertRaisesRegex(ValueError, "'_ xor _'"):
            breakdown(rows, rows, "structure", METRIC)
