import csv
import io
import unittest

from llm_bayesian_reasoning.metrics.breakdown import breakdown
from llm_bayesian_reasoning.metrics.comparison import compare
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics
from llm_bayesian_reasoning.metrics.significance import holm_adjusted
from llm_bayesian_reasoning.metrics.tables import result_table, to_csv, to_latex

METRIC = "reranked_NDCG@10"
SAMPLES = 2_000
SEED = 3
STRUCTURES = ["single", "AND", "OR", "NOT"]
TEMPLATES = ["_", "_ that are also _", "_ or _", "_ that are not _"]
DOMAINS = ["films", "books"]


def baseline_score(query_id: int) -> float:
    return 0.1 + 0.02 * (query_id % 10)


def rows(score_of) -> list[QueryMetrics]:
    """40 queries, ten per structure and twenty per domain; retrieval 0.05, oracle 0.5."""
    return [
        QueryMetrics(
            query_id=query_id,
            template=TEMPLATES[query_id % 4],
            domain=DOMAINS[query_id % 2],
            metrics={
                METRIC: score_of(query_id),
                "retrieval_NDCG@10": 0.05,
                "oracle_NDCG@10": 0.5,
            },
        )
        for query_id in range(40)
    ]


# yes_no beats the baseline by 0.2 on every query: significant everywhere.
# three_way alternates +0.05 / -0.12 within every group: mean -0.035, raw p ~0.02
# overall but ~0.1 after Holm, so not significant.
# The order is deliberately not the score order: rows keep the order given.
PER_QUERY = {
    "three_way": rows(lambda q: baseline_score(q) + (-0.12 if (q // 4) % 2 else 0.05)),
    "true_false": rows(baseline_score),
    "yes_no": rows(lambda q: baseline_score(q) + 0.2),
}


def build(by: str = "structure"):
    return result_table(
        PER_QUERY, "true_false", METRIC, by=by, samples=SAMPLES, seed=SEED
    )


TABLE = build()


def row_named(table, name):
    (row,) = [row for row in table.rows if row.name == name]
    return row


def estimator_cells(table):
    return [
        cell
        for row in table.rows
        if row.name in PER_QUERY and row.name != table.baseline
        for cell in row.deltas.values()
    ]


class TestResultTableRows(unittest.TestCase):
    def test_when_built_then_rows_are_retrieval_estimators_in_given_order_then_oracle(
        self,
    ):
        self.assertEqual(
            [row.name for row in TABLE.rows],
            ["retrieval", "three_way", "true_false", "yes_no", "oracle"],
        )

    def test_when_built_then_each_score_is_the_mean_of_its_ordering(self):
        expected = {
            "retrieval": 0.05,
            "yes_no": 0.39,
            "true_false": 0.19,
            "three_way": 0.155,
            "oracle": 0.5,
        }

        for name, score in expected.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(row_named(TABLE, name).score, score)

    def test_when_built_then_oracle_share_is_the_score_over_the_oracle_score(self):
        for row in TABLE.rows:
            with self.subTest(name=row.name):
                self.assertAlmostEqual(row.oracle_share, row.score / 0.5)

    def test_when_built_then_baseline_retrieval_and_oracle_rows_have_no_deltas(self):
        for name in ["retrieval", "true_false", "oracle"]:
            with self.subTest(name=name):
                self.assertEqual(row_named(TABLE, name).deltas, {})

    def test_when_grouped_by_structure_then_deltas_are_overall_then_each_structure(
        self,
    ):
        self.assertEqual(TABLE.groups, STRUCTURES)
        self.assertEqual(list(row_named(TABLE, "yes_no").deltas), ["all", *STRUCTURES])

    def test_when_grouped_by_domain_then_groups_are_the_domains(self):
        self.assertEqual(build("domain").groups, ["books", "films"])

    def test_when_built_then_table_records_its_metric_and_baseline(self):
        self.assertEqual((TABLE.metric, TABLE.baseline), (METRIC, "true_false"))


class TestResultTableDeltas(unittest.TestCase):
    def test_when_built_then_overall_delta_equals_compare_on_all_queries(self):
        self.assertEqual(
            row_named(TABLE, "three_way").deltas["all"].comparison,
            compare(
                PER_QUERY["three_way"],
                PER_QUERY["true_false"],
                METRIC,
                samples=SAMPLES,
                seed=SEED,
            ),
        )

    def test_when_built_then_group_deltas_equal_the_breakdown(self):
        groups = breakdown(
            PER_QUERY["three_way"],
            PER_QUERY["true_false"],
            "structure",
            METRIC,
            samples=SAMPLES,
            seed=SEED,
        )
        deltas = row_named(TABLE, "three_way").deltas

        for group in groups:
            with self.subTest(group=group.group):
                self.assertEqual(deltas[group.group].comparison, group.comparison)

    def test_when_built_then_p_values_are_holm_adjusted_over_every_cell_of_the_table(
        self,
    ):
        cells = estimator_cells(TABLE)

        self.assertEqual(len(cells), 2 * (1 + len(STRUCTURES)))
        self.assertEqual(
            [cell.p_adjusted for cell in cells],
            holm_adjusted([cell.comparison.p_value for cell in cells]),
        )

    def test_when_adjusted_p_is_below_005_then_cell_is_significant(self):
        for cell in estimator_cells(TABLE):
            with self.subTest(p=cell.p_adjusted):
                self.assertEqual(cell.significant, cell.p_adjusted < 0.05)

    def test_when_an_estimator_wins_every_query_then_every_cell_is_significant(self):
        deltas = row_named(TABLE, "yes_no").deltas

        self.assertTrue(all(cell.significant for cell in deltas.values()))

    def test_when_raw_p_is_below_005_but_adjusted_is_not_then_cell_is_not_significant(
        self,
    ):
        overall = row_named(TABLE, "three_way").deltas["all"]

        self.assertLess(overall.comparison.p_value, 0.05)
        self.assertFalse(overall.significant)


class TestResultTableErrors(unittest.TestCase):
    def test_when_baseline_is_not_an_estimator_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "'pmi'"):
            result_table(PER_QUERY, "pmi", METRIC, samples=SAMPLES)

    def test_when_metric_is_not_a_reranked_metric_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "'oracle_NDCG@10'"):
            result_table(PER_QUERY, "true_false", "oracle_NDCG@10", samples=SAMPLES)


class TestToCsvLayout(unittest.TestCase):
    def setUp(self):
        self.lines = list(csv.reader(io.StringIO(to_csv(TABLE))))

    def test_when_written_then_header_is_name_score_share_then_details_per_column(
        self,
    ):
        details = [
            "delta",
            "ci_low",
            "ci_high",
            "p",
            "p_holm",
            "wins",
            "ties",
            "losses",
        ]

        self.assertEqual(
            self.lines[0],
            ["estimator", "NDCG@10", "oracle_share"]
            + [f"{d}_{c}" for c in ["all", *STRUCTURES] for d in details],
        )

    def test_when_written_then_there_is_one_line_per_row_in_table_order(self):
        self.assertEqual(
            [line[0] for line in self.lines[1:]],
            [row.name for row in TABLE.rows],
        )


class TestToCsvValues(unittest.TestCase):
    def setUp(self):
        self.lines = {
            line["estimator"]: line
            for line in csv.DictReader(io.StringIO(to_csv(TABLE)))
        }

    def test_when_written_then_scores_have_3_decimals_and_shares_2(self):
        self.assertEqual(self.lines["yes_no"]["NDCG@10"], "0.390")
        self.assertEqual(self.lines["yes_no"]["oracle_share"], "0.78")

    def test_when_written_then_delta_and_interval_carry_a_sign(self):
        cell = row_named(TABLE, "three_way").deltas["all"].comparison
        line = self.lines["three_way"]

        self.assertEqual(line["delta_all"], "-0.035")
        self.assertEqual(self.lines["yes_no"]["delta_all"], "+0.200")
        self.assertEqual(line["ci_low_all"], f"{cell.ci_low:+.3f}")
        self.assertEqual(line["ci_high_all"], f"{cell.ci_high:+.3f}")

    def test_when_written_then_p_values_have_4_decimals_and_counts_are_integers(self):
        cell = row_named(TABLE, "three_way").deltas["NOT"]
        line = self.lines["three_way"]

        self.assertEqual(line["p_NOT"], f"{cell.comparison.p_value:.4f}")
        self.assertEqual(line["p_holm_NOT"], f"{cell.p_adjusted:.4f}")
        self.assertEqual(
            [line["wins_NOT"], line["ties_NOT"], line["losses_NOT"]], ["5", "0", "5"]
        )

    def test_when_a_row_has_no_deltas_then_its_detail_cells_are_empty(self):
        for name in ["retrieval", "true_false", "oracle"]:
            with self.subTest(name=name):
                details = list(self.lines[name].values())[3:]
                self.assertEqual(set(details), {""})


class TestToLatexLayout(unittest.TestCase):
    def setUp(self):
        self.latex = to_latex(TABLE, caption="Main results", label="tab:main")
        self.lines = self.latex.splitlines()

    def test_when_written_then_it_is_a_booktabs_table_with_caption_and_label(self):
        self.assertEqual(self.lines[0], r"\begin{table}")
        self.assertEqual(self.lines[-1], r"\end{table}")
        for line in [r"\caption{Main results}", r"\label{tab:main}", r"\toprule"]:
            with self.subTest(line=line):
                self.assertIn(line, self.lines)

    def test_when_written_then_there_is_one_left_column_and_a_right_column_per_value(
        self,
    ):
        self.assertIn(r"\begin{tabular}{lrrrrrrr}", self.lines)

    def test_when_written_then_header_names_metric_each_delta_and_oracle_share(self):
        self.assertIn(
            r"Estimator & NDCG@10 & $\Delta$ all & $\Delta$ single & $\Delta$ AND"
            r" & $\Delta$ OR & $\Delta$ NOT & Oracle share \\",
            self.lines,
        )

    def test_when_written_then_rules_separate_header_retrieval_estimators_and_oracle(
        self,
    ):
        start = self.lines.index(r"\toprule")
        body = self.lines[start : self.lines.index(r"\bottomrule") + 1]

        self.assertEqual(
            [line.split(" &")[0] for line in body],
            [
                r"\toprule",
                "Estimator",
                r"\midrule",
                "retrieval",
                r"\midrule",
                r"three\_way",
                r"true\_false (baseline)",
                r"yes\_no",
                r"\midrule",
                "oracle",
                r"\bottomrule",
            ],
        )

    def test_when_written_then_footnote_explains_the_marker_against_the_baseline(self):
        (note,) = [line for line in self.lines if "Holm" in line]

        self.assertTrue(note.startswith(r"\par"), "the note must be under the table")
        self.assertIn(r"$^{*}$", note)
        self.assertIn(r"$p < 0.05$", note)
        self.assertIn(r"true\_false", note)

    def test_when_groups_have_underscores_then_they_are_escaped(self):
        latex = to_latex(build("template"), caption="Templates", label="tab:templates")

        self.assertIn(r"$\Delta$ \_ or \_", latex)
        self.assertNotIn("$\\Delta$ _", latex)


class TestToLatexRows(unittest.TestCase):
    def setUp(self):
        self.lines = to_latex(
            TABLE, caption="Main results", label="tab:main"
        ).splitlines()

    def test_when_an_estimator_is_best_and_significant_then_cells_are_bold_and_starred(
        self,
    ):
        delta = r"\textbf{+0.200}$^{*}$"

        self.assertIn(
            rf"yes\_no & \textbf{{0.390}} & {' & '.join([delta] * 5)} & 0.78 \\",
            self.lines,
        )

    def test_when_a_delta_is_negative_and_not_significant_then_it_has_a_math_minus(
        self,
    ):
        delta = "$-$0.035"

        self.assertIn(
            rf"three\_way & 0.155 & {' & '.join([delta] * 5)} & 0.31 \\",
            self.lines,
        )

    def test_when_every_estimator_loses_then_the_smallest_loss_is_bold(self):
        per_query = {
            "true_false": rows(baseline_score),
            "yes_no": rows(lambda q: baseline_score(q) - 0.02),
            "three_way": rows(lambda q: baseline_score(q) - 0.08),
        }
        table = result_table(per_query, "true_false", METRIC, samples=SAMPLES)

        latex = to_latex(table, caption="Losses", label="tab:losses")

        self.assertIn(r"\textbf{$-$0.020}", latex)
        self.assertNotIn(r"\textbf{$-$0.080}", latex)

    def test_when_a_row_has_no_deltas_then_its_delta_cells_are_blank(self):
        blanks = " & ".join([""] * 5)

        for line in [
            rf"retrieval & 0.050 & {blanks} & 0.10 \\",
            rf"true\_false (baseline) & 0.190 & {blanks} & 0.38 \\",
            rf"oracle & 0.500 & {blanks} & 1.00 \\",
        ]:
            with self.subTest(line=line):
                self.assertIn(line, self.lines)
