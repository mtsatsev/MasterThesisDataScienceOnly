import csv
import io

from pydantic import BaseModel, ConfigDict, Field

from llm_bayesian_reasoning.metrics.breakdown import breakdown
from llm_bayesian_reasoning.metrics.comparison import Comparison, compare
from llm_bayesian_reasoning.metrics.per_query import QueryMetrics
from llm_bayesian_reasoning.metrics.significance import holm_adjusted

ALPHA = 0.05
OVERALL = "all"
REFERENCE_ROWS = ("retrieval", "oracle")
CSV_DETAILS = ["delta", "ci_low", "ci_high", "p", "p_holm", "wins", "ties", "losses"]


class DeltaCell(BaseModel):
    """One estimator against the baseline on one column of a table."""

    model_config = ConfigDict(extra="forbid")

    comparison: Comparison
    p_adjusted: float = Field(description="Holm-adjusted over every cell of the table")
    significant: bool = Field(description="Whether the adjusted p-value is below 0.05")


class TableRow(BaseModel):
    """One row of a result table: an estimator, or the retrieval or oracle order."""

    model_config = ConfigDict(extra="forbid")

    name: str
    score: float = Field(description="Mean of the metric over all queries")
    oracle_share: float = Field(description="Score divided by the oracle score")
    deltas: dict[str, DeltaCell] = Field(
        description="Comparison with the baseline, overall then per group; "
        "empty for the baseline, retrieval and oracle rows"
    )


class ResultTable(BaseModel):
    """Every estimator against one baseline, overall and per group of queries."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    baseline: str
    groups: list[str]
    rows: list[TableRow]


def _mean(rows: list[QueryMetrics], key: str) -> float:
    return sum(row.metrics[key] for row in rows) / len(rows)


def result_table(
    per_query: dict[str, list[QueryMetrics]],
    baseline: str,
    metric: str,
    by: str = "structure",
    samples: int = 10_000,
    seed: int = 0,
) -> ResultTable:
    """
    Compare every estimator with the baseline, overall and within each group.

    Rows are the retrieval order, the estimators in the order given, then the
    oracle order. All p-values of one table form one Holm family.

    Args:
        per_query (dict[str, list[QueryMetrics]]):
            Each estimator's per-query metrics, the baseline included.
        baseline (str):
            The estimator the others are compared with.
        metric (str):
            A reranked metric key, e.g. "reranked_NDCG@10".
        by (str):
            "structure", "template" or "domain".
        samples (int):
            Resamples and sign flips per comparison.
        seed (int):
            The random seed of each comparison.

    Returns:
        ResultTable: The rows, with a delta cell per column for each estimator
            other than the baseline.
    """
    if baseline not in per_query:
        raise ValueError(
            f"Baseline {baseline!r} is not among the estimators: {list(per_query)}"
        )
    if not metric.startswith("reranked_"):
        raise ValueError(f"Metric {metric!r} must be a reranked metric")
    suffix = metric.removeprefix("reranked_")
    baseline_rows = per_query[baseline]

    groups: list[str] = []
    comparisons: dict[str, dict[str, Comparison]] = {}
    for name, rows in per_query.items():
        if name == baseline:
            continue
        split = breakdown(rows, baseline_rows, by, metric, samples=samples, seed=seed)
        groups = [group.group for group in split]
        comparisons[name] = {
            OVERALL: compare(rows, baseline_rows, metric, samples=samples, seed=seed),
            **{group.group: group.comparison for group in split},
        }

    cells = [(name, column) for name, row in comparisons.items() for column in row]
    adjusted = holm_adjusted([comparisons[name][col].p_value for name, col in cells])
    deltas: dict[str, dict[str, DeltaCell]] = {name: {} for name in comparisons}
    for (name, column), p_adjusted in zip(cells, adjusted):
        deltas[name][column] = DeltaCell(
            comparison=comparisons[name][column],
            p_adjusted=p_adjusted,
            significant=p_adjusted < ALPHA,
        )

    oracle = _mean(baseline_rows, f"oracle_{suffix}")
    scores = {"retrieval": _mean(baseline_rows, f"retrieval_{suffix}")}
    scores |= {name: _mean(rows, metric) for name, rows in per_query.items()}
    scores["oracle"] = oracle
    return ResultTable(
        metric=metric,
        baseline=baseline,
        groups=groups,
        rows=[
            TableRow(
                name=name,
                score=score,
                oracle_share=score / oracle,
                deltas=deltas.get(name, {}),
            )
            for name, score in scores.items()
        ],
    )


def _metric_label(metric: str) -> str:
    return metric.removeprefix("reranked_")


def to_csv(table: ResultTable) -> str:
    """
    Write a table as CSV, with every number behind each delta for checking.

    Args:
        table (ResultTable):
            The table to write.

    Returns:
        str: A header line, then one line per row; cells of rows without deltas
            are empty.
    """
    columns = [OVERALL, *table.groups]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        ["estimator", _metric_label(table.metric), "oracle_share"]
        + [f"{detail}_{column}" for column in columns for detail in CSV_DETAILS]
    )
    for row in table.rows:
        line = [row.name, f"{row.score:.3f}", f"{row.oracle_share:.2f}"]
        for column in columns:
            if column not in row.deltas:
                line += [""] * len(CSV_DETAILS)
                continue
            cell = row.deltas[column]
            comparison = cell.comparison
            line += [
                f"{comparison.difference:+.3f}",
                f"{comparison.ci_low:+.3f}",
                f"{comparison.ci_high:+.3f}",
                f"{comparison.p_value:.4f}",
                f"{cell.p_adjusted:.4f}",
                str(comparison.wins),
                str(comparison.ties),
                str(comparison.losses),
            ]
        writer.writerow(line)
    return out.getvalue()


def _escape(text: str) -> str:
    return text.replace("_", r"\_")


def _signed(value: float) -> str:
    text = f"{value:+.3f}"
    return "$-$" + text[1:] if text.startswith("-") else text


def _bold(text: str) -> str:
    return rf"\textbf{{{text}}}"


def to_latex(table: ResultTable, caption: str, label: str) -> str:
    """
    Write a table as a booktabs LaTeX table, ready to paste into the thesis.

    The best score among the estimators and the best delta per column are bold;
    a star marks a Holm-adjusted p-value below 0.05.

    Args:
        table (ResultTable):
            The table to write.
        caption (str):
            The table caption.
        label (str):
            The label to reference the table by.

    Returns:
        str: The LaTeX source, from \\begin{table} to \\end{table}.
    """
    columns = [OVERALL, *table.groups]
    estimators = [row for row in table.rows if row.name not in REFERENCE_ROWS]
    best_score = max(f"{row.score:.3f}" for row in estimators)
    compared = [row for row in estimators if row.deltas]
    best_delta = {
        column: max(
            f"{row.deltas[column].comparison.difference:.3f}" for row in compared
        )
        for column in columns
    }

    def line(row: TableRow) -> str:
        name = _escape(row.name)
        if row.name == table.baseline:
            name += " (baseline)"
        score = f"{row.score:.3f}"
        if row in estimators and score == best_score:
            score = _bold(score)
        cells = [name, score]
        for column in columns:
            if column not in row.deltas:
                cells.append("")
                continue
            cell = row.deltas[column]
            text = _signed(cell.comparison.difference)
            if f"{cell.comparison.difference:.3f}" == best_delta[column]:
                text = _bold(text)
            if cell.significant:
                text += "$^{*}$"
            cells.append(text)
        cells.append(f"{row.oracle_share:.2f}")
        return " & ".join(cells) + r" \\"

    header = (
        " & ".join(
            ["Estimator", _escape(_metric_label(table.metric))]
            + [rf"$\Delta$ {_escape(column)}" for column in columns]
            + ["Oracle share"]
        )
        + r" \\"
    )
    footnote = (
        r"\footnotesize $^{*}$ Holm-adjusted $p < 0.05$ against "
        rf"{_escape(table.baseline)} (paired randomization test, per table)."
    )
    return "\n".join(
        [
            r"\begin{table}",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\begin{tabular}{l" + "r" * (len(columns) + 2) + "}",
            r"\toprule",
            header,
            r"\midrule",
            line(table.rows[0]),
            r"\midrule",
            *[line(row) for row in estimators],
            r"\midrule",
            line(table.rows[-1]),
            r"\bottomrule",
            r"\end{tabular}",
            footnote,
            r"\end{table}",
        ]
    )
