from pathlib import Path

from pydantic import ValidationError

from llm_bayesian_reasoning.pipeline.score_pool import QueryResult


class ResultsStore:
    """The results of one estimator in one run, as one JSON line per query."""

    def __init__(self, path: Path):
        """
        Args:
            path (Path):
                The JSON Lines file, created on the first append.
        """
        self.path = path

    def _complete_lines(self) -> list[str]:
        """Return every line that ends in a newline; a cut-off last line is left out."""
        if not self.path.exists():
            return []
        return self.path.read_text(encoding="utf-8").split("\n")[:-1]

    def load(self) -> list[QueryResult]:
        """
        Return the stored results in the order they were appended.

        Returns:
            list[QueryResult]: The results, without a cut-off last line.
        """
        results = []
        for line_number, line in enumerate(self._complete_lines(), start=1):
            try:
                results.append(QueryResult.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(
                    f"{self.path}: invalid result on line {line_number}"
                ) from exc
        return results

    def completed_query_ids(self) -> set[int]:
        """
        Return the ids of the queries that already have a stored result.

        Returns:
            set[int]: The completed query ids.
        """
        return {result.query_id for result in self.load()}

    def append(self, result: QueryResult) -> None:
        """
        Write one result to the end of the file, after removing a cut-off last line.

        Args:
            result (QueryResult):
                The result of a query that is not stored yet.
        """
        if result.query_id in self.completed_query_ids():
            raise ValueError(f"{self.path} already has query id {result.query_id}")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            if not text.endswith("\n"):
                self.path.write_text(text[: text.rfind("\n") + 1], encoding="utf-8")
        with self.path.open("a", encoding="utf-8") as file:
            file.write(result.model_dump_json() + "\n")
