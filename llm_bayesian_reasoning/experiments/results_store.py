from pathlib import Path

from llm_bayesian_reasoning.experiments.jsonl_file import append_jsonl, read_jsonl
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
        self._completed: set[int] | None = None

    def load(self) -> list[QueryResult]:
        """
        Return the stored results in the order they were appended.

        Returns:
            list[QueryResult]: The results, without a cut-off last line.
        """
        return read_jsonl(self.path, QueryResult, "result")

    def completed_query_ids(self) -> set[int]:
        """
        Return the ids of the queries that already have a stored result.

        The file is read on the first call; later appends through this store keep
        the set up to date, so no append re-reads the file.

        Returns:
            set[int]: The completed query ids.
        """
        if self._completed is None:
            self._completed = {result.query_id for result in self.load()}
        return set(self._completed)

    def append(self, result: QueryResult) -> None:
        """
        Write one result to the end of the file, after removing a cut-off last line.

        Args:
            result (QueryResult):
                The result of a query that is not stored yet.
        """
        if result.query_id in self.completed_query_ids():
            raise ValueError(f"{self.path} already has query id {result.query_id}")

        append_jsonl(self.path, [result])
        self._completed.add(result.query_id)
