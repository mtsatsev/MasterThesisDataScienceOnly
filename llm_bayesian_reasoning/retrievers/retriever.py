from typing import Protocol

from llm_bayesian_reasoning.estimators.atom_estimator import Candidate


class Retriever(Protocol):
    """Anything that returns the top candidates for a query."""

    def retrieve(self, query: str, top_n: int) -> list[Candidate]:
        """
        Return the top_n candidates for the query, best first.

        Args:
            query (str):
                The query text.
            top_n (int):
                The number of candidates to return, at least 1.

        Returns:
            list[Candidate]: The retrieved candidates.
        """
        ...
