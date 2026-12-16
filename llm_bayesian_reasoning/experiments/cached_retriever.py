from pathlib import Path

from pydantic import BaseModel, ValidationError

from llm_bayesian_reasoning.estimators.atom_estimator import Candidate
from llm_bayesian_reasoning.retrievers.retriever import Retriever


class CachedPool(BaseModel):
    """One retrieved pool, as one line of the cache file."""

    query: str
    top_n: int
    candidates: list[Candidate]


class CachedRetriever:
    """A Retriever that remembers every pool on disk, so each (query, top_n) is
    retrieved only once across runs."""

    def __init__(self, retriever: Retriever, cache_path: Path):
        """
        Args:
            retriever (Retriever):
                The retriever that answers queries not cached yet.
            cache_path (Path):
                The JSON Lines cache of this retriever and index, created on the
                first new pool.
        """
        self.retriever = retriever
        self.cache_path = cache_path
        self.pools: dict[tuple[str, int], list[Candidate]] = {}
        if not cache_path.exists():
            return
        lines = cache_path.read_text(encoding="utf-8").split("\n")[:-1]
        for line_number, line in enumerate(lines, start=1):
            try:
                pool = CachedPool.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"{cache_path}: invalid pool on line {line_number}"
                ) from exc
            self.pools.setdefault((pool.query, pool.top_n), pool.candidates)

    def retrieve(self, query: str, top_n: int) -> list[Candidate]:
        """
        Return the cached pool of the query, retrieving and storing it if new.

        Args:
            query (str):
                The query text.
            top_n (int):
                The number of candidates.

        Returns:
            list[Candidate]: The pool, best first.
        """
        key = (query, top_n)
        if key not in self.pools:
            candidates = self.retriever.retrieve(query, top_n)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                text = self.cache_path.read_text(encoding="utf-8")
                if not text.endswith("\n"):
                    self.cache_path.write_text(
                        text[: text.rfind("\n") + 1], encoding="utf-8"
                    )
            line = CachedPool(query=query, top_n=top_n, candidates=candidates)
            with self.cache_path.open("a", encoding="utf-8") as file:
                file.write(line.model_dump_json() + "\n")
            self.pools[key] = candidates
        return self.pools[key]
