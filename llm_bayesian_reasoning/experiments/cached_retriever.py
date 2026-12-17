from pathlib import Path

from pydantic import BaseModel

from llm_bayesian_reasoning.estimators.atom_estimator import Candidate
from llm_bayesian_reasoning.experiments.jsonl_file import append_jsonl, read_jsonl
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
        for pool in read_jsonl(cache_path, CachedPool, "pool"):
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
            pool = CachedPool(query=query, top_n=top_n, candidates=candidates)
            append_jsonl(self.cache_path, [pool])
            self.pools[key] = candidates
        return self.pools[key]
