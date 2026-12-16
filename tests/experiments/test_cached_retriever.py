import json
import tempfile
import unittest
from pathlib import Path

from llm_bayesian_reasoning.estimators.atom_estimator import Candidate
from llm_bayesian_reasoning.experiments.cached_retriever import CachedRetriever


def candidate(entity: str, score: float = 1.0) -> Candidate:
    return Candidate(entity=entity, text=f"{entity} is a book.", retrieval_score=score)


POOLS = {
    "Robert Nozick books": [candidate("Invariances", 12.5), candidate("Zettel", 3.0)],
    "Wittgenstein books": [candidate("Zettel", 9.0)],
    "Islands": [
        Candidate(entity="Annobón", text="Annobón is an island.", retrieval_score=0.4)
    ],
    "Nothing": [],
}


class FakeRetriever:
    """Return a stored pool per query, cut to top_n, and remember every call."""

    def __init__(self):
        self.calls = []

    def retrieve(self, query: str, top_n: int) -> list[Candidate]:
        self.calls.append((query, top_n))
        return POOLS[query][:top_n]


class TestCachedRetriever(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "cache" / "bm25.jsonl"
        self.retriever = FakeRetriever()

    def cached(self) -> CachedRetriever:
        return CachedRetriever(self.retriever, self.path)

    def test_when_a_query_is_new_then_the_wrapped_retriever_answers_it(self):
        pool = self.cached().retrieve("Robert Nozick books", 50)

        self.assertEqual(
            (pool, self.retriever.calls),
            (POOLS["Robert Nozick books"], [("Robert Nozick books", 50)]),
        )

    def test_when_a_query_is_asked_again_then_the_wrapped_retriever_is_not_called(
        self,
    ):
        cached = self.cached()
        first = cached.retrieve("Robert Nozick books", 50)

        second = cached.retrieve("Robert Nozick books", 50)

        self.assertEqual(second, first)
        self.assertEqual(len(self.retriever.calls), 1)

    def test_when_a_new_run_asks_a_cached_query_then_it_is_read_from_disk(self):
        self.cached().retrieve("Robert Nozick books", 50)
        self.retriever.calls.clear()

        pool = self.cached().retrieve("Robert Nozick books", 50)

        self.assertEqual(pool, POOLS["Robert Nozick books"])
        self.assertEqual(self.retriever.calls, [])

    def test_when_top_n_differs_then_the_query_is_retrieved_again(self):
        cached = self.cached()
        cached.retrieve("Robert Nozick books", 50)

        pool = cached.retrieve("Robert Nozick books", 1)

        self.assertEqual(pool, POOLS["Robert Nozick books"][:1])
        self.assertEqual(
            self.retriever.calls,
            [("Robert Nozick books", 50), ("Robert Nozick books", 1)],
        )

    def test_when_another_query_is_asked_then_it_is_retrieved(self):
        cached = self.cached()
        cached.retrieve("Robert Nozick books", 50)

        cached.retrieve("Wittgenstein books", 50)

        self.assertEqual(len(self.retriever.calls), 2)

    def test_when_the_pool_is_empty_then_it_is_cached_too(self):
        self.cached().retrieve("Nothing", 50)

        self.assertEqual(self.cached().retrieve("Nothing", 50), [])
        self.assertEqual(len(self.retriever.calls), 1)

    def test_when_nothing_was_retrieved_then_no_file_is_created(self):
        self.cached()

        self.assertFalse(self.path.exists())

    def test_when_a_pool_is_retrieved_then_it_is_on_disk_straight_away(self):
        self.cached().retrieve("Wittgenstein books", 50)

        self.assertEqual(
            [json.loads(line)["query"] for line in self.path.read_text().splitlines()],
            ["Wittgenstein books"],
        )

    def test_when_the_last_line_was_cut_off_then_that_query_is_retrieved_again(self):
        self.cached().retrieve("Robert Nozick books", 50)
        self.cached().retrieve("Wittgenstein books", 50)
        text = self.path.read_text(encoding="utf-8")
        self.path.write_text(text[:-20], encoding="utf-8")
        self.retriever.calls.clear()

        cached = self.cached()
        cached.retrieve("Robert Nozick books", 50)
        cached.retrieve("Wittgenstein books", 50)

        self.assertEqual(self.retriever.calls, [("Wittgenstein books", 50)])

    def test_when_the_last_line_was_cut_off_then_a_new_pool_still_reads_back(self):
        self.cached().retrieve("Robert Nozick books", 50)
        self.cached().retrieve("Wittgenstein books", 50)
        text = self.path.read_text(encoding="utf-8")
        self.path.write_text(text[:-20], encoding="utf-8")

        self.cached().retrieve("Wittgenstein books", 50)
        self.retriever.calls.clear()
        cached = self.cached()

        self.assertEqual(
            cached.retrieve("Wittgenstein books", 50), POOLS["Wittgenstein books"]
        )
        self.assertEqual(self.retriever.calls, [])

    def test_when_an_earlier_line_is_broken_then_error_names_the_file_and_line(self):
        self.cached().retrieve("Robert Nozick books", 50)
        self.cached().retrieve("Wittgenstein books", 50)
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.path.write_text(
            lines[0] + "\n{broken\n" + lines[1] + "\n", encoding="utf-8"
        )

        with self.assertRaisesRegex(ValueError, r"bm25\.jsonl.*line 2"):
            self.cached()

    def test_when_a_query_was_cached_twice_then_it_still_loads(self):
        self.cached().retrieve("Wittgenstein books", 50)
        line = self.path.read_text(encoding="utf-8")
        self.path.write_text(line + line, encoding="utf-8")
        self.retriever.calls.clear()

        pool = self.cached().retrieve("Wittgenstein books", 50)

        self.assertEqual(pool, POOLS["Wittgenstein books"])
        self.assertEqual(self.retriever.calls, [])

    def test_when_a_pool_has_non_ascii_text_then_it_reads_back_unchanged(self):
        self.cached().retrieve("Islands", 50)

        self.assertEqual(self.cached().retrieve("Islands", 50), POOLS["Islands"])
