import tempfile
import unittest
from pathlib import Path

from llm_bayesian_reasoning.estimators.atom_estimator import Candidate
from llm_bayesian_reasoning.experiments.results_store import ResultsStore
from llm_bayesian_reasoning.experiments.runner import run_experiment
from llm_bayesian_reasoning.pipeline.score_pool import score_pool
from llm_bayesian_reasoning.records.atoms import Atom
from llm_bayesian_reasoning.records.query_record import QueryRecord

BOOK = Atom(name="a0", text="{X} is a book", negated_text="{X} is not a book")


def record(query_id: int, query: str) -> QueryRecord:
    return QueryRecord(
        query_id=query_id,
        query=query,
        atoms=[BOOK],
        formula="(a0)",
        relevant_entities=["Invariances"],
        template="_",
        domain="books",
    )


def candidate(entity: str) -> Candidate:
    return Candidate(entity=entity, text=f"{entity} is a book.", retrieval_score=1.0)


RECORDS = [record(7, "Robert Nozick books"), record(3, "Wittgenstein books")]
POOLS = {
    "Robert Nozick books": [candidate("Invariances"), candidate("Zettel")],
    "Wittgenstein books": [candidate("Zettel")],
}


class FakeRetriever:
    """Return a stored pool per query, and remember every call."""

    def __init__(self, fail_on: str | None = None):
        self.calls = []
        self.fail_on = fail_on

    def retrieve(self, query: str, top_n: int) -> list[Candidate]:
        self.calls.append((query, top_n))
        if query == self.fail_on:
            raise RuntimeError(f"retrieval failed for {query!r}")
        return POOLS[query]


class FakeEstimator:
    """Give every atom the same probability, and remember every candidate seen."""

    def __init__(self, probability: float):
        self.probability = probability
        self.seen = []

    def estimate_atoms(
        self, atoms: list[Atom], candidate: Candidate
    ) -> dict[str, float]:
        self.seen.append(candidate)
        return {atom.name: self.probability for atom in atoms}


class TestRunExperiment(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_path = Path(directory.name)
        self.retriever = FakeRetriever()
        self.yes_no = FakeEstimator(0.8)
        self.true_false = FakeEstimator(0.3)

    def store(self, name: str) -> ResultsStore:
        return ResultsStore(self.run_path / f"{name}.jsonl")

    def estimators(self) -> dict:
        return {
            "yes_no": (self.yes_no, self.store("yes_no")),
            "true_false": (self.true_false, self.store("true_false")),
        }

    def run_queries(self, records=RECORDS, top_n: int = 50) -> None:
        run_experiment(records, self.retriever, self.estimators(), top_n)

    def test_when_queries_are_run_then_each_is_retrieved_once_with_top_n(self):
        self.run_queries(top_n=20)

        self.assertEqual(
            self.retriever.calls,
            [("Robert Nozick books", 20), ("Wittgenstein books", 20)],
        )

    def test_when_queries_are_run_then_every_estimator_scores_the_same_pool(self):
        self.run_queries()

        expected = POOLS["Robert Nozick books"] + POOLS["Wittgenstein books"]
        for name, estimator in (
            ("yes_no", self.yes_no),
            ("true_false", self.true_false),
        ):
            with self.subTest(estimator=name):
                pool_entities = [c.entity for c in estimator.seen if c.entity != "N/A"]
                self.assertEqual(pool_entities, [c.entity for c in expected])

    def test_when_queries_are_run_then_each_estimator_stores_its_own_results(self):
        self.run_queries()

        for name, estimator in (
            ("yes_no", self.yes_no),
            ("true_false", self.true_false),
        ):
            with self.subTest(estimator=name):
                self.assertEqual(
                    self.store(name).load(),
                    [
                        score_pool(RECORDS[0], POOLS["Robert Nozick books"], estimator),
                        score_pool(RECORDS[1], POOLS["Wittgenstein books"], estimator),
                    ],
                )

    def test_when_every_estimator_has_a_query_then_it_is_not_retrieved_again(self):
        self.run_queries(records=RECORDS[:1])
        self.retriever.calls.clear()

        self.run_queries()

        self.assertEqual(self.retriever.calls, [("Wittgenstein books", 50)])
        self.assertEqual(
            [result.query_id for result in self.store("yes_no").load()], [7, 3]
        )

    def test_when_only_one_estimator_has_a_query_then_only_the_other_scores_it(self):
        self.store("yes_no").append(
            score_pool(RECORDS[0], POOLS["Robert Nozick books"], FakeEstimator(0.8))
        )

        self.run_queries(records=RECORDS[:1])

        self.assertEqual(self.retriever.calls, [("Robert Nozick books", 50)])
        self.assertEqual(self.yes_no.seen, [])
        self.assertEqual(
            [result.query_id for result in self.store("true_false").load()], [7]
        )

    def test_when_a_later_query_fails_then_earlier_results_are_already_stored(self):
        self.retriever = FakeRetriever(fail_on="Wittgenstein books")

        with self.assertRaisesRegex(RuntimeError, "Wittgenstein books"):
            self.run_queries()

        for name in ("yes_no", "true_false"):
            with self.subTest(estimator=name):
                self.assertEqual(self.store(name).completed_query_ids(), {7})

    def test_when_an_estimator_fails_then_the_error_is_not_swallowed(self):
        class FailingEstimator:
            def estimate_atoms(self, atoms, candidate):
                raise RuntimeError("model crashed")

        with self.assertRaisesRegex(RuntimeError, "model crashed"):
            run_experiment(
                RECORDS,
                self.retriever,
                {"broken": (FailingEstimator(), self.store("broken"))},
                50,
            )

    def test_when_there_are_no_records_then_nothing_is_retrieved_or_stored(self):
        self.run_queries(records=[])

        self.assertEqual(self.retriever.calls, [])
        self.assertFalse((self.run_path / "yes_no.jsonl").exists())

    def test_when_there_are_no_estimators_then_error_is_raised(self):
        with self.assertRaisesRegex(ValueError, "estimator"):
            run_experiment(RECORDS, self.retriever, {}, 50)

    def test_when_top_n_is_below_one_then_nothing_is_retrieved(self):
        for top_n in (0, -1):
            with self.subTest(top_n=top_n):
                with self.assertRaisesRegex(ValueError, "top_n"):
                    self.run_queries(top_n=top_n)

                self.assertEqual(self.retriever.calls, [])

    def test_when_a_progress_callback_is_given_then_it_hears_every_query_in_order(
        self,
    ):
        self.run_queries(records=RECORDS[:1])
        heard = []

        run_experiment(
            RECORDS, self.retriever, self.estimators(), 50, on_query_done=heard.append
        )

        self.assertEqual(heard, [7, 3])

    def test_when_no_progress_callback_is_given_then_the_run_still_works(self):
        self.run_queries()

        self.assertEqual(self.store("yes_no").completed_query_ids(), {3, 7})
