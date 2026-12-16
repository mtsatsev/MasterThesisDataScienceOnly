import fcntl
import json
import multiprocessing
import tempfile
import threading
import time
import unittest
from pathlib import Path

from llm_bayesian_reasoning.estimators.atom_estimator import Candidate
from llm_bayesian_reasoning.experiments.cached_estimator import CachedEstimator
from llm_bayesian_reasoning.records.atoms import Atom


def atom(name: str, text: str, negated_text: str | None = None) -> Atom:
    negated_text = negated_text or text.replace("{X} is", "{X} is not")
    return Atom(name=name, text=text, negated_text=negated_text)


FILM = atom("a0", "{X} is a film")
AMERICAN = atom("a1", "{X} is an American film")
NOVEL = atom("a2", "{X} is a novel")
BLADE_RUNNER = Candidate(
    entity="Blade Runner",
    text="Blade Runner is a 1982 science fiction film.",
    retrieval_score=12.5,
)


class FakeEstimator:
    """Score an atom by its text length, and remember every call."""

    def __init__(self):
        self.calls = []

    def estimate_atoms(
        self, atoms: list[Atom], candidate: Candidate
    ) -> dict[str, float]:
        self.calls.append(([a.name for a in atoms], candidate.entity))
        return {a.name: len(a.text) / 100 for a in atoms}


def append_many(path: str, worker: int, count: int) -> None:
    """Cache `count` new atoms with long documents from one process."""
    cached = CachedEstimator(FakeEstimator(), Path(path))
    for index in range(count):
        scored = Candidate(
            entity=f"Entity {worker}-{index}",
            text="A long document. " * 1500,
            retrieval_score=1.0,
        )
        cached.estimate_atoms([FILM], scored)


class TestCachedEstimator(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "atoms" / "gpt2" / "yes_no_T1.0.jsonl"
        self.estimator = FakeEstimator()

    def cached(self) -> CachedEstimator:
        return CachedEstimator(self.estimator, self.path)

    def test_when_a_candidate_is_new_then_all_atoms_go_to_the_estimator_at_once(
        self,
    ):
        result = self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)

        self.assertEqual(result, {"a0": 0.13, "a1": 0.23})
        self.assertEqual(self.estimator.calls, [(["a0", "a1"], "Blade Runner")])

    def test_when_the_same_atoms_are_asked_again_then_the_estimator_is_not_called(
        self,
    ):
        cached = self.cached()
        first = cached.estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)

        second = cached.estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)

        self.assertEqual(second, first)
        self.assertEqual(len(self.estimator.calls), 1)

    def test_when_a_new_run_asks_cached_atoms_then_they_are_read_from_disk(self):
        self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)
        self.estimator.calls.clear()

        result = self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)

        self.assertEqual(result, {"a0": 0.13, "a1": 0.23})
        self.assertEqual(self.estimator.calls, [])

    def test_when_another_query_names_the_same_atom_differently_then_it_is_reused(
        self,
    ):
        cached = self.cached()
        cached.estimate_atoms([FILM], BLADE_RUNNER)

        result = cached.estimate_atoms([atom("a3", "{X} is a film")], BLADE_RUNNER)

        self.assertEqual(result, {"a3": 0.13})
        self.assertEqual(len(self.estimator.calls), 1)

    def test_when_some_atoms_are_cached_then_only_the_rest_go_in_one_call_in_order(
        self,
    ):
        cached = self.cached()
        cached.estimate_atoms([AMERICAN], BLADE_RUNNER)

        result = cached.estimate_atoms([NOVEL, AMERICAN, FILM], BLADE_RUNNER)

        self.assertEqual(result, {"a2": 0.14, "a1": 0.23, "a0": 0.13})
        self.assertEqual(
            self.estimator.calls,
            [(["a1"], "Blade Runner"), (["a2", "a0"], "Blade Runner")],
        )

    def test_when_anything_in_the_key_differs_then_the_score_is_not_reused(self):
        variants = {
            "document": (
                [FILM],
                Candidate(entity="Blade Runner", text="Other.", retrieval_score=1.0),
            ),
            "entity": (
                [FILM],
                Candidate(entity="Zettel", text=BLADE_RUNNER.text, retrieval_score=1.0),
            ),
            "negated text": (
                [atom("a0", "{X} is a film", "{X} is no film")],
                BLADE_RUNNER,
            ),
        }
        for part, (atoms, scored) in variants.items():
            with self.subTest(part=part):
                cached = self.cached()
                cached.estimate_atoms([FILM], BLADE_RUNNER)
                self.estimator.calls.clear()

                cached.estimate_atoms(atoms, scored)

                self.assertEqual(len(self.estimator.calls), 1)

    def test_when_the_retrieval_score_differs_then_the_score_is_reused(self):
        cached = self.cached()
        cached.estimate_atoms([FILM], BLADE_RUNNER)

        cached.estimate_atoms(
            [FILM], BLADE_RUNNER.model_copy(update={"retrieval_score": 0.1})
        )

        self.assertEqual(len(self.estimator.calls), 1)

    def test_when_the_content_free_input_is_scored_then_it_is_cached_too(self):
        content_free = Candidate(entity="N/A", text="N/A", retrieval_score=0.0)
        self.cached().estimate_atoms([FILM], content_free)

        self.cached().estimate_atoms([FILM], content_free)

        self.assertEqual(len(self.estimator.calls), 1)

    def test_when_nothing_was_scored_then_no_file_is_created(self):
        self.cached()

        self.assertFalse(self.path.exists())

    def test_when_atoms_are_scored_then_they_are_on_disk_straight_away(self):
        self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)

        self.assertEqual(
            [
                json.loads(line)["atom_text"]
                for line in self.path.read_text(encoding="utf-8").splitlines()
            ],
            ["{X} is a film", "{X} is an American film"],
        )

    def test_when_the_last_line_was_cut_off_then_that_atom_is_scored_again(self):
        self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)
        text = self.path.read_text(encoding="utf-8")
        self.path.write_text(text[:-20], encoding="utf-8")
        self.estimator.calls.clear()

        self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)

        self.assertEqual(self.estimator.calls, [(["a1"], "Blade Runner")])

    def test_when_the_last_line_was_cut_off_then_new_scores_still_read_back(self):
        self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)
        text = self.path.read_text(encoding="utf-8")
        self.path.write_text(text[:-20], encoding="utf-8")
        self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)
        self.estimator.calls.clear()

        result = self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)

        self.assertEqual(result, {"a0": 0.13, "a1": 0.23})
        self.assertEqual(self.estimator.calls, [])

    def test_when_an_earlier_line_is_broken_then_error_names_the_file_and_line(self):
        self.cached().estimate_atoms([FILM, AMERICAN], BLADE_RUNNER)
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.path.write_text(
            lines[0] + "\n{broken\n" + lines[1] + "\n", encoding="utf-8"
        )

        with self.assertRaisesRegex(ValueError, r"yes_no_T1\.0\.jsonl.*line 2"):
            self.cached()

    def test_when_an_atom_was_cached_twice_then_it_still_loads(self):
        self.cached().estimate_atoms([FILM], BLADE_RUNNER)
        line = self.path.read_text(encoding="utf-8")
        self.path.write_text(line + line, encoding="utf-8")
        self.estimator.calls.clear()

        result = self.cached().estimate_atoms([FILM], BLADE_RUNNER)

        self.assertEqual(result, {"a0": 0.13})
        self.assertEqual(self.estimator.calls, [])

    def test_when_two_runs_write_at_once_then_every_score_reads_back(self):
        context = multiprocessing.get_context("fork")
        workers = [
            context.Process(target=append_many, args=(str(self.path), worker, 40))
            for worker in range(2)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.estimator.calls.clear()

        cached = self.cached()
        for worker in range(2):
            for index in range(40):
                scored = Candidate(
                    entity=f"Entity {worker}-{index}",
                    text="A long document. " * 1500,
                    retrieval_score=1.0,
                )
                cached.estimate_atoms([FILM], scored)

        self.assertEqual(self.estimator.calls, [])

    def test_when_another_run_holds_the_file_lock_then_writing_waits_for_it(self):
        self.cached().estimate_atoms([FILM], BLADE_RUNNER)
        before = self.path.read_text(encoding="utf-8")
        writer = threading.Thread(
            target=self.cached().estimate_atoms, args=([AMERICAN], BLADE_RUNNER)
        )

        with self.path.open("a", encoding="utf-8") as other_run:
            fcntl.flock(other_run, fcntl.LOCK_EX)
            writer.start()
            time.sleep(0.3)
            self.assertEqual(self.path.read_text(encoding="utf-8"), before)
            fcntl.flock(other_run, fcntl.LOCK_UN)
        writer.join(timeout=5)

        self.assertIn("{X} is an American film", self.path.read_text(encoding="utf-8"))

    def test_when_a_document_has_non_ascii_text_then_it_reads_back_unchanged(self):
        scored = Candidate(
            entity="Annobón", text="Annobón is an island.", retrieval_score=1.0
        )
        self.cached().estimate_atoms([FILM], scored)
        self.estimator.calls.clear()

        self.cached().estimate_atoms([FILM], scored)

        self.assertEqual(self.estimator.calls, [])
