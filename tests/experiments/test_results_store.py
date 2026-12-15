import tempfile
import unittest
from pathlib import Path

from llm_bayesian_reasoning.experiments.results_store import ResultsStore
from llm_bayesian_reasoning.pipeline.score_pool import QueryResult
from llm_bayesian_reasoning.ranking.rerank import ScoredCandidate


def result(query_id: int, entity: str = "Invariances") -> QueryResult:
    return QueryResult(
        query_id=query_id,
        retrieved=[entity],
        reranked=[
            ScoredCandidate(
                entity=entity, probability=0.3, atom_probabilities={"a0": 0.3}
            )
        ],
        content_free_scores={"a0": 0.5},
    )


class TestResultsStore(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "run" / "yes_no.jsonl"

    def test_when_nothing_was_stored_then_there_are_no_results(self):
        store = ResultsStore(self.path)

        self.assertEqual((store.load(), store.completed_query_ids()), ([], set()))
        self.assertFalse(self.path.exists())

    def test_when_results_are_appended_then_a_new_store_reads_them_in_order(self):
        ResultsStore(self.path).append(result(7))
        ResultsStore(self.path).append(result(3))

        self.assertEqual(ResultsStore(self.path).load(), [result(7), result(3)])

    def test_when_results_are_appended_then_their_query_ids_are_completed(self):
        store = ResultsStore(self.path)
        store.append(result(7))
        store.append(result(3))

        self.assertEqual(store.completed_query_ids(), {3, 7})

    def test_when_the_folder_does_not_exist_then_appending_creates_it(self):
        ResultsStore(self.path).append(result(7))

        self.assertTrue(self.path.parent.is_dir())

    def test_when_a_result_is_appended_then_it_is_on_disk_before_the_store_closes(
        self,
    ):
        store = ResultsStore(self.path)
        store.append(result(7))

        self.assertEqual(
            self.path.read_text(encoding="utf-8"), result(7).model_dump_json() + "\n"
        )

    def test_when_the_last_line_was_cut_off_then_it_is_ignored(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            result(7).model_dump_json() + "\n" + result(3).model_dump_json()[:25],
            encoding="utf-8",
        )

        store = ResultsStore(self.path)

        self.assertEqual(
            (store.load(), store.completed_query_ids()), ([result(7)], {7})
        )

    def test_when_the_last_line_was_cut_off_then_a_new_result_still_reads_back(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            result(7).model_dump_json() + "\n" + result(3).model_dump_json()[:25],
            encoding="utf-8",
        )

        ResultsStore(self.path).append(result(3))

        self.assertEqual(ResultsStore(self.path).load(), [result(7), result(3)])

    def test_when_an_earlier_line_is_broken_then_error_names_the_file_and_line(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            result(7).model_dump_json()
            + "\n{broken\n"
            + result(3).model_dump_json()
            + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, r"yes_no\.jsonl.*line 2"):
            ResultsStore(self.path).load()

    def test_when_a_query_is_appended_twice_then_error_names_the_query(self):
        store = ResultsStore(self.path)
        store.append(result(7))

        with self.assertRaisesRegex(ValueError, "query id 7"):
            store.append(result(7, entity="Zettel"))

    def test_when_a_query_was_stored_by_an_earlier_run_then_appending_it_fails(self):
        ResultsStore(self.path).append(result(7))

        with self.assertRaisesRegex(ValueError, "query id 7"):
            ResultsStore(self.path).append(result(7))

    def test_when_a_failed_append_is_rejected_then_the_file_is_unchanged(self):
        store = ResultsStore(self.path)
        store.append(result(7))
        before = self.path.read_text(encoding="utf-8")

        with self.assertRaises(ValueError):
            store.append(result(7))

        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_when_a_result_has_non_ascii_text_then_it_reads_back_unchanged(self):
        ResultsStore(self.path).append(result(7, entity="Annobón"))

        self.assertEqual(ResultsStore(self.path).load()[0].retrieved, ["Annobón"])
