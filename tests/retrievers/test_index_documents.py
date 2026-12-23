import json
import tempfile
import unittest
from pathlib import Path

from llm_bayesian_reasoning.retrievers.index_documents import read_corpus


def write_corpus(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class TestReadCorpus(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "documents.jsonl"

    def test_when_corpus_is_read_then_titles_and_texts_keep_file_order(self):
        write_corpus(
            self.path,
            [
                {"title": "Zettel", "text": "Zettel is a book."},
                {"title": "Casablanca", "text": "Casablanca is a film."},
            ],
        )

        self.assertEqual(
            read_corpus(self.path),
            (["Zettel", "Casablanca"], ["Zettel is a book.", "Casablanca is a film."]),
        )

    def test_when_a_title_appears_twice_then_both_documents_are_kept(self):
        write_corpus(
            self.path,
            [
                {"title": "Dune", "text": "Dune is a novel."},
                {"title": "Dune", "text": "Dune is a film."},
            ],
        )

        titles, texts = read_corpus(self.path)

        self.assertEqual(titles, ["Dune", "Dune"])
        self.assertEqual(texts, ["Dune is a novel.", "Dune is a film."])

    def test_when_corpus_has_non_ascii_text_then_it_is_read_unchanged(self):
        write_corpus(self.path, [{"title": "Annobón", "text": "Annobón is an island."}])

        self.assertEqual(
            read_corpus(self.path), (["Annobón"], ["Annobón is an island."])
        )

    def test_when_a_row_has_extra_fields_then_only_title_and_text_are_read(self):
        write_corpus(self.path, [{"title": "Zettel", "text": "A book.", "id": 7}])

        self.assertEqual(read_corpus(self.path), (["Zettel"], ["A book."]))

    def test_when_a_row_lacks_a_field_then_error_names_the_field_and_line(self):
        write_corpus(
            self.path,
            [{"title": "Zettel", "text": "A book."}, {"title": "Casablanca"}],
        )

        with self.assertRaisesRegex(ValueError, "line 2.*text"):
            read_corpus(self.path)

    def test_when_corpus_file_is_missing_then_file_not_found_error_is_raised(self):
        with self.assertRaises(FileNotFoundError):
            read_corpus(self.path)
