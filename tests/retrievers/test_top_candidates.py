import unittest

import numpy as np

from llm_bayesian_reasoning.retrievers.top_candidates import top_candidates

TITLES = ["Zettel", "Invariances", "Zettel", "Anarchy", "Invariances"]
TEXTS = [
    "Zettel one.",
    "Invariances one.",
    "Zettel two.",
    "Anarchy.",
    "Invariances two.",
]


def entities(scores: list[float], top_n: int) -> list[str]:
    return [c.entity for c in top_candidates(np.array(scores), TITLES, TEXTS, top_n)]


class TestTopCandidates(unittest.TestCase):
    def test_when_scores_differ_then_candidates_are_best_first(self):
        self.assertEqual(
            entities([0.1, 0.9, 0.0, 0.5, 0.0], 3), ["Invariances", "Anarchy", "Zettel"]
        )

    def test_when_a_title_repeats_then_only_its_best_scoring_document_is_kept(self):
        candidates = top_candidates(
            np.array([0.2, 0.1, 0.8, 0.0, 0.0]), TITLES, TEXTS, 5
        )

        zettel = [c for c in candidates if c.entity == "Zettel"]
        self.assertEqual(len(zettel), 1)
        self.assertEqual(
            (zettel[0].text, zettel[0].retrieval_score), ("Zettel two.", 0.8)
        )

    def test_when_a_title_repeats_then_the_pool_is_filled_with_the_next_entities(self):
        self.assertEqual(
            entities([0.9, 0.8, 0.7, 0.6, 0.5], 3), ["Zettel", "Invariances", "Anarchy"]
        )

    def test_when_fewer_distinct_titles_than_top_n_exist_then_each_appears_once(self):
        self.assertEqual(
            entities([0.9, 0.8, 0.7, 0.6, 0.5], 10),
            ["Zettel", "Invariances", "Anarchy"],
        )

    def test_when_scores_tie_then_index_order_is_kept(self):
        self.assertEqual(
            entities([0.5, 0.5, 0.5, 0.5, 0.5], 3), ["Zettel", "Invariances", "Anarchy"]
        )
