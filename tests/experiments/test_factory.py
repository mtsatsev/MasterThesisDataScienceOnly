import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from llm_bayesian_reasoning.estimators.channel_bayes_factor import (
    ChannelBayesFactorEstimator,
)
from llm_bayesian_reasoning.estimators.three_way import ThreeWayEstimator
from llm_bayesian_reasoning.estimators.true_false import TrueFalseEstimator
from llm_bayesian_reasoning.estimators.yes_no import YesNoEstimator
from llm_bayesian_reasoning.experiments.cached_estimator import CachedEstimator
from llm_bayesian_reasoning.experiments.cached_retriever import CachedRetriever
from llm_bayesian_reasoning.experiments.config import ExperimentConfig
from llm_bayesian_reasoning.experiments.factory import (
    atom_cache_path,
    build_estimators,
    build_retriever,
    retrieval_cache_path,
)
from llm_bayesian_reasoning.experiments.results_store import ResultsStore
from llm_bayesian_reasoning.retrievers.bm25 import BM25Retriever
from llm_bayesian_reasoning.retrievers.e5 import E5Retriever
from llm_bayesian_reasoning.retrievers.index_documents import write_index_documents

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ATOMS = Path("cache/atoms/meta-llama__Llama-3.1-8B-Instruct")


def config(**changes: Any) -> ExperimentConfig:
    fields = {
        "name": "run_30q",
        "records_path": "records.jsonl",
        "output_dir": "results",
        "cache_dir": "cache",
        "retriever": {"kind": "bm25", "index_path": "indexes/bm25_quest"},
        "top_n": 50,
        "ks": [1, 10],
        "model": MODEL,
        "estimators": [
            {"name": "true_false", "kind": "true_false"},
            {"name": "yes_no_T2", "kind": "yes_no", "settings": {"temperature": 2.0}},
            {
                "name": "three_way_open",
                "kind": "three_way",
                "settings": {"unknown_weight": 1.0},
            },
        ],
    }
    fields.update(changes)
    return ExperimentConfig(**fields)


def estimator_config(kind: str, **settings: Any):
    """Return the one estimator of a config that has only that estimator."""
    run = config(estimators=[{"name": "x", "kind": kind, "settings": settings}])
    return run, run.estimators[0]


class FakeLanguageModel:
    """A language model object the factory only passes along."""


class FakeQueryEncoder:
    """Return the same query vector for every text."""

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts])


class TestAtomCachePath(unittest.TestCase):
    def test_when_settings_are_given_then_they_appear_sorted_by_name(self):
        run, estimator = estimator_config(
            "channel_bayes_factor", temperature=4.0, max_document_tokens=256
        )

        self.assertEqual(
            atom_cache_path(run, estimator),
            ATOMS
            / "channel_bayes_factor__max_document_tokens=256__temperature=4.jsonl",
        )

    def test_when_a_setting_is_left_out_then_its_default_is_written(self):
        run, estimator = estimator_config("yes_no")

        self.assertEqual(
            atom_cache_path(run, estimator), ATOMS / "yes_no__temperature=1.jsonl"
        )

    def test_when_an_estimator_has_no_settings_then_only_its_kind_is_written(self):
        run, estimator = estimator_config("true_false")

        self.assertEqual(atom_cache_path(run, estimator), ATOMS / "true_false.jsonl")

    def test_when_the_same_settings_are_written_differently_then_the_path_is_the_same(
        self,
    ):
        spellings = [{}, {"temperature": 1.0}, {"temperature": 1}]

        paths = {atom_cache_path(*estimator_config("yes_no", **s)) for s in spellings}

        self.assertEqual(len(paths), 1)

    def test_when_a_value_is_fractional_then_it_is_written_exactly(self):
        run, estimator = estimator_config("yes_no", temperature=0.35)

        self.assertEqual(
            atom_cache_path(run, estimator).name, "yes_no__temperature=0.35.jsonl"
        )

    def test_when_settings_differ_then_the_paths_differ(self):
        paths = {
            atom_cache_path(*estimator_config("yes_no", temperature=t))
            for t in (1.0, 2.0, 1.5)
        }

        self.assertEqual(len(paths), 3)

    def test_when_two_estimators_differ_only_in_name_then_they_share_the_path(self):
        run = config(
            estimators=[
                {"name": "first", "kind": "yes_no"},
                {"name": "second", "kind": "yes_no", "settings": {"temperature": 1.0}},
            ]
        )

        self.assertEqual(
            atom_cache_path(run, run.estimators[0]),
            atom_cache_path(run, run.estimators[1]),
        )

    def test_when_the_model_differs_then_the_path_differs(self):
        run, estimator = estimator_config("yes_no")
        other = config(model="gpt2", estimators=[estimator.model_dump()])

        self.assertEqual(
            atom_cache_path(other, other.estimators[0]),
            Path("cache/atoms/gpt2/yes_no__temperature=1.jsonl"),
        )
        self.assertNotEqual(
            atom_cache_path(other, other.estimators[0]),
            atom_cache_path(run, estimator),
        )

    def test_when_the_model_is_quantized_then_its_cache_folder_says_so(self):
        run = config(
            quantization="4bit",
            estimators=[{"name": "x", "kind": "yes_no"}],
        )

        self.assertEqual(
            atom_cache_path(run, run.estimators[0]),
            Path(
                "cache/atoms/meta-llama__Llama-3.1-8B-Instruct__4bit/"
                "yes_no__temperature=1.jsonl"
            ),
        )


class TestRetrievalCachePath(unittest.TestCase):
    def test_when_retriever_is_bm25_then_path_names_it_and_its_index(self):
        self.assertEqual(
            retrieval_cache_path(config()),
            Path("cache/retrieval/bm25__indexes__bm25_quest.jsonl"),
        )

    def test_when_retriever_is_e5_then_path_also_names_the_query_encoder(self):
        run = config(retriever={"kind": "e5", "index_path": "indexes/e5_quest"})

        self.assertEqual(
            retrieval_cache_path(run),
            Path("cache/retrieval/e5__intfloat__e5-base-v2__indexes__e5_quest.jsonl"),
        )

    def test_when_the_index_differs_then_the_path_differs(self):
        other = config(retriever={"kind": "bm25", "index_path": "indexes/bm25_small"})

        self.assertNotEqual(retrieval_cache_path(other), retrieval_cache_path(config()))


class TestBuildEstimators(unittest.TestCase):
    def setUp(self):
        self.language_model = FakeLanguageModel()
        self.built = build_estimators(config(), self.language_model)

    def test_when_estimators_are_built_then_they_follow_the_config_order(self):
        self.assertEqual(
            list(self.built), ["true_false", "yes_no_T2", "three_way_open"]
        )

    def test_when_estimators_are_built_then_each_is_cached_with_its_own_store(self):
        for name, (estimator, store) in self.built.items():
            with self.subTest(name=name):
                self.assertIsInstance(estimator, CachedEstimator)
                self.assertIsInstance(store, ResultsStore)

    def test_when_estimators_are_built_then_each_has_its_kind_and_settings(self):
        wrapped = {name: pair[0].estimator for name, pair in self.built.items()}

        self.assertIsInstance(wrapped["true_false"], TrueFalseEstimator)
        self.assertIsInstance(wrapped["yes_no_T2"], YesNoEstimator)
        self.assertEqual(wrapped["yes_no_T2"].temperature, 2.0)
        self.assertIsInstance(wrapped["three_way_open"], ThreeWayEstimator)
        self.assertEqual(wrapped["three_way_open"].unknown_weight, 1.0)

    def test_when_estimators_are_built_then_they_all_share_one_language_model(self):
        for name, (estimator, _) in self.built.items():
            with self.subTest(name=name):
                self.assertIs(estimator.estimator.language_model, self.language_model)

    def test_when_estimators_are_built_then_results_go_to_the_run_folder(self):
        self.assertEqual(
            {name: pair[1].path for name, pair in self.built.items()},
            {
                "true_false": Path("results/run_30q/true_false.jsonl"),
                "yes_no_T2": Path("results/run_30q/yes_no_T2.jsonl"),
                "three_way_open": Path("results/run_30q/three_way_open.jsonl"),
            },
        )

    def test_when_estimators_are_built_then_each_uses_its_atom_cache(self):
        run = config()

        for estimator_config_, (estimator, _) in zip(
            run.estimators, self.built.values()
        ):
            with self.subTest(name=estimator_config_.name):
                self.assertEqual(
                    estimator.cache_path, atom_cache_path(run, estimator_config_)
                )

    def test_when_a_setting_is_an_integer_then_the_estimator_gets_an_integer(self):
        run = config(
            estimators=[
                {
                    "name": "channel",
                    "kind": "channel_bayes_factor",
                    "settings": {"max_document_tokens": 256},
                }
            ]
        )

        estimator = build_estimators(run, self.language_model)["channel"][0].estimator

        self.assertIsInstance(estimator, ChannelBayesFactorEstimator)
        self.assertIs(type(estimator.max_document_tokens), int)


class TestBuildRetriever(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.titles = ["Invariances", "Zettel"]
        self.texts = ["A book by Robert Nozick.", "A book by Wittgenstein."]

    def test_when_retriever_is_bm25_then_a_cached_bm25_retriever_is_built(self):
        index = self.root / "bm25"
        BM25Retriever.build(self.titles, self.texts, index)
        run = config(
            cache_dir=str(self.root / "cache"),
            retriever={"kind": "bm25", "index_path": str(index)},
        )

        retriever = build_retriever(run, None)

        self.assertIsInstance(retriever, CachedRetriever)
        self.assertIsInstance(retriever.retriever, BM25Retriever)
        self.assertEqual(retriever.cache_path, retrieval_cache_path(run))
        self.assertEqual(retriever.retrieve("Nozick", 1)[0].entity, "Invariances")

    def test_when_retriever_is_e5_then_a_cached_e5_retriever_uses_the_encoder(self):
        index = self.root / "e5"
        index.mkdir()
        np.save(index / "embeddings.npy", np.array([[0.0, 1.0], [1.0, 0.0]]))
        write_index_documents(index, self.titles, self.texts)
        run = config(
            cache_dir=str(self.root / "cache"),
            retriever={"kind": "e5", "index_path": str(index)},
        )

        retriever = build_retriever(run, FakeQueryEncoder())

        self.assertIsInstance(retriever.retriever, E5Retriever)
        self.assertEqual(retriever.retrieve("anything", 1)[0].entity, "Zettel")

    def test_when_retriever_is_e5_without_an_encoder_then_error_names_it(self):
        run = config(retriever={"kind": "e5", "index_path": "indexes/e5"})

        with self.assertRaisesRegex(ValueError, "query encoder"):
            build_retriever(run, None)
