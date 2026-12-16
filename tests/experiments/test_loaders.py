"""
Tests for loading the real models. They need the models, so they run only on the
server:

    RUN_GPU_TESTS=1 uv run pytest tests/experiments/test_loaders.py

HF_TEST_MODEL picks the language model (default "gpt2") and HF_TEST_ENCODER the
E5 query encoder (default "intfloat/e5-base-v2").
"""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from llm_bayesian_reasoning.estimators.huggingface_language_model import (
    HuggingFaceLanguageModel,
)
from llm_bayesian_reasoning.experiments.loaders import (
    load_language_model,
    load_query_encoder,
)
from llm_bayesian_reasoning.retrievers.e5 import E5Retriever
from llm_bayesian_reasoning.retrievers.index_documents import write_index_documents

RUN_GPU_TESTS = os.environ.get("RUN_GPU_TESTS") == "1"
TEST_MODEL = os.environ.get("HF_TEST_MODEL", "gpt2")
TEST_ENCODER = os.environ.get("HF_TEST_ENCODER", "intfloat/e5-base-v2")


@unittest.skipUnless(RUN_GPU_TESTS, "Needs a real model; set RUN_GPU_TESTS=1")
class TestLoadLanguageModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.language_model = load_language_model(TEST_MODEL)

    def test_when_a_model_is_loaded_then_it_is_a_hugging_face_language_model(self):
        self.assertIsInstance(self.language_model, HuggingFaceLanguageModel)

    def test_when_a_model_is_loaded_then_it_is_in_evaluation_mode(self):
        self.assertFalse(self.language_model.model.training)

    def test_when_a_gpu_is_available_then_the_model_is_on_it(self):
        if not torch.cuda.is_available():
            self.skipTest("No GPU on this machine")

        device = next(self.language_model.model.parameters()).device

        self.assertEqual(device.type, "cuda")

    def test_when_a_model_is_loaded_then_it_scores_next_tokens(self):
        (scores,) = self.language_model.next_token_logprobs(
            ["Is the sky blue? Answer:"], [" yes", " no"]
        )

        self.assertEqual(set(scores), {" yes", " no"})
        for logprob in scores.values():
            self.assertLessEqual(logprob, 0.0)


@unittest.skipUnless(RUN_GPU_TESTS, "Needs a real model; set RUN_GPU_TESTS=1")
class TestLoadQueryEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = load_query_encoder(TEST_ENCODER)
        cls.reference = SentenceTransformer(TEST_ENCODER)

    def test_when_texts_are_encoded_then_there_is_one_row_per_text(self):
        vectors = self.encoder.encode(["query: Nozick books", "query: islands"])

        self.assertEqual(vectors.shape[0], 2)
        self.assertGreater(vectors.shape[1], 0)

    def test_when_texts_are_encoded_then_they_match_the_sentence_transformer(self):
        texts = ["query: Nozick books", "query: islands in Africa"]

        np.testing.assert_allclose(
            self.encoder.encode(texts),
            self.reference.encode(texts, convert_to_numpy=True),
            atol=1e-4,
        )

    def test_when_the_same_text_is_encoded_twice_then_the_vectors_are_equal(self):
        first = self.encoder.encode(["query: Nozick books"])
        second = self.encoder.encode(["query: Nozick books"])

        np.testing.assert_allclose(first, second, atol=1e-5)

    def test_when_used_by_the_e5_retriever_then_the_matching_document_ranks_first(
        self,
    ):
        titles = ["Zettel", "Invariances"]
        texts = [
            "Zettel is a collection of remarks by Ludwig Wittgenstein.",
            "Invariances is a 2001 book by the philosopher Robert Nozick.",
        ]
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory)
            embeddings = self.reference.encode(
                [f"passage: {text}" for text in texts], convert_to_numpy=True
            )
            np.save(index / "embeddings.npy", embeddings)
            write_index_documents(index, titles, texts)

            retriever = E5Retriever(index, self.encoder)

            self.assertEqual(
                retriever.retrieve("books by Robert Nozick", 1)[0].entity,
                "Invariances",
            )
