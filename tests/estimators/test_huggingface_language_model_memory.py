import gc
import types
import unittest
import weakref
from unittest.mock import patch

import torch
from transformers import DynamicCache

from llm_bayesian_reasoning.estimators import huggingface_language_model
from llm_bayesian_reasoning.estimators.huggingface_language_model import (
    HuggingFaceLanguageModel,
)

VOCABULARY = 128


class FakeModel:
    """Fills a real cache, and predicts from every token seen so far; no weights."""

    def __init__(self):
        self.fed: list[int] = []

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids, past_key_values, use_cache, logits_to_keep):
        length = input_ids.shape[1]
        self.fed.append(length)
        states = input_ids.float().reshape(1, 1, length, 1)
        keys, _ = past_key_values.update(states, states, 0)
        seen = keys[0, 0, :, 0]
        weighted = seen * torch.arange(1, len(seen) + 1)
        totals = torch.cumsum(weighted, dim=0)[-length:]
        logits = torch.sin(totals[:, None] * torch.arange(1, VOCABULARY + 1))
        return types.SimpleNamespace(logits=logits[None, -logits_to_keep:])


def tokenize(text: str, add_special_tokens: bool) -> dict[str, list[int]]:
    return {"input_ids": [ord(character) for character in text]}


def chunks_of(size: int):
    return patch.object(huggingface_language_model, "PREFILL_CHUNK_TOKENS", size)


class TestLongPromptsAreFedInChunks(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.language_model = HuggingFaceLanguageModel(self.model, tokenize)

    def test_when_a_prompt_is_longer_than_a_chunk_then_no_pass_exceeds_the_chunk(self):
        with chunks_of(4):
            self.language_model.answer_logprobs(["0123456789"], ["Y", "N"])

        self.assertEqual(self.model.fed, [4, 4, 2])

    def test_when_a_prompt_fits_in_a_chunk_then_it_is_fed_in_one_pass(self):
        with chunks_of(4):
            self.language_model.answer_logprobs(["0123"], ["Y", "N"])

        self.assertEqual(self.model.fed, [4])

    def test_when_prompts_are_chunked_then_answer_scores_do_not_change(self):
        prompts = ["a long document. first?", "a long document. second?"]
        answers = ["Yes", "Yet", "No"]
        whole = self.language_model.answer_logprobs(prompts, answers)

        with chunks_of(3):
            chunked = self.language_model.answer_logprobs(prompts, answers)

        self.assertEqual(chunked, whole)

    def test_when_a_prefix_is_chunked_then_continuation_scores_do_not_change(self):
        requests = [("a long document", "abc"), ("a long document", "xy")]
        whole = self.language_model.continuation_token_logprobs(requests)

        with chunks_of(4):
            chunked = self.language_model.continuation_token_logprobs(requests)

        self.assertEqual(chunked, whole)


class TestCachesAreReleased(unittest.TestCase):
    def test_when_answers_are_scored_then_the_cache_is_freed_without_the_collector(
        self,
    ):
        caches = []

        class TrackedCache(DynamicCache):
            def __init__(self):
                super().__init__()
                caches.append(weakref.ref(self))

        language_model = HuggingFaceLanguageModel(FakeModel(), tokenize)
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)

        with patch.object(huggingface_language_model, "DynamicCache", TrackedCache):
            language_model.answer_logprobs(["doc a?", "doc b?"], ["Yes", "Yet", "N"])

        self.assertEqual([cache() for cache in caches], [None])
