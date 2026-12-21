"""
Tests for the Hugging Face language model. They need a real model, so they run
only on the server:

    RUN_GPU_TESTS=1 uv run pytest tests/estimators/test_huggingface_language_model.py

HF_TEST_MODEL picks the model (default "gpt2"). Each test compares against a
reference computed with one plain forward pass, without any cache sharing.

A float32 model must match the reference to 1e-3. A bf16 or fp16 model may differ
by up to 0.25 nats: computing a sequence in two passes (through the cache) rounds
differently from one pass at ~3 significant digits, by 0.01-0.1 on Llama-3-8B.
A real cache bug, such as a cache that is not rewound, shifts values by whole
units, so it still fails.
"""

import gc
import os
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_bayesian_reasoning.estimators import huggingface_language_model
from llm_bayesian_reasoning.estimators.atom_estimator import Candidate
from llm_bayesian_reasoning.estimators.channel_bayes_factor import (
    ChannelBayesFactorEstimator,
)
from llm_bayesian_reasoning.estimators.entity_likelihood_pmi import (
    EntityLikelihoodPMIEstimator,
)
from llm_bayesian_reasoning.estimators.expected_verbalized import (
    ExpectedVerbalizedEstimator,
)
from llm_bayesian_reasoning.estimators.huggingface_language_model import (
    HuggingFaceLanguageModel,
)
from llm_bayesian_reasoning.estimators.negation_consistent_yes_no import (
    NegationConsistentYesNoEstimator,
)
from llm_bayesian_reasoning.estimators.pmi_evidence_gain import (
    PMIEvidenceGainEstimator,
)
from llm_bayesian_reasoning.estimators.three_way import ThreeWayEstimator
from llm_bayesian_reasoning.estimators.true_false import TrueFalseEstimator
from llm_bayesian_reasoning.estimators.yes_no import YesNoEstimator
from llm_bayesian_reasoning.records.atoms import Atom

RUN_GPU_TESTS = os.environ.get("RUN_GPU_TESTS") == "1"
TEST_MODEL = os.environ.get("HF_TEST_MODEL", "gpt2")
DOCUMENT = (
    "Blade Runner is a 1982 science fiction film directed by Ridley Scott. "
    "It is loosely based on a novel by Philip K. Dick."
)


@unittest.skipUnless(RUN_GPU_TESTS, "Needs a real model; set RUN_GPU_TESTS=1")
class TestHuggingFaceLanguageModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = torch
        cls.tokenizer = AutoTokenizer.from_pretrained(TEST_MODEL)
        cls.model = AutoModelForCausalLM.from_pretrained(
            TEST_MODEL, device_map="auto", dtype="auto"
        )
        cls.model.eval()
        cls.language_model = HuggingFaceLanguageModel(cls.model, cls.tokenizer)

    @classmethod
    def tearDownClass(cls):
        del cls.language_model, cls.model
        gc.collect()
        torch.cuda.empty_cache()

    def full_logprobs(self, token_ids: list[int]):
        """Return log-softmax over the vocabulary at every position, no cache."""
        device = next(self.model.parameters()).device
        with self.torch.no_grad():
            logits = self.model(self.torch.tensor([token_ids], device=device)).logits
        return self.torch.log_softmax(logits[0].float(), dim=-1)

    def reference_next_token(self, prompt: str, token: str) -> float:
        prompt_ids = self.tokenizer(prompt)["input_ids"]
        (token_id,) = self.tokenizer(token, add_special_tokens=False)["input_ids"]
        return float(self.full_logprobs(prompt_ids)[-1, token_id])

    def reference_continuation(self, prefix: str, continuation: str) -> list[float]:
        prefix_ids = self.tokenizer(prefix)["input_ids"]
        ids = self.tokenizer(continuation, add_special_tokens=False)["input_ids"]
        logprobs = self.full_logprobs(prefix_ids + ids)
        return [
            float(logprobs[len(prefix_ids) - 1 + position, token_id])
            for position, token_id in enumerate(ids)
        ]

    def assert_close(self, actual: list[float], expected: list[float]) -> None:
        tolerance = 1e-3 if self.model.dtype == torch.float32 else 0.25
        self.assertEqual(len(actual), len(expected))
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(got, want, delta=tolerance)

    # answer_logprobs

    def reference_answer(self, prompt: str, answer: str) -> float:
        return sum(self.reference_continuation(prompt, answer))

    def answer_tokens(self, answer: str) -> list[int]:
        return self.tokenizer(answer, add_special_tokens=False)["input_ids"]

    def test_when_prompts_are_scored_then_each_gets_exactly_the_requested_answers(
        self,
    ):
        result = self.language_model.answer_logprobs(
            ["Is the sky blue? Answer:", "Is grass red? Answer:"], [" yes", " no"]
        )

        self.assertEqual([set(scores) for scores in result], [{" yes", " no"}] * 2)

    def test_when_an_answer_is_one_token_then_it_is_that_tokens_log_probability(
        self,
    ):
        prompt = f"{DOCUMENT}\n'Blade Runner' is a film. Is this phrase true or false?"
        if len(self.answer_tokens(" True")) != 1:
            self.skipTest("' True' is not one token for this tokenizer")

        (scores,) = self.language_model.answer_logprobs([prompt], [" True"])

        self.assert_close(
            [scores[" True"]], [self.reference_next_token(prompt, " True")]
        )

    def test_when_an_answer_has_several_tokens_then_their_log_probabilities_add_up(
        self,
    ):
        prompt = "The longest word I know is"
        answer = " Supercalifragilistic"
        self.assertGreater(len(self.answer_tokens(answer)), 1)

        (scores,) = self.language_model.answer_logprobs([prompt], [answer])

        self.assert_close([scores[answer]], [self.reference_answer(prompt, answer)])

    def test_when_an_answer_is_scored_then_nothing_after_it_counts(self):
        prompt = f"{DOCUMENT}\n'Blade Runner' is a film. Is this phrase true or false?"

        (scores,) = self.language_model.answer_logprobs([prompt], [" True", " False"])

        self.assert_close([scores[" True"]], [self.reference_answer(prompt, " True")])
        longer = self.reference_answer(prompt, " True, this is a film")
        self.assertGreater(scores[" True"] - longer, 0.5)

    def test_when_other_answers_are_asked_too_then_an_answers_score_is_unchanged(
        self,
    ):
        prompt = f"{DOCUMENT}\n'Blade Runner' is a film. Is this phrase true or false?"

        (alone,) = self.language_model.answer_logprobs([prompt], [" True"])
        (together,) = self.language_model.answer_logprobs(
            [prompt], [" False", " True", " Supercalifragilistic"]
        )

        self.assert_close([together[" True"]], [alone[" True"]])

    def test_when_prompts_share_a_prefix_then_each_matches_being_scored_alone(self):
        prompts = [
            f"Context:\n{DOCUMENT}\n\nStatement: it is a film\n\nAnswer:",
            f"Context:\n{DOCUMENT}\n\nStatement: it is a novel\n\nAnswer:",
            f"Context:\n{DOCUMENT}\n\nStatement: it is from 1982\n\nAnswer:",
        ]
        answers = [" yes", " no", " 10"]

        together = self.language_model.answer_logprobs(prompts, answers)

        for prompt, scores in zip(prompts, together):
            with self.subTest(prompt=prompt[-30:]):
                self.assert_close(
                    [scores[answer] for answer in answers],
                    [self.reference_answer(prompt, answer) for answer in answers],
                )

    def test_when_prompts_share_nothing_then_each_matches_being_scored_alone(self):
        prompts = ["Blade Runner is a film. Answer:", "Zettel is a book. Answer:"]

        together = self.language_model.answer_logprobs(prompts, [" yes", " 7"])

        for prompt, scores in zip(prompts, together):
            with self.subTest(prompt=prompt):
                self.assert_close(
                    [scores[" yes"], scores[" 7"]],
                    [
                        self.reference_answer(prompt, " yes"),
                        self.reference_answer(prompt, " 7"),
                    ],
                )

    def test_when_a_prompt_is_fed_in_chunks_then_it_matches_one_plain_forward_pass(
        self,
    ):
        prompt = f"{DOCUMENT} Is Blade Runner a film? Answer:"

        with patch.object(huggingface_language_model, "PREFILL_CHUNK_TOKENS", 7):
            (scores,) = self.language_model.answer_logprobs([prompt], [" yes", " no"])

        self.assert_close(
            [scores[" yes"], scores[" no"]],
            [
                self.reference_answer(prompt, " yes"),
                self.reference_answer(prompt, " no"),
            ],
        )

    def count_forward_passes(self, call) -> int:
        """Run call and return how many times the model ran a forward pass."""
        passes = []
        handle = self.model.register_forward_pre_hook(lambda *_: passes.append(1))
        try:
            call()
        finally:
            handle.remove()
        return len(passes)

    def test_when_answers_share_leading_tokens_then_those_are_computed_once(self):
        answers = [" New York", " New Delhi", " New Orleans", " Paris"]
        prefixes = {
            tuple(self.answer_tokens(answer)[:length])
            for answer in answers
            for length in range(1, len(self.answer_tokens(answer)))
        }

        passes = self.count_forward_passes(
            lambda: self.language_model.answer_logprobs(["A city:"], answers)
        )

        self.assertEqual(passes, 1 + len(prefixes))

    def test_when_answers_share_leading_tokens_then_scores_match_the_reference(self):
        prompt = "A famous city:"
        answers = [" New York", " New Delhi", " New Orleans", " Paris"]

        (scores,) = self.language_model.answer_logprobs([prompt], answers)

        self.assert_close(
            [scores[answer] for answer in answers],
            [self.reference_answer(prompt, answer) for answer in answers],
        )

    def test_when_no_prompt_is_given_then_result_is_empty(self):
        self.assertEqual(self.language_model.answer_logprobs([], [" yes"]), [])

    def test_when_one_answer_starts_another_then_error_names_both(self):
        with self.assertRaisesRegex(ValueError, "' yes'.*' yes indeed'"):
            self.language_model.answer_logprobs(["Answer:"], [" yes", " yes indeed"])

    def test_when_an_answer_is_empty_then_error_is_raised(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            self.language_model.answer_logprobs(["Answer:"], [" yes", ""])

    # continuation_token_logprobs

    def test_when_a_continuation_is_scored_then_it_has_one_value_per_token(self):
        continuation = " is a science fiction film"
        expected_length = len(
            self.tokenizer(continuation, add_special_tokens=False)["input_ids"]
        )

        (scores,) = self.language_model.continuation_token_logprobs(
            [("Fact: 'Blade Runner'", continuation)]
        )

        self.assertEqual(len(scores), expected_length)

    def test_when_a_continuation_is_scored_then_it_matches_one_plain_forward_pass(
        self,
    ):
        prefix = f"Context:\n{DOCUMENT}\n\nFact: 'Blade Runner'"

        (scores,) = self.language_model.continuation_token_logprobs(
            [(prefix, " is a film")]
        )

        self.assert_close(scores, self.reference_continuation(prefix, " is a film"))

    def test_when_requests_share_a_prefix_then_each_matches_being_scored_alone(self):
        prefix = f"Context:\n{DOCUMENT}\n\nFact: 'Blade Runner'"
        requests = [
            (prefix, " is a film"),
            ("Fact: 'Blade Runner'", " is a film"),
            (prefix, " is directed by Ridley Scott"),
            ("Fact: 'Blade Runner'", " is directed by Ridley Scott"),
        ]

        together = self.language_model.continuation_token_logprobs(requests)

        for request, scores in zip(requests, together):
            with self.subTest(request=request):
                self.assert_close(scores, self.reference_continuation(*request))

    def test_when_a_continuation_is_empty_then_it_has_no_values(self):
        self.assertEqual(
            self.language_model.continuation_token_logprobs([("Fact: X", "")]), [[]]
        )

    def test_when_no_request_is_given_then_result_is_empty(self):
        self.assertEqual(self.language_model.continuation_token_logprobs([]), [])

    def test_when_a_prefix_has_no_tokens_then_error_names_it(self):
        if self.tokenizer("")["input_ids"]:
            self.skipTest("This tokenizer adds a start token to an empty prefix")

        with self.assertRaisesRegex(ValueError, "Prefix ''"):
            self.language_model.continuation_token_logprobs([("", " is a film")])

    # truncate_to_tokens

    def test_when_text_is_longer_than_the_limit_then_its_first_tokens_are_kept(self):
        ids = self.tokenizer(DOCUMENT, add_special_tokens=False)["input_ids"]

        result = self.language_model.truncate_to_tokens(DOCUMENT, 8)

        self.assertEqual(result, self.tokenizer.decode(ids[:8]))
        self.assertEqual(
            len(self.tokenizer(result, add_special_tokens=False)["input_ids"]), 8
        )

    def test_when_text_is_shorter_than_the_limit_then_it_is_unchanged(self):
        self.assertEqual(
            self.language_model.truncate_to_tokens(DOCUMENT, 10_000), DOCUMENT
        )

    def test_when_the_limit_is_below_one_then_error_names_it(self):
        for max_tokens in (0, -3):
            with self.subTest(max_tokens=max_tokens):
                with self.assertRaisesRegex(ValueError, "max_tokens"):
                    self.language_model.truncate_to_tokens(DOCUMENT, max_tokens)

    def test_when_each_estimator_uses_the_real_model_then_probabilities_are_valid(
        self,
    ):
        atoms = [
            Atom(name="a0", text="{X} is a film", negated_text="{X} is not a film"),
            Atom(name="a1", text="{X} is a novel", negated_text="{X} is not a novel"),
        ]
        candidates = [
            Candidate(entity="Blade Runner (film)", text=DOCUMENT, retrieval_score=1.0),
            Candidate(entity="N/A", text="N/A", retrieval_score=0.0),
        ]
        for estimator_class in (
            TrueFalseEstimator,
            YesNoEstimator,
            NegationConsistentYesNoEstimator,
            ThreeWayEstimator,
            ExpectedVerbalizedEstimator,
            PMIEvidenceGainEstimator,
            ChannelBayesFactorEstimator,
            EntityLikelihoodPMIEstimator,
        ):
            estimator = estimator_class(self.language_model)
            for candidate in candidates:
                with self.subTest(
                    estimator=estimator_class.__name__, entity=candidate.entity
                ):
                    result = estimator.estimate_atoms(atoms, candidate)

                    self.assertEqual(set(result), {"a0", "a1"})
                    for probability in result.values():
                        self.assertGreaterEqual(probability, 0.0)
                        self.assertLessEqual(probability, 1.0)
