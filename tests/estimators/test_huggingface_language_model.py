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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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

    # next_token_logprobs

    def test_when_prompts_are_scored_then_each_gets_exactly_the_requested_tokens(self):
        result = self.language_model.next_token_logprobs(
            ["Is the sky blue? Answer:", "Is grass red? Answer:"], [" yes", " no"]
        )

        self.assertEqual([set(scores) for scores in result], [{" yes", " no"}] * 2)

    def test_when_a_prompt_is_scored_then_it_matches_one_plain_forward_pass(self):
        prompt = f"{DOCUMENT}\n'Blade Runner' is a film. Is this phrase true or false?"

        (scores,) = self.language_model.next_token_logprobs(
            [prompt], [" True", " False"]
        )

        self.assert_close(
            [scores[" True"], scores[" False"]],
            [
                self.reference_next_token(prompt, " True"),
                self.reference_next_token(prompt, " False"),
            ],
        )

    def test_when_prompts_share_a_prefix_then_each_matches_being_scored_alone(self):
        prompts = [
            f"Context:\n{DOCUMENT}\n\nStatement: it is a film\n\nAnswer:",
            f"Context:\n{DOCUMENT}\n\nStatement: it is a novel\n\nAnswer:",
            f"Context:\n{DOCUMENT}\n\nStatement: it is from 1982\n\nAnswer:",
        ]

        together = self.language_model.next_token_logprobs(prompts, [" yes", " no"])

        for prompt, scores in zip(prompts, together):
            with self.subTest(prompt=prompt[-30:]):
                self.assert_close(
                    [scores[" yes"], scores[" no"]],
                    [
                        self.reference_next_token(prompt, " yes"),
                        self.reference_next_token(prompt, " no"),
                    ],
                )

    def test_when_prompts_share_nothing_then_each_matches_being_scored_alone(self):
        prompts = ["Blade Runner is a film. Answer:", "Zettel is a book. Answer:"]

        together = self.language_model.next_token_logprobs(prompts, [" yes"])

        for prompt, scores in zip(prompts, together):
            with self.subTest(prompt=prompt):
                self.assert_close(
                    [scores[" yes"]], [self.reference_next_token(prompt, " yes")]
                )

    def test_when_no_prompt_is_given_then_result_is_empty(self):
        self.assertEqual(self.language_model.next_token_logprobs([], [" yes"]), [])

    def test_when_a_token_is_not_a_single_model_token_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "' Supercalifragilistic'"):
            self.language_model.next_token_logprobs(
                ["Answer:"], [" yes", " Supercalifragilistic"]
            )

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
