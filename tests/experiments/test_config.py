import copy
import unittest
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from llm_bayesian_reasoning.experiments.config import ExperimentConfig

ALL_ESTIMATORS = [
    {"name": "true_false", "kind": "true_false"},
    {"name": "yes_no", "kind": "yes_no", "settings": {"temperature": 2.0}},
    {"name": "negation", "kind": "negation_consistent_yes_no"},
    {
        "name": "three_way_open",
        "kind": "three_way",
        "settings": {"temperature": 1.0, "unknown_weight": 1.0},
    },
    {"name": "verbalized", "kind": "expected_verbalized"},
    {"name": "pmi", "kind": "pmi_evidence_gain"},
    {
        "name": "channel",
        "kind": "channel_bayes_factor",
        "settings": {"temperature": 4.0, "max_document_tokens": 256},
    },
    {"name": "entity_pmi", "kind": "entity_likelihood_pmi"},
]


def config_fields(**changes: Any) -> dict[str, Any]:
    fields = {
        "name": "e5_llama_30q",
        "records_path": "data/records/test_records_30q.jsonl",
        "output_dir": "results",
        "cache_dir": "cache",
        "retriever": {"kind": "e5", "index_path": "indexes/e5"},
        "top_n": 50,
        "ks": [1, 10],
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "estimators": copy.deepcopy(ALL_ESTIMATORS),
    }
    fields.update(changes)
    return fields


class TestExperimentConfig(unittest.TestCase):
    def test_when_all_fields_are_valid_then_config_keeps_them(self):
        config = ExperimentConfig(**config_fields())

        self.assertEqual(
            (config.name, config.top_n, config.ks, config.model),
            ("e5_llama_30q", 50, [1, 10], "meta-llama/Llama-3.1-8B-Instruct"),
        )
        self.assertEqual(
            config.records_path, Path("data/records/test_records_30q.jsonl")
        )
        self.assertEqual(
            [estimator.name for estimator in config.estimators],
            [estimator["name"] for estimator in ALL_ESTIMATORS],
        )

    def test_when_config_is_written_to_json_then_reading_it_back_gives_an_equal_one(
        self,
    ):
        config = ExperimentConfig(**config_fields())

        self.assertEqual(
            ExperimentConfig.model_validate_json(config.model_dump_json()), config
        )

    def test_when_config_is_valid_then_its_run_folder_is_the_name_in_output_dir(self):
        config = ExperimentConfig(**config_fields())

        self.assertEqual(config.run_dir, Path("results/e5_llama_30q"))

    def test_when_run_name_is_not_a_plain_folder_name_then_error_names_the_field(self):
        for name in ("", "a/b", "../up", "has space"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValidationError, "name"):
                    ExperimentConfig(**config_fields(name=name))

    def test_when_top_n_is_below_one_then_error_names_it(self):
        for top_n in (0, -5):
            with self.subTest(top_n=top_n):
                with self.assertRaisesRegex(ValidationError, "top_n"):
                    ExperimentConfig(**config_fields(top_n=top_n))

    def test_when_a_cutoff_is_below_one_then_error_names_the_field(self):
        for ks in ([0], [1, -1]):
            with self.subTest(ks=ks):
                with self.assertRaisesRegex(ValidationError, "ks"):
                    ExperimentConfig(**config_fields(ks=ks))

    def test_when_no_cutoff_is_given_then_error_names_the_field(self):
        with self.assertRaisesRegex(ValidationError, "ks"):
            ExperimentConfig(**config_fields(ks=[]))

    def test_when_a_cutoff_repeats_then_error_names_it(self):
        with self.assertRaisesRegex(ValidationError, "k 10"):
            ExperimentConfig(**config_fields(ks=[1, 10, 10]))

    def test_when_retriever_is_bm25_then_it_needs_only_an_index(self):
        config = ExperimentConfig(
            **config_fields(retriever={"kind": "bm25", "index_path": "indexes/bm25"})
        )

        self.assertEqual(
            (config.retriever.kind, config.retriever.index_path),
            ("bm25", Path("indexes/bm25")),
        )

    def test_when_retriever_is_e5_without_encoder_then_the_e5_base_model_is_used(
        self,
    ):
        config = ExperimentConfig(**config_fields())

        self.assertEqual(config.retriever.query_encoder, "intfloat/e5-base-v2")

    def test_when_retriever_kind_is_unknown_then_error_is_raised(self):
        with self.assertRaises(ValidationError):
            ExperimentConfig(
                **config_fields(retriever={"kind": "dpr", "index_path": "x"})
            )

    def test_when_bm25_is_given_a_query_encoder_then_error_names_it(self):
        with self.assertRaisesRegex(ValidationError, "query_encoder"):
            ExperimentConfig(
                **config_fields(
                    retriever={
                        "kind": "bm25",
                        "index_path": "x",
                        "query_encoder": "intfloat/e5-base-v2",
                    }
                )
            )

    def test_when_no_estimator_is_given_then_error_names_the_field(self):
        with self.assertRaisesRegex(ValidationError, "estimators"):
            ExperimentConfig(**config_fields(estimators=[]))

    def test_when_two_estimators_share_a_name_then_error_names_it(self):
        estimators = [
            {"name": "yes_no", "kind": "yes_no"},
            {"name": "yes_no", "kind": "yes_no", "settings": {"temperature": 2.0}},
        ]

        with self.assertRaisesRegex(ValidationError, "'yes_no'"):
            ExperimentConfig(**config_fields(estimators=estimators))

    def test_when_an_estimator_name_is_not_a_plain_file_name_then_error_names_it(
        self,
    ):
        for name in ("", "a/b", "has space"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValidationError, "name"):
                    ExperimentConfig(
                        **config_fields(estimators=[{"name": name, "kind": "yes_no"}])
                    )

    def test_when_an_estimator_kind_is_unknown_then_error_names_the_field(self):
        with self.assertRaisesRegex(ValidationError, "kind"):
            ExperimentConfig(
                **config_fields(estimators=[{"name": "x", "kind": "contrastive"}])
            )

    def test_when_a_setting_is_a_whole_number_then_it_stays_an_integer(self):
        config = ExperimentConfig(**config_fields())

        channel = next(e for e in config.estimators if e.name == "channel")
        self.assertIs(type(channel.settings["max_document_tokens"]), int)

    def test_when_a_setting_does_not_belong_to_the_estimator_then_error_names_it(
        self,
    ):
        for kind, setting in (
            ("true_false", "temperature"),
            ("yes_no", "unknown_weight"),
            ("channel_bayes_factor", "temprature"),
        ):
            with self.subTest(kind=kind, setting=setting):
                with self.assertRaisesRegex(ValidationError, f"'{setting}'"):
                    ExperimentConfig(
                        **config_fields(
                            estimators=[
                                {"name": "x", "kind": kind, "settings": {setting: 1.0}}
                            ]
                        )
                    )

    def test_when_a_setting_value_is_invalid_then_error_names_the_setting(self):
        for kind, setting, value in (
            ("yes_no", "temperature", 0.0),
            ("pmi_evidence_gain", "temperature", -1.0),
            ("three_way", "unknown_weight", 2.0),
            ("channel_bayes_factor", "max_document_tokens", 0),
        ):
            with self.subTest(kind=kind, setting=setting):
                with self.assertRaisesRegex(ValidationError, setting):
                    ExperimentConfig(
                        **config_fields(
                            estimators=[
                                {
                                    "name": "x",
                                    "kind": kind,
                                    "settings": {setting: value},
                                }
                            ]
                        )
                    )

    def test_when_a_required_field_is_missing_then_error_names_it(self):
        for field in ("name", "records_path", "retriever", "top_n", "ks", "model"):
            with self.subTest(field=field):
                fields = config_fields()
                del fields[field]

                with self.assertRaisesRegex(ValidationError, field):
                    ExperimentConfig(**fields)

    def test_when_an_unknown_field_is_given_then_error_names_it(self):
        with self.assertRaisesRegex(ValidationError, "batch_size"):
            ExperimentConfig(**config_fields(batch_size=8))

    def test_when_no_quantization_is_given_then_the_model_is_not_quantized(self):
        self.assertIsNone(ExperimentConfig(**config_fields()).quantization)

    def test_when_4bit_quantization_is_given_then_it_is_kept(self):
        config = ExperimentConfig(**config_fields(quantization="4bit"))

        self.assertEqual(config.quantization, "4bit")

    def test_when_quantization_is_unknown_then_error_names_the_field(self):
        for quantization in ("8bit", "nf4", ""):
            with self.subTest(quantization=quantization):
                with self.assertRaisesRegex(ValidationError, "quantization"):
                    ExperimentConfig(**config_fields(quantization=quantization))
