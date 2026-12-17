import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from llm_bayesian_reasoning.experiments.config import ExperimentConfig
from llm_bayesian_reasoning.experiments.run_folder import prepare_run_folder


class TestPrepareRunFolder(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output_dir = Path(directory.name) / "results"
        self.config_path = self.output_dir / "e5_30q" / "config.json"

    def config(self, **changes: Any) -> ExperimentConfig:
        fields = {
            "name": "e5_30q",
            "records_path": "records.jsonl",
            "output_dir": str(self.output_dir),
            "retriever": {"kind": "e5", "index_path": "index/e5"},
            "top_n": 50,
            "ks": [1, 10],
            "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "estimators": [
                {"name": "true_false", "kind": "true_false"},
                {"name": "yes_no", "kind": "yes_no"},
            ],
        }
        fields.update(changes)
        return ExperimentConfig(**fields)

    def saved(self) -> ExperimentConfig:
        return ExperimentConfig.model_validate_json(
            self.config_path.read_text(encoding="utf-8")
        )

    def test_when_the_run_is_new_then_its_folder_and_config_are_created(self):
        prepare_run_folder(self.config())

        self.assertEqual(self.saved(), self.config())

    def test_when_the_same_config_runs_again_then_it_is_accepted_unchanged(self):
        prepare_run_folder(self.config())
        before = self.config_path.read_text(encoding="utf-8")

        prepare_run_folder(self.config())

        self.assertEqual(self.config_path.read_text(encoding="utf-8"), before)

    def test_when_a_run_setting_changed_then_error_names_the_folder_and_setting(self):
        changes = {
            "top_n": {"top_n": 20},
            "model": {"model": "gpt2"},
            "retriever": {"retriever": {"kind": "bm25", "index_path": "index/bm25"}},
            "quantization": {"quantization": "4bit"},
            "records_path": {"records_path": "other.jsonl"},
        }
        for setting, change in changes.items():
            with self.subTest(setting=setting):
                prepare_run_folder(self.config())

                with self.assertRaisesRegex(ValueError, f"e5_30q.*{setting}"):
                    prepare_run_folder(self.config(**change))

    def test_when_a_change_is_refused_then_the_saved_config_is_unchanged(self):
        prepare_run_folder(self.config())
        before = self.config_path.read_text(encoding="utf-8")

        with self.assertRaises(ValueError):
            prepare_run_folder(self.config(top_n=20))

        self.assertEqual(self.config_path.read_text(encoding="utf-8"), before)

    def test_when_an_estimator_is_added_then_the_run_accepts_and_saves_it(self):
        prepare_run_folder(self.config())
        extended = self.config(
            estimators=[
                {"name": "true_false", "kind": "true_false"},
                {"name": "yes_no", "kind": "yes_no"},
                {"name": "pmi", "kind": "pmi_evidence_gain"},
            ]
        )

        prepare_run_folder(extended)

        self.assertEqual(self.saved(), extended)

    def test_when_an_estimator_is_left_out_then_the_run_accepts_it(self):
        prepare_run_folder(self.config())
        smaller = self.config(estimators=[{"name": "yes_no", "kind": "yes_no"}])

        prepare_run_folder(smaller)

        self.assertEqual(self.saved(), smaller)

    def test_when_an_estimator_keeps_its_name_but_changes_then_error_names_it(self):
        prepare_run_folder(self.config())
        changed = self.config(
            estimators=[
                {"name": "true_false", "kind": "true_false"},
                {"name": "yes_no", "kind": "yes_no", "settings": {"temperature": 2}},
            ]
        )

        with self.assertRaisesRegex(ValueError, "'yes_no'"):
            prepare_run_folder(changed)

    def test_when_the_saved_config_is_broken_then_error_names_the_file(self):
        self.config_path.parent.mkdir(parents=True)
        self.config_path.write_text("{not json", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, r"config\.json"):
            prepare_run_folder(self.config())

    def test_when_the_config_is_saved_then_it_is_readable_json(self):
        prepare_run_folder(self.config())

        self.assertEqual(
            json.loads(self.config_path.read_text(encoding="utf-8"))["name"], "e5_30q"
        )
