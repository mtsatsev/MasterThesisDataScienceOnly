#!/usr/bin/env python3
"""
Run every estimator of a config on its queries, then write the metrics.

    uv run python scripts/run_experiments.py --config configs/e5_llama_30q.json

Each query is retrieved once and scored by every estimator; results go to
<output_dir>/<name>/<estimator>.jsonl as they are made, so an interrupted run
resumes where it stopped. Restarting a run folder with a different setup is
refused. Metrics per estimator are written to <output_dir>/<name>/metrics.json.
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from llm_bayesian_reasoning.experiments.config import E5Config, ExperimentConfig
from llm_bayesian_reasoning.experiments.factory import build_estimators, build_retriever
from llm_bayesian_reasoning.experiments.loaders import (
    load_language_model,
    load_query_encoder,
)
from llm_bayesian_reasoning.experiments.run_folder import prepare_run_folder
from llm_bayesian_reasoning.experiments.runner import run_experiment
from llm_bayesian_reasoning.metrics.evaluate_results import evaluate_results
from llm_bayesian_reasoning.records.query_record import load_query_records


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument(
        "--config", type=Path, required=True, help="The experiment config (JSON)."
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()

    # Everything that can fail fast happens before the model is loaded.
    config = ExperimentConfig.model_validate_json(
        arguments.config.read_text(encoding="utf-8")
    )
    prepare_run_folder(config)
    records = load_query_records(config.records_path)
    print(
        f"Run {config.run_dir}: {len(records)} queries, {len(config.estimators)} estimators"
    )

    query_encoder = None
    if isinstance(config.retriever, E5Config):
        query_encoder = load_query_encoder(config.retriever.query_encoder)
    retriever = build_retriever(config, query_encoder)
    language_model = load_language_model(config.model, config.quantization)
    estimators = build_estimators(config, language_model)

    with tqdm(total=len(records), desc=config.name, unit="query") as progress:
        run_experiment(
            records,
            retriever,
            estimators,
            config.top_n,
            on_query_done=lambda _: progress.update(),
        )

    metrics = {
        name: evaluate_results(store.load(), records, config.ks)
        for name, (_, store) in estimators.items()
    }
    metrics_path = config.run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    columns = [
        f"{ordering}_NDCG@{config.ks[-1]}"
        for ordering in ("retrieval", "reranked", "oracle")
    ]
    print(f"\n{'estimator':<24}" + "".join(f"{column:>24}" for column in columns))
    for name, values in metrics.items():
        print(f"{name:<24}" + "".join(f"{values[column]:>24.4f}" for column in columns))
    print(f"\nAll metrics: {metrics_path}")


if __name__ == "__main__":
    main()
