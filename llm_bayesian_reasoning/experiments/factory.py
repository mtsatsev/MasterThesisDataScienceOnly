import inspect
from pathlib import Path

from llm_bayesian_reasoning.estimators.language_model import LanguageModel
from llm_bayesian_reasoning.experiments.cached_estimator import CachedEstimator
from llm_bayesian_reasoning.experiments.cached_retriever import CachedRetriever
from llm_bayesian_reasoning.experiments.config import (
    ESTIMATOR_CLASSES,
    BM25Config,
    E5Config,
    EstimatorConfig,
    ExperimentConfig,
)
from llm_bayesian_reasoning.experiments.results_store import ResultsStore
from llm_bayesian_reasoning.retrievers.bm25 import BM25Retriever
from llm_bayesian_reasoning.retrievers.e5 import E5Retriever, QueryEncoder
from llm_bayesian_reasoning.retrievers.retriever import Retriever


def _flat(text: str | Path) -> str:
    """Return a path or model name as one file name part, "/" becoming "__"."""
    return str(text).replace("/", "__")


def _number(value: int | float) -> str:
    """Return a setting value in one exact form: 2 and 2.0 both become "2"."""
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def atom_cache_path(config: ExperimentConfig, estimator: EstimatorConfig) -> Path:
    """
    Return the atom score cache of one estimator: one file per model, estimator
    kind and settings, with defaults filled in, so equal settings share a file.

    Args:
        config (ExperimentConfig):
            The run, for its cache folder and model.
        estimator (EstimatorConfig):
            The estimator, for its kind and settings.

    Returns:
        Path: cache_dir/atoms/<model>[__<quantization>]/<kind>[__<setting>=<value>...].jsonl
    """
    parameters = inspect.signature(
        ESTIMATOR_CLASSES[estimator.kind].__init__
    ).parameters
    settings = {
        name: parameter.default
        for name, parameter in parameters.items()
        if name not in ("self", "language_model")
    }
    settings.update(estimator.settings)
    file_name = str(estimator.kind) + "".join(
        f"__{name}={_number(value)}" for name, value in sorted(settings.items())
    )
    model_folder = _flat(config.model)
    if config.quantization is not None:
        model_folder += f"__{config.quantization}"
    return config.cache_dir / "atoms" / model_folder / f"{file_name}.jsonl"


def retrieval_cache_path(config: ExperimentConfig) -> Path:
    """
    Return the pool cache of the run's retriever, index and (for E5) encoder.

    Args:
        config (ExperimentConfig):
            The run, for its cache folder and retriever.

    Returns:
        Path: cache_dir/retrieval/<kind>[__<encoder>]__<index>.jsonl
    """
    retriever = config.retriever
    parts = [retriever.kind]
    if isinstance(retriever, E5Config):
        parts.append(_flat(retriever.query_encoder))
    parts.append(_flat(retriever.index_path))
    return config.cache_dir / "retrieval" / ("__".join(parts) + ".jsonl")


def build_estimators(
    config: ExperimentConfig, language_model: LanguageModel
) -> dict[str, tuple[CachedEstimator, ResultsStore]]:
    """
    Return every estimator of the run on one shared language model, each cached
    and paired with the store for its results, in config order.

    Args:
        config (ExperimentConfig):
            The run.
        language_model (LanguageModel):
            The loaded model all estimators share.

    Returns:
        dict[str, tuple[CachedEstimator, ResultsStore]]: A dictionary mapping each
            estimator name to its cached estimator and results store.
    """
    estimators = {}
    for estimator_config in config.estimators:
        estimator_class = ESTIMATOR_CLASSES[estimator_config.kind]
        estimator = estimator_class(language_model, **estimator_config.settings)
        estimators[estimator_config.name] = (
            CachedEstimator(estimator, atom_cache_path(config, estimator_config)),
            ResultsStore(config.run_dir / f"{estimator_config.name}.jsonl"),
        )
    return estimators


def build_retriever(
    config: ExperimentConfig, query_encoder: QueryEncoder | None
) -> CachedRetriever:
    """
    Return the run's retriever, wrapped in its pool cache.

    Args:
        config (ExperimentConfig):
            The run, for its retriever settings.
        query_encoder (QueryEncoder | None):
            The loaded E5 query encoder; only needed for an E5 retriever.

    Returns:
        CachedRetriever: The cached BM25 or E5 retriever.
    """
    retriever: Retriever
    match config.retriever:
        case BM25Config(index_path=index_path):
            retriever = BM25Retriever(index_path)
        case E5Config(index_path=index_path):
            if query_encoder is None:
                raise ValueError("An E5 retriever needs a query encoder")
            retriever = E5Retriever(index_path, query_encoder)
    return CachedRetriever(retriever, retrieval_cache_path(config))
