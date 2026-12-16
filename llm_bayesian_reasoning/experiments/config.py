import inspect
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_bayesian_reasoning.estimators.channel_bayes_factor import (
    ChannelBayesFactorEstimator,
)
from llm_bayesian_reasoning.estimators.entity_likelihood_pmi import (
    EntityLikelihoodPMIEstimator,
)
from llm_bayesian_reasoning.estimators.expected_verbalized import (
    ExpectedVerbalizedEstimator,
)
from llm_bayesian_reasoning.estimators.language_model import LanguageModel
from llm_bayesian_reasoning.estimators.negation_consistent_yes_no import (
    NegationConsistentYesNoEstimator,
)
from llm_bayesian_reasoning.estimators.pmi_evidence_gain import PMIEvidenceGainEstimator
from llm_bayesian_reasoning.estimators.three_way import ThreeWayEstimator
from llm_bayesian_reasoning.estimators.true_false import TrueFalseEstimator
from llm_bayesian_reasoning.estimators.yes_no import YesNoEstimator


class EstimatorKind(StrEnum):
    """The estimators a run can use, by the name a config gives them."""

    TRUE_FALSE = "true_false"
    YES_NO = "yes_no"
    NEGATION_CONSISTENT_YES_NO = "negation_consistent_yes_no"
    THREE_WAY = "three_way"
    EXPECTED_VERBALIZED = "expected_verbalized"
    PMI_EVIDENCE_GAIN = "pmi_evidence_gain"
    CHANNEL_BAYES_FACTOR = "channel_bayes_factor"
    ENTITY_LIKELIHOOD_PMI = "entity_likelihood_pmi"


ESTIMATOR_CLASSES: dict[EstimatorKind, type] = {
    EstimatorKind.TRUE_FALSE: TrueFalseEstimator,
    EstimatorKind.YES_NO: YesNoEstimator,
    EstimatorKind.NEGATION_CONSISTENT_YES_NO: NegationConsistentYesNoEstimator,
    EstimatorKind.THREE_WAY: ThreeWayEstimator,
    EstimatorKind.EXPECTED_VERBALIZED: ExpectedVerbalizedEstimator,
    EstimatorKind.PMI_EVIDENCE_GAIN: PMIEvidenceGainEstimator,
    EstimatorKind.CHANNEL_BAYES_FACTOR: ChannelBayesFactorEstimator,
    EstimatorKind.ENTITY_LIKELIHOOD_PMI: EntityLikelihoodPMIEstimator,
}
PLAIN_NAME = r"^[A-Za-z0-9_.-]+$"


class BM25Config(BaseModel):
    """A BM25 retriever over a prebuilt bm25s index."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["bm25"]
    index_path: Path


class E5Config(BaseModel):
    """An E5 retriever over a prebuilt embedding index."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["e5"]
    index_path: Path
    query_encoder: str = "intfloat/e5-base-v2"


class EstimatorConfig(BaseModel):
    """One estimator of a run: its results name, kind and constructor settings."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=PLAIN_NAME)
    kind: EstimatorKind
    settings: dict[str, int | float] = {}

    @model_validator(mode="after")
    def validate_settings(self) -> Self:
        """Reject settings the estimator does not take, then let it check values."""
        estimator_class = ESTIMATOR_CLASSES[self.kind]
        parameters = inspect.signature(estimator_class.__init__).parameters
        allowed = set(parameters) - {"self", "language_model"}
        for setting in self.settings:
            if setting not in allowed:
                raise ValueError(f"{self.kind} has no setting {setting!r}")
        estimator_class(cast(LanguageModel, None), **self.settings)
        return self


class ExperimentConfig(BaseModel):
    """Everything one run needs, checked before any model is loaded."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=PLAIN_NAME)
    records_path: Path
    output_dir: Path = Path("results")
    cache_dir: Path = Path("cache")
    retriever: Annotated[BM25Config | E5Config, Field(discriminator="kind")]
    top_n: int = Field(ge=1)
    ks: list[Annotated[int, Field(ge=1)]] = Field(min_length=1)
    model: str = Field(min_length=1)
    quantization: Literal["4bit"] | None = None
    estimators: list[EstimatorConfig] = Field(min_length=1)

    @property
    def run_dir(self) -> Path:
        """Return the folder of this run's results: output_dir / name."""
        return self.output_dir / self.name

    @model_validator(mode="after")
    def validate_uniqueness(self) -> Self:
        """Reject a repeated cutoff and two estimators with the same name."""
        cutoffs: set[int] = set()
        for k in self.ks:
            if k in cutoffs:
                raise ValueError(f"ks repeats k {k}")
            cutoffs.add(k)
        names: set[str] = set()
        for estimator in self.estimators:
            if estimator.name in names:
                raise ValueError(f"Estimator name {estimator.name!r} is used twice")
            names.add(estimator.name)
        return self
