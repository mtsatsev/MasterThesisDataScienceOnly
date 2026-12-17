from pydantic import ValidationError

from llm_bayesian_reasoning.experiments.config import ExperimentConfig


def prepare_run_folder(config: ExperimentConfig) -> None:
    """
    Create the run folder, or check that resuming it keeps the same setup.

    A run folder holds results of one setup: every setting except the estimator
    list must match the saved config.json, and an estimator kept under the same
    name must keep its kind and settings. Estimators may be added or left out;
    the saved config is then updated.

    Args:
        config (ExperimentConfig):
            The config this run is started with.
    """
    path = config.run_dir / "config.json"
    if path.exists():
        try:
            saved = ExperimentConfig.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except ValidationError:
            raise ValueError(f"{path} is not a valid saved config")
        for field in ExperimentConfig.model_fields:
            if field != "estimators" and getattr(saved, field) != getattr(
                config, field
            ):
                raise ValueError(
                    f"Run {config.run_dir} was started with another {field}; "
                    "use a new run name for a different setup"
                )
        previous = {estimator.name: estimator for estimator in saved.estimators}
        for estimator in config.estimators:
            if estimator.name in previous and previous[estimator.name] != estimator:
                raise ValueError(
                    f"Estimator {estimator.name!r} of run {config.run_dir} has other "
                    "settings than before; give it a new name"
                )
        if saved == config:
            return
    config.run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
