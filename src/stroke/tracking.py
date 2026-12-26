"""Log a training run to a local MLflow store. Needs the optional ``tracking`` extra."""

import logging
import os
from pathlib import Path

from sklearn.pipeline import Pipeline

from stroke.config import CV_FOLDS, PROJECT_ROOT

# MLflow sends usage data by default. It reads this setting when it is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402

logger = logging.getLogger(__name__)

EXPERIMENT = "stroke"
TRACKING_DB = PROJECT_ROOT / "mlflow.db"
ARTIFACTS_DIR = PROJECT_ROOT / "mlruns"
# skops doesn't know these two, but both are harmless: a column type and a decision tree.
TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def log_run(
    metrics: dict[str, object], model: Pipeline, cv_repeats: int, report_files: list[Path]
) -> None:
    """Record one run's settings, metrics, reports and fitted model. No patient rows are logged."""
    mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        # Set explicitly, because the default is a folder in the current directory.
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run() as run:
        settings = ("best_model", "target_recall", "random_state", "n_train", "n_test")
        mlflow.log_params({name: metrics[name] for name in settings})
        mlflow.log_params({"cv_folds": CV_FOLDS, "cv_repeats": cv_repeats})
        mlflow.log_metric("threshold", metrics["threshold"])
        mlflow.log_metrics(
            {
                f"test_{name}": value
                for name, value in metrics["test"].items()
                if isinstance(value, float)
            }
        )
        mlflow.log_metrics(
            {
                f"cv_{model_name}_{metric}": summary["mean"]
                for model_name, scores in metrics["cv"].items()
                for metric, summary in scores.items()
            }
        )
        for path in report_files:
            mlflow.log_artifact(str(path), artifact_path="reports")
        # Saved as skops, which refuses unknown types on loading (pickle can run any code).
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=TRUSTED_TYPES)
        logger.info("Logged MLflow run %s to %s", run.info.run_name, TRACKING_DB)
