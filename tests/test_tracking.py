import json
import subprocess
import sys
from functools import partial

import numpy as np
import pytest

from stroke import cli
from stroke.config import FEATURES
from stroke.explain import odds_ratios
from stroke.model import run_training


def test_mlflow_is_not_imported_without_the_flag():
    code = "import sys, stroke.cli; sys.exit('mlflow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_track_without_mlflow_explains_how_to_install_it(monkeypatch, caplog):
    monkeypatch.setattr(cli, "find_spec", lambda name: None)
    assert cli.main(["train", "--track"]) == 1
    assert "uv sync --extra tracking" in caplog.text


def test_tracked_run_matches_metrics_json(synthetic_df, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setattr("stroke.model.CV_REPEATS", 2)
    monkeypatch.setattr("stroke.model.odds_ratios", partial(odds_ratios, resamples=20))
    monkeypatch.setattr("stroke.tracking.TRACKING_DB", tmp_path / "mlflow.db")
    monkeypatch.setattr("stroke.tracking.ARTIFACTS_DIR", tmp_path / "mlruns")

    run_training(synthetic_df, tmp_path / "reports", track=True)

    saved = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    runs = mlflow.search_runs(experiment_names=["stroke"], output_format="list")
    assert len(runs) == 1
    logged = runs[0].data
    assert logged.metrics["test_recall"] == saved["test"]["recall"]
    assert logged.metrics["threshold"] == saved["threshold"]
    assert (
        logged.metrics["cv_logistic_regression_pr_auc"]
        == (saved["cv"]["logistic_regression"]["pr_auc"]["mean"])
    )
    assert logged.params["best_model"] == saved["best_model"]

    model = mlflow.sklearn.load_model(
        mlflow.search_logged_models(output_format="list")[0].model_uri
    )
    risk = model.predict_proba(synthetic_df[FEATURES])[:, 1]
    assert np.all((risk >= 0) & (risk <= 1))
