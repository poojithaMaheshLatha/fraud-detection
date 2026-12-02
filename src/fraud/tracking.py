"""Experiment tracking: MLflow when installed (runs + model registry), a local JSON log otherwise."""
from __future__ import annotations

import json
import time
from pathlib import Path

REGISTERED_NAME = "fraud-detector"


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float)) and v is not None and v == v:
            out[key] = float(v)
    return out


class Tracker:
    def __init__(self, root: Path, experiment: str = "fraud-detection"):
        self.root, self.experiment = root, experiment
        self.params: dict = {}
        self.metrics: dict = {}
        self.status = "local-json"
        try:
            import mlflow

            self.mlflow = mlflow
            # SQLite backend so the model registry works locally with no server
            mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
            mlflow.set_experiment(experiment)
            self.status = "mlflow"
        except Exception:
            self.mlflow = None

    def __enter__(self):
        if self.mlflow:
            try:
                self.run = self.mlflow.start_run(run_name=time.strftime("train-%Y%m%d-%H%M%S"))
            except Exception as e:
                self.mlflow, self.status = None, f"local-json (mlflow failed: {type(e).__name__})"
        return self

    def log_params(self, params: dict) -> None:
        self.params.update(params)
        if self.mlflow:
            self.mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def log_metrics(self, metrics: dict, prefix: str = "") -> None:
        flat = _flatten(metrics, prefix)
        self.metrics.update(flat)
        if self.mlflow:
            self.mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in flat.items()})

    def log_artifacts(self, folder: Path) -> None:
        if self.mlflow:
            self.mlflow.log_artifacts(str(folder), artifact_path=folder.name)

    def register_model(self, bundle_dir: Path, code_dir: Path) -> str:
        """Log the model bundle as an MLflow pyfunc and register it as `fraud-detector`."""
        if not self.mlflow:
            return "skipped (MLflow not installed)"
        try:
            from fraud.serving import MlflowFraudModel

            kw = {"python_model": MlflowFraudModel(), "artifacts": {"bundle": str(bundle_dir)},
                  "code_paths": [str(code_dir)], "registered_model_name": REGISTERED_NAME}
            try:
                self.mlflow.pyfunc.log_model(name="model", **kw)  # MLflow 3
            except TypeError:
                self.mlflow.pyfunc.log_model(artifact_path="model", **kw)  # MLflow 2
            return f"registered as '{REGISTERED_NAME}'"
        except Exception as e:
            return f"registration skipped ({type(e).__name__}: {str(e)[:120]})"

    def __exit__(self, *exc):
        runs = self.root / "artifacts" / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / time.strftime("run-%Y%m%d-%H%M%S.json")).write_text(
            json.dumps({"params": self.params, "metrics": self.metrics, "tracker": self.status}, indent=2, default=str))
        if self.mlflow:
            self.mlflow.end_run()
        return False
