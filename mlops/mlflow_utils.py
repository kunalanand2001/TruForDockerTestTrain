"""
MLflow helpers.

We log one run per model execution. If you want session-level grouping,
wrap calls in an outer mlflow.start_run(nested=False) and call these nested=True.
"""

import mlflow
import os
from typing import Dict, Any

# local file-based store; override via env MLFLOW_TRACKING_URI at run time if needed
DEFAULT_URI = "file:/app/mlruns"
DEFAULT_EXPERIMENT = "ForgeryDetection"

def _init_mlflow():
    if not mlflow.get_tracking_uri():
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", DEFAULT_EXPERIMENT))

def log_full_model_run(
    model_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    artifact_root: str,
    model_obj=None,
):
    _init_mlflow()
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifact_root and os.path.isdir(artifact_root):
            mlflow.log_artifacts(artifact_root, artifact_path=model_name)
        if model_obj is not None:
            try:
                import mlflow.pytorch as mlflow_pytorch
                mlflow_pytorch.log_model(model_obj, artifact_path=f"{model_name}_model")
            except Exception as e:
                print(f"[MLflow] WARNING: could not log model: {e}")
