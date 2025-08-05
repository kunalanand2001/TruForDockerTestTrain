"""
Session runner: given loaded models and user-selected models, run inference
and log everything to MLflow.
"""

import os
from typing import Dict, List

from mlops.model_registry import get_model_specs
from mlops.mlflow_utils import log_full_model_run

def run_selected_models(
    loaded_models: Dict[str, Dict],
    selected_models: List[str],
    input_path: str,
    base_output: str = "/app/output",
):
    """
    loaded_models: from load_all_models.py {model_name: {"spec":spec_dict,"model":model_obj,"device":...}, ...}
    selected_models: list of model names to run
    input_path: path to images (must exist inside container; e.g. /data mount)
    base_output: where to write per-model artifacts
    """
    os.makedirs(base_output, exist_ok=True)
    specs = get_model_specs()
    results = {}

    for model_name in selected_models:
        if model_name not in loaded_models:
            results[model_name] = {"error": "not loaded"}
            continue

        spec = specs[model_name]
        model = loaded_models[model_name]["model"]
        device = loaded_models[model_name]["device"]

        # Per-model artifact root
        artifact_root = os.path.join(base_output, model_name)
        os.makedirs(artifact_root, exist_ok=True)

        print(f"[Session] Running {model_name} on {input_path}...")
        metrics, artifact_root = spec["infer_fn"](model, input_path, artifact_root, device=device)

        # Log to MLflow
        params = {
            "input_path": input_path,
            "device": device,
            "weights": spec["weights"],
        }
        log_full_model_run(model_name, params, metrics, artifact_root, model_obj=model)

        results[model_name] = {
            "metrics": metrics,
            "artifact_root": artifact_root,
        }

    return results
