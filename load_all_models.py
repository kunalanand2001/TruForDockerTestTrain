"""
Container entrypoint.

- Locates & loads all models defined in mlops/model_registry.py.
- Starts the FastAPI server and passes loaded models into it.

This file assumes project_root is /app in the container (set in Dockerfile WORKDIR).
"""

import os
import torch

from mlops.model_registry import get_model_specs
from webapp.app import start_webapp

def _device_from_env() -> str:
    # USE_GPU=1 env var triggers CUDA if available
    use_gpu = os.environ.get("USE_GPU", "0") == "1"
    if use_gpu and torch.cuda.is_available():
        return "cuda:0"
    return "cpu"

def load_all_models():
    device = _device_from_env()
    specs = get_model_specs()
    loaded = {}
    for name, spec in specs.items():
        print(f"[Init] Loading {name} on {device} ...")
        model = spec["load_fn"](weight_path=spec["weights"], device=device)
        loaded[name] = {
            "spec": spec,
            "model": model,
            "device": device,
        }
    return loaded

if __name__ == "__main__":
    loaded_models = load_all_models()
    print(f"[Init] Loaded models: {list(loaded_models.keys())}")
    start_webapp(loaded_models)  # blocks (uvicorn)
