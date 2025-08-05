
"""
Model registry: defines what models exist, where their weights live,
and which load/inference functions to call.

You can easily replace TruFor_Second later with a different model by
changing WEIGHTS_2 + load/infer functions.
"""

import os

from inference.trufor_infer import load_trufor_model, run_trufor_inference
from inference.trufor_second_infer import load_trufor_second_model, run_trufor_second_inference

# Default weight locations inside container (after unzip in Dockerfile)
WEIGHTS_1 = "/app/weights/trufor.pth.tar"          # folder; loader finds first .pth/.pt inside
WEIGHTS_2 = "/app/weights/trufor.pth.tar"          # reuse same for now; change later for new model

assert os.path.exists(WEIGHTS_1), f"Weight file not found: {WEIGHTS_1}"
assert os.path.exists(WEIGHTS_2), f"Weight file not found: {WEIGHTS_2}"

def get_model_specs():
    return {
        "TruFor": {
            "weights": WEIGHTS_1,
            "load_fn": load_trufor_model,
            "infer_fn": run_trufor_inference,
        },
        "TruFor_Second": {
            "weights": WEIGHTS_2,
            "load_fn": load_trufor_second_model,
            "infer_fn": run_trufor_second_inference,
        },
    }
