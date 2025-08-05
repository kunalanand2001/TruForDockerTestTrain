"""
FastAPI app:
- simple HTML form at GET /
- JSON API at POST /run for programmatic use
"""

from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from typing import List

from mlops.model_registry import get_model_specs
from mlops.session_runner import run_selected_models

app = FastAPI(title="Forgery Detection Inference API")

_loaded_models = {}  # populated in start_webapp()

def start_webapp(loaded_models):
    global _loaded_models
    _loaded_models = loaded_models
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

@app.get("/", response_class=HTMLResponse)
def home():
    specs = get_model_specs()
    model_options = "".join(
        f'<label><input type="checkbox" name="models" value="{m}"> {m}</label><br>'
        for m in specs.keys()
    )
    return f"""
    <h1>Forgery Detection</h1>
    <form action="/run" method="post">
      <label>Input Path in Container (e.g. /data): 
        <input type="text" name="input_path" value="/data">
      </label><br><br>
      <strong>Select Models:</strong><br>
      {model_options}
      <br>
      <button type="submit">Run</button>
    </form>
    """

@app.post("/run")
def run(
    models: List[str] = Form(...),
    input_path: str = Form(...),
):
    # Write under /app/output (container local). Mount host volume to persist.
    results = run_selected_models(_loaded_models, models, input_path, base_output="/app/output")
    return {"status": "ok", "results": results}

@app.get("/models")
def list_models():
    return {"models": list(get_model_specs().keys())}
