FROM pytorch/pytorch:1.11.0-cuda11.3-cudnn8-runtime
SHELL ["/bin/bash","-c"]

# OS deps
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y apt-utils wget unzip git && \
    rm -rf /var/lib/apt/lists/*

# Python deps
RUN pip install --upgrade pip && \
    pip install tqdm "yacs>=0.1.8" numpy==1.21.5 fastapi uvicorn mlflow pandas pillow
    
    # RUN pip uninstall -y timm && pip install timm==0.6.13
    RUN pip install timm==0.6.13
    RUN pip install python-multipart

# Copy everything into /app
WORKDIR /app
ADD . /app

# Download TruFor weights (unzipped to /app)
RUN wget -q -c https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip
RUN unzip -q -n TruFor_weights.zip && rm TruFor_weights.zip

# Ensure Python finds your src modules
ENV PYTHONPATH=/app:/app/src:$PYTHONPATH

# Local MLflow store location (mount to persist)
ENV MLFLOW_TRACKING_URI=file:/app/mlruns

# Default: CPU. Pass -e USE_GPU=1 and --gpus all to docker run for GPU.
ENV USE_GPU=0

EXPOSE 8000
ENTRYPOINT ["python", "load_all_models.py"]

