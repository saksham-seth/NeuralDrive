# Build from the REPO ROOT (the worker imports the pipeline):
#   docker compose -f platform/docker-compose.yml up --build
FROM python:3.11-slim

WORKDIR /app

# libpq for psycopg2, gcc for C extensions, libgomp for PyTorch, ffmpeg for video
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc libgomp1 ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch: the compose file reserves no GPU, so CUDA wheels are dead weight
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Pre-cache and trust MiDaS's EfficientNet dependency
RUN mkdir -p /root/.cache/torch/hub \
    && echo "rwightman_gen-efficientnet-pytorch" > /root/.cache/torch/hub/trusted_list \
    && git clone https://github.com/rwightman/gen-efficientnet-pytorch.git /root/.cache/torch/hub/rwightman_gen-efficientnet-pytorch

COPY . .
RUN pip install --no-cache-dir ".[platform]"

# `api` lives in platform/; the pipeline packages live at the repo root
ENV PYTHONPATH=/app/platform:/app \
    PYTORCH_ENABLE_MPS_FALLBACK=1
RUN mkdir -p uploads checkpoints

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
