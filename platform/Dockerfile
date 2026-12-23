# Build from the REPO ROOT (the worker imports the pipeline):
#   docker compose -f platform/docker-compose.yml up --build
FROM python:3.11-slim

WORKDIR /app

# libgomp and glib for PyTorch and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# The dependencies before the code, so that a code change does not install them again.
# PyTorch's own index has CPU-only builds, much smaller than the default ones.
COPY pyproject.toml .
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['platform']))" > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

# `api` lives in platform/; the pipeline packages live at the repo root
ENV PYTHONPATH=/app/platform:/app
RUN mkdir -p uploads

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
