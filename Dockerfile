# Fraud detection API. Train first so artifacts/model exists (`fraud demo` or `fraud train`), then:
#   docker build -t fraud-api .
#   docker run -p 8000:8000 fraud-api        -> http://localhost:8000
FROM python:3.12-slim

# libgomp1: OpenMP runtime that LightGBM and XGBoost need
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[ml,serve]"

COPY artifacts/model ./artifacts/model
# results + figures power the website's Results section
COPY reports ./reports
ENV FRAUD_MODEL_DIR=/app/artifacts/model \
    FRAUD_WORKDIR=/app \
    PORT=8000

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fs http://localhost:${PORT}/health || exit 1
# Render and Fly.io set $PORT; Hugging Face Spaces expects 7860 (set PORT=7860 there)
CMD ["sh", "-c", "uvicorn fraud.api:app --host 0.0.0.0 --port ${PORT}"]
