# Image de l'API FastAPI pour le projet de prediction des sejours longs
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/resultats_xgboost_binaire/xgboost_sans_equilibrage.joblib

WORKDIR /app

# Bibliotheque systeme necessaire aux dependances natives XGBoost / LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt ./
RUN python -m pip install --no-cache-dir --prefer-binary -r requirements-docker.txt

COPY app.py modele_pipeline.py ./
COPY resultats_xgboost_binaire/xgboost_sans_equilibrage.joblib ./resultats_xgboost_binaire/

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
