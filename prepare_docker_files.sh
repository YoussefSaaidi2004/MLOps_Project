#!/usr/bin/env bash
set -euo pipefail

cat > Dockerfile <<'DOCKERFILE'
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
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-docker.txt

COPY app.py modele_pipeline.py ./
COPY resultats_xgboost_binaire/xgboost_sans_equilibrage.joblib ./resultats_xgboost_binaire/

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
DOCKERFILE

cat > requirements-docker.txt <<'REQUIREMENTS'
# Versions relevees dans le venv du projet
numpy==2.2.6
pandas==2.3.3
scikit-learn==1.7.2
xgboost==3.2.0
lightgbm==4.7.0
mlflow==3.18.0
fastapi==0.150.0
uvicorn==0.54.0
joblib==1.6.0
REQUIREMENTS

cat > .dockerignore <<'DOCKERIGNORE'
venv/
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
.git/
.env
.env.*
*.log
logs/
diabetic_data.csv
*.ipynb
modeles_comparaison.joblib
tests/
mlflow.db
mlartifacts/
mlruns/
resultats_xgboost_binaire/*.csv
resultats_xgboost_binaire/metadata.json
resultats_xgboost_binaire/lightgbm_sans_equilibrage.joblib
resultats_xgboost_binaire/xgboost_equilibre.joblib
DOCKERIGNORE

echo "Fichiers Docker créés : Dockerfile, requirements-docker.txt, .dockerignore"
