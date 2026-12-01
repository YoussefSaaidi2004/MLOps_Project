"""
app.py
Service REST FastAPI exposant la fonction predict() (Atelier 4).

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
    python pipeline_prefect.py --flow api
Documentation interactive : http://127.0.0.1:8000/docs

Variable d'environnement : MODEL_PATH (chemin du modèle .joblib à charger).
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from modele_pipeline import DEFAULT_MODEL_PATH, EXAMPLE_FEATURES, load_model, predict

logger = logging.getLogger("uvicorn.error")
MODEL_PATH = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
state: Dict[str, Any] = {"bundle": None, "error": None}

# Exemple de requête affiché dans la documentation interactive (Swagger)
EXAMPLE = {"features": EXAMPLE_FEATURES}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle depuis le disque au démarrage du serveur."""
    try:
        bundle = load_model(MODEL_PATH)
        if "categories" not in bundle:
            raise KeyError("sans 'categories' : relancez pipeline_prefect.py --flow train")
        state["bundle"], state["error"] = bundle, None
    except Exception as exc:  # le serveur démarre quand même ; /predict répondra 503
        state["bundle"] = None
        state["error"] = f"Modèle non chargé ({MODEL_PATH}) : {exc}"
        logger.error(state["error"])
    yield
    state["bundle"] = None


app = FastAPI(
    title="API de prédiction : séjour hospitalier long",
    description="Prédit si la durée d'hospitalisation sera de 7 jours ou plus.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(..., description="Variables du patient : {nom: valeur}")
    threshold: Optional[float] = Field(
        None, ge=0, le=1, description="Seuil de décision (par défaut : seuil sauvegardé)"
    )
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE]})


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    threshold: float
    label: str


@app.get("/health")
def health():
    """Indique si le modèle est chargé."""
    return {"status": "ok" if state["bundle"] is not None else "model_not_loaded"}


@app.post("/predict", response_model=PredictResponse, summary="Predict")
def predict_route(request: PredictRequest):
    """Effectue une prédiction à partir des caractéristiques fournies.

    Args:
        features (dict): variables du patient (variables absentes = valeur inconnue).
        threshold (float, optionnel): seuil de décision entre 0 et 1.

    Returns:
        dict: prediction (1 = séjour long), probability, threshold, label.

    Raises:
        HTTPException: 503 si le modèle n'est pas chargé, 422 si les données sont invalides,
            500 en cas d'erreur pendant la prédiction.
    """
    if state["bundle"] is None:
        raise HTTPException(status_code=503, detail=state["error"] or "Modèle non chargé")
    try:
        return predict(state["bundle"], request.features, request.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur pendant la prédiction")
        raise HTTPException(status_code=500, detail="Erreur pendant la prédiction") from exc
