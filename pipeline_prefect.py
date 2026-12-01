"""
pipeline_prefect.py
Orchestration du pipeline avec Prefect (tasks + flows).

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train          # alias : entrainement
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code           # qualité du code uniquement
    python pipeline_prefect.py --flow install
"""

import argparse
import json
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

import main as pipeline
from modele_pipeline import DEFAULT_MODEL_PATH, EXAMPLE_FEATURES

# Étape de qualité/sécurité limitée à nos 3 fichiers (sinon scan du venv, très long)
CODE_FILES = ["modele_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
LINE_LENGTH = "100"


def run_cmd(cmd):
    """Exécute une commande dans l'interpréteur courant ; échoue si le code retour != 0."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")


# --------------------------------------------------------------------------- #
# Tasks : suivi du code
# --------------------------------------------------------------------------- #
@task(name="Installer les dépendances")
def install_dependencies(requirements="requirements.txt"):
    run_cmd([sys.executable, "-m", "pip", "install", "-r", requirements])


@task(name="Formatage du code")
def format_code():
    run_cmd([sys.executable, "-m", "isort", "--profile", "black", "-l", LINE_LENGTH, *CODE_FILES])
    run_cmd([sys.executable, "-m", "black", "-l", LINE_LENGTH, *CODE_FILES])


@task(name="Qualité du code")
def check_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length", LINE_LENGTH, *CODE_FILES])


@task(name="Sécurité du code")
def check_security():
    # -ll : n'échoue que pour les alertes de sévérité moyenne ou haute
    run_cmd([sys.executable, "-m", "bandit", "-q", "-ll", *CODE_FILES])


@task(name="Tests unitaires")
def run_unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "-q", "tests/test_pipeline.py"])


@task(name="Tests de sécurité")
def run_security_tests():
    run_cmd([sys.executable, "-m", "pytest", "-q", "tests/test_security.py"])


# --------------------------------------------------------------------------- #
# Tasks : data / modèles (appellent les fonctions de main.py)
# --------------------------------------------------------------------------- #
@task(name="Préparation des données")
def prepare_task(csv_path):
    return pipeline.step_prepare(csv_path)


@task(name="Entraînement du modèle")
def train_task(data):
    return pipeline.step_train(data)


@task(name="Sauvegarder le modèle")
def save_task(models, data, out):
    pipeline.step_save(models, data, out)


@task(name="Charger le modèle")
def load_task(out):
    return pipeline.step_load(out)


@task(name="Évaluer le modèle")
def evaluate_task(models, data, out):
    results, _ = pipeline.step_evaluate(models, data, out)
    return results


@task(name="Prédiction")
def predict_task(features, model_path=None, threshold=None):
    """Prédit pour un patient avec le modèle sauvegardé (MODEL_PATH ou chemin par défaut)."""
    logger = get_run_logger()
    path = model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    result = pipeline.step_predict(features, path, threshold)
    logger.info("Prédiction : %s", result)
    return result


@task(name="Lancer l'API FastAPI")
def start_api(host="127.0.0.1", port=8000):
    """Démarre uvicorn (app:app) et reste actif jusqu'à Ctrl+C."""
    logger = get_run_logger()
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path} (lancez --flow train)")
    cmd = [sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", str(port)]
    logger.info("API sur http://%s:%s/docs (Ctrl+C pour arrêter)", host, port)
    try:
        subprocess.run(cmd, check=True)  # nosec B603
    except KeyboardInterrupt:
        logger.info("API arrêtée")


# --------------------------------------------------------------------------- #
# Flows
# --------------------------------------------------------------------------- #
@flow(name="predict")
def predict_flow(features=None, model_path=None, threshold=None):
    # Sans variables fournies, on utilise le patient d'exemple
    return predict_task(features or EXAMPLE_FEATURES, model_path, threshold)


@flow(name="api")
def api(host=None, port=8000):
    # Hôte : variable API_HOST si définie (ex. adresse réseau), sinon localhost
    start_api(host or os.environ.get("API_HOST", "127.0.0.1"), port)


@flow(name="install")
def install():
    install_dependencies()


@flow(name="code")
def code():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_security_tests()
    run_unit_tests()


@flow(name="train")
def train(csv_path="diabetic_data.csv", out="resultats_xgboost_binaire"):
    data = prepare_task(csv_path)
    models = train_task(data)
    save_task(models, data, out)  # sauvegarde nécessaire pour le flow evaluate


@flow(name="evaluate")
def evaluate(csv_path="diabetic_data.csv", out="resultats_xgboost_binaire"):
    # Même graine => même split train/test que lors de l'entraînement
    data = prepare_task(csv_path)
    models = load_task(out)
    return evaluate_task(models, data, out)


@flow(name="all")
def all_steps(csv_path="diabetic_data.csv", out="resultats_xgboost_binaire"):
    # Étapes de suivi du code avant la préparation des données
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_security_tests()
    run_unit_tests()
    # Étapes 2-3-4 et 6
    data = prepare_task(csv_path)
    models = train_task(data)
    save_task(models, data, out)
    results = evaluate_task(models, data, out)
    # Étape finale : prédiction d'un patient d'exemple avec le modèle sauvegardé
    reference = Path(out) / f"{pipeline.safe_name(pipeline.REFERENCE_MODEL)}.joblib"
    predict_task(EXAMPLE_FEATURES, str(reference))
    return results


FLOWS = {
    "all": all_steps,
    "train": train,
    "entrainement": train,
    "evaluate": evaluate,
    "code": code,
    "install": install,
    "api": api,
    "predict": predict_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=sorted(FLOWS), default="all")
    parser.add_argument("--features", help="JSON des variables du patient (flow predict)")
    parser.add_argument("--features-file", help="Fichier JSON du patient (flow predict)")
    parser.add_argument("--threshold", type=float, help="Seuil de décision (flow predict)")
    args = parser.parse_args()
    if args.flow == "predict":
        patient = None
        if args.features_file:
            with open(args.features_file, encoding="utf-8") as handle:
                patient = json.load(handle)
        elif args.features:
            patient = json.loads(args.features)
        predict_flow(patient, threshold=args.threshold)
    else:
        FLOWS[args.flow]()
