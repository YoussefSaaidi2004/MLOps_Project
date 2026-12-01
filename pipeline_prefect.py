"""Orchestration Prefect du pipeline de classification des séjours longs.

Commandes :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow predict

Le flow ``all`` prépare les données, entraîne les modèles, sauvegarde et recharge
les modèles, évalue les résultats puis enregistre chaque modèle dans MLflow.
"""

from __future__ import annotations

import argparse
import os
import subprocess  # nosec B404
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
from prefect import flow, get_run_logger, task

import main as pipeline
from modele_pipeline import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MODEL_PATH,
    EXAMPLE_FEATURES,
    configure_mlflow,
    log_run_to_mlflow,
    load_model,
    predict,
)

CODE_FILES = ["modele_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
LINE_LENGTH = "100"
DEFAULT_CSV = "diabetic_data.csv"
DEFAULT_OUTPUT = "resultats_xgboost_binaire"


def _normalise_name(value: str) -> str:
    """Retire les accents pour détecter le type du modèle de façon robuste."""
    normalized = unicodedata.normalize("NFKD", str(value))
    return "".join(char for char in normalized if not unicodedata.combining(char)).lower()


def _configure_environment(experiment_name: str, tracking_uri: str | None) -> None:
    """Garde la configuration MLflow identique dans toutes les tâches du flow."""
    os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment_name
    if tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = tracking_uri


def run_cmd(cmd: list[str]) -> None:
    """Exécute une commande système et remonte clairement toute erreur."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)  # nosec B603
    if result.stdout:
        logger.info("%s", result.stdout.rstrip())
    if result.stderr:
        logger.info("%s", result.stderr.rstrip())
    if result.returncode != 0:
        raise RuntimeError(
            f"Commande échouée (code {result.returncode}) : {' '.join(cmd)}\n"
            f"{result.stderr or result.stdout}"
        )


# --------------------------------------------------------------------------- #
# Tâches de qualité et d'installation
# --------------------------------------------------------------------------- #
@task(name="Installer les dépendances")
def install_dependencies(requirements: str = "requirements.txt") -> None:
    requirements_path = Path(requirements)
    if not requirements_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {requirements_path.resolve()}")
    run_cmd([sys.executable, "-m", "pip", "install", "-r", str(requirements_path)])


@task(name="Formatage du code")
def format_code() -> None:
    existing_files = [filename for filename in CODE_FILES if Path(filename).is_file()]
    if not existing_files:
        raise FileNotFoundError("Aucun fichier Python à formater dans le répertoire courant.")
    run_cmd(
        [sys.executable, "-m", "isort", "--profile", "black", "-l", LINE_LENGTH, *existing_files]
    )
    run_cmd([sys.executable, "-m", "black", "-l", LINE_LENGTH, *existing_files])


@task(name="Qualité du code")
def check_quality() -> None:
    existing_files = [filename for filename in CODE_FILES if Path(filename).is_file()]
    run_cmd(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length",
            LINE_LENGTH,
            *existing_files,
        ]
    )


@task(name="Sécurité du code")
def check_security() -> None:
    existing_files = [filename for filename in CODE_FILES if Path(filename).is_file()]
    run_cmd([sys.executable, "-m", "bandit", "-q", "-ll", *existing_files])


@task(name="Tests unitaires")
def run_unit_tests() -> None:
    test_file = Path("tests/test_pipeline.py")
    if not test_file.is_file():
        raise FileNotFoundError(f"Test unitaire introuvable : {test_file.resolve()}")
    run_cmd([sys.executable, "-m", "pytest", "-q", str(test_file)])


@task(name="Tests de sécurité")
def run_security_tests() -> None:
    test_file = Path("tests/test_security.py")
    if not test_file.is_file():
        raise FileNotFoundError(f"Test de sécurité introuvable : {test_file.resolve()}")
    run_cmd([sys.executable, "-m", "pytest", "-q", str(test_file)])


# --------------------------------------------------------------------------- #
# Tâches MLflow, données et modèles
# --------------------------------------------------------------------------- #
@task(name="Configurer MLflow")
def setup_mlflow_task(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    artifact_location: str | None = None,
    autolog: bool = False,
) -> str:
    logger = get_run_logger()
    experiment = configure_mlflow(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
        autolog=autolog,
    )
    logger.info(
        "MLflow prêt : URI=%s | expérience=%s | id=%s",
        os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        experiment.name,
        experiment.experiment_id,
    )
    return experiment.experiment_id


@task(name="Préparation des données")
def prepare_task(csv_path: str) -> dict[str, Any]:
    return pipeline.step_prepare(csv_path)


@task(name="Entraînement des modèles")
def train_task(data: dict[str, Any]) -> dict[str, Any]:
    return pipeline.step_train(data)


@task(name="Sauvegarde des modèles")
def save_task(models: dict[str, Any], data: dict[str, Any], out: str) -> None:
    pipeline.step_save(models, data, out)


@task(name="Chargement des modèles sauvegardés")
def load_task(out: str) -> dict[str, Any]:
    return pipeline.step_load(out)


@task(name="Évaluation des modèles")
def evaluate_task(
    models: dict[str, Any], data: dict[str, Any], out: str
) -> pd.DataFrame:
    results, _ = pipeline.step_evaluate(models, data, out)
    return results


@task(name="Journalisation des modèles dans MLflow")
def log_mlflow_task(
    models: dict[str, Any],
    data: dict[str, Any],
    results: pd.DataFrame,
    out: str = DEFAULT_OUTPUT,
    registered_model_prefix: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Enregistre un Run MLflow par modèle entraîné."""
    logger = get_run_logger()

    if not models:
        raise ValueError("Aucun modèle à enregistrer dans MLflow.")
    if results.empty:
        raise ValueError("Le tableau d'évaluation est vide : aucun Run ne sera créé.")
    if "Modèle" not in results.columns:
        raise ValueError("La colonne 'Modèle' est absente du tableau d'évaluation.")

    logged_runs: dict[str, dict[str, Any]] = {}
    output_dir = Path(out)

    for model_key, model in models.items():
        normalized_key = _normalise_name(model_key)
        model_type = "lightgbm" if "lightgbm" in normalized_key or "lgbm" in normalized_key else "xgboost"
        balanced = "equilibre" in normalized_key and "sans" not in normalized_key

        model_results = results.loc[results["Modèle"] == model_key].copy()
        if model_results.empty:
            raise ValueError(
                f"Aucune métrique trouvée pour le modèle '{model_key}'. "
                "Vérifie que les noms des modèles dans main.py et les résultats correspondent."
            )

        local_bundle_path = output_dir / f"{pipeline.safe_name(model_key)}.joblib"
        if not local_bundle_path.is_file():
            local_bundle_path = None

        registered_name = None
        if registered_model_prefix:
            registered_name = f"{registered_model_prefix}_{pipeline.safe_name(model_key)}"

        run_name = pipeline.safe_name(model_key)
        logged = log_run_to_mlflow(
            model=model,
            data=data,
            results_df=model_results,
            model_type=model_type,
            balanced=balanced,
            threshold_reference=0.27,
            run_name=run_name,
            registered_model_name=registered_name,
            local_bundle_path=local_bundle_path,
            extra_tags={
                "orchestrator": "Prefect",
                "display_name": str(model_key),
            },
        )
        logged_runs[str(model_key)] = logged
        logger.info(
            "Run MLflow créé pour %s : run_id=%s | model_uri=%s",
            model_key,
            logged["run_id"],
            logged["model_uri"],
        )

    logger.info("Journalisation terminée : %d modèle(s).", len(logged_runs))
    return logged_runs


# --------------------------------------------------------------------------- #
# Flows métier
# --------------------------------------------------------------------------- #
@flow(name="pipeline-complet-mlflow")
def all_flow(
    csv_path: str = DEFAULT_CSV,
    out: str = DEFAULT_OUTPUT,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    autolog: bool = False,
) -> dict[str, Any]:
    """Exécute le pipeline complet et journalise les modèles dans MLflow."""
    _configure_environment(experiment_name, tracking_uri)
    setup_mlflow_task(experiment_name, tracking_uri, autolog=autolog)

    data = prepare_task(csv_path)
    trained_models = train_task(data)
    save_task(trained_models, data, out)

    # Recharge les artefacts pour vérifier le parcours sauvegarde -> chargement.
    models = load_task(out)
    results = evaluate_task(models, data, out)
    logged_runs = log_mlflow_task(models, data, results, out)

    print("\nPipeline complet terminé avec succès.", flush=True)
    print(f"Expérience MLflow : {experiment_name}", flush=True)
    print(f"Nombre de modèles journalisés : {len(logged_runs)}", flush=True)
    return {"results": results, "logged_runs": logged_runs}


@flow(name="entrainement-modeles")
def train_flow(
    csv_path: str = DEFAULT_CSV,
    out: str = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Prépare, entraîne et sauvegarde les modèles sans lancer l'évaluation MLflow."""
    data = prepare_task(csv_path)
    models = train_task(data)
    save_task(models, data, out)
    print(f"Entraînement et sauvegarde terminés : {len(models)} modèle(s).", flush=True)
    return {"models": list(models.keys()), "output_dir": str(Path(out).resolve())}


@flow(name="evaluation-mlflow")
def evaluate_flow(
    csv_path: str = DEFAULT_CSV,
    out: str = DEFAULT_OUTPUT,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Recharge les modèles, les évalue et journalise métriques et modèles dans MLflow."""
    _configure_environment(experiment_name, tracking_uri)
    setup_mlflow_task(experiment_name, tracking_uri)

    data = prepare_task(csv_path)
    models = load_task(out)
    results = evaluate_task(models, data, out)
    logged_runs = log_mlflow_task(models, data, results, out)
    print(f"Évaluation terminée : {len(logged_runs)} modèle(s) journalisé(s).", flush=True)
    return {"results": results, "logged_runs": logged_runs}


@flow(name="qualite-code")
def code_flow() -> None:
    """Lance les contrôles de formatage, qualité, sécurité et tests."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    run_security_tests()
    print("Contrôles de qualité et de sécurité terminés.", flush=True)


@flow(name="installation-dependances")
def install_flow(requirements: str = "requirements.txt") -> None:
    install_dependencies(requirements)


@flow(name="prediction-patient")
def predict_flow(
    model_path: str = DEFAULT_MODEL_PATH,
    features: dict[str, Any] | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Effectue une prédiction avec le modèle Joblib déjà sauvegardé."""
    bundle = load_model(model_path)
    prediction = predict(bundle, features or EXAMPLE_FEATURES, threshold)
    print("Résultat de prédiction :", prediction, flush=True)
    return prediction


# --------------------------------------------------------------------------- #
# Interface en ligne de commande
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Orchestration Prefect du pipeline de classification avec suivi MLflow."
    )
    parser.add_argument(
        "--flow",
        default="all",
        choices=["all", "train", "entrainement", "evaluate", "code", "install", "predict"],
        help="Flow à exécuter (par défaut : all).",
    )
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Chemin vers diabetic_data.csv.")
    parser.add_argument("--out", default=DEFAULT_OUTPUT, help="Dossier de sauvegarde des modèles.")
    parser.add_argument(
        "--experiment",
        default=os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME),
        help="Nom de l'expérience MLflow.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        help="URI du serveur MLflow.",
    )
    parser.add_argument(
        "--autolog",
        action="store_true",
        help="Active en plus l'autologging XGBoost et LightGBM.",
    )
    parser.add_argument(
        "--requirements",
        default="requirements.txt",
        help="Fichier requirements pour --flow install.",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Fichier Joblib utilisé par --flow predict.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(f"[Prefect] Flow demandé : {args.flow}", flush=True)

    if args.flow in {"all", "train", "entrainement", "evaluate"}:
        csv_file = Path(args.csv)
        if not csv_file.is_file():
            raise FileNotFoundError(
                f"Dataset introuvable : {csv_file.resolve()}\n"
                "Place diabetic_data.csv dans le répertoire du projet ou utilise --csv /chemin/fichier.csv."
            )

    if args.flow == "all":
        all_flow(
            csv_path=args.csv,
            out=args.out,
            experiment_name=args.experiment,
            tracking_uri=args.tracking_uri,
            autolog=args.autolog,
        )
    elif args.flow in {"train", "entrainement"}:
        train_flow(csv_path=args.csv, out=args.out)
    elif args.flow == "evaluate":
        evaluate_flow(
            csv_path=args.csv,
            out=args.out,
            experiment_name=args.experiment,
            tracking_uri=args.tracking_uri,
        )
    elif args.flow == "code":
        code_flow()
    elif args.flow == "install":
        install_flow(requirements=args.requirements)
    elif args.flow == "predict":
        predict_flow(model_path=args.model_path)


if __name__ == "__main__":
    main()

