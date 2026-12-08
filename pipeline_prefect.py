"""Orchestration Prefect du pipeline de classification des séjours longs.

Commandes :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow cd

Le flow ``all`` prépare les données, entraîne les modèles, sauvegarde et recharge
les modèles, évalue les résultats puis enregistre chaque modèle dans MLflow.
"""

from __future__ import annotations

import argparse
import os
import subprocess  # nosec B404
import sys
import time
import unicodedata
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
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
DEFAULT_DOCKER_IMAGE = "fastapi-mlflow-app:latest"
DEFAULT_DOCKERHUB_USERNAME = os.getenv("DOCKERHUB_USERNAME", "youssefsaaidi2004")
DEFAULT_DOCKERHUB_REPOSITORY = os.getenv(
    "DOCKERHUB_REPOSITORY", "youssef_saaidi_4dasi9_mlops"
)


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
        is_lightgbm = "lightgbm" in normalized_key or "lgbm" in normalized_key
        model_type = "lightgbm" if is_lightgbm else "xgboost"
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
# Tâches Docker : build, lancement, vérification et publication
# --------------------------------------------------------------------------- #
@task(name="Construire l'image Docker")
def docker_build_task(
    image: str = DEFAULT_DOCKER_IMAGE,
    dockerfile: str = "Dockerfile",
    context: str = ".",
) -> str:
    """Construit l'image Docker de l'API FastAPI."""
    if not Path(dockerfile).is_file():
        raise FileNotFoundError(f"Dockerfile introuvable : {Path(dockerfile).resolve()}")
    if not Path(context).is_dir():
        raise NotADirectoryError(f"Contexte Docker introuvable : {Path(context).resolve()}")
    run_cmd(["docker", "build", "--file", dockerfile, "--tag", image, context])
    return image


@task(name="Taguer l'image Docker Hub")
def docker_tag_task(source_image: str, target_image: str) -> str:
    """Ajoute un tag Docker Hub à l'image locale construite."""
    run_cmd(["docker", "tag", source_image, target_image])
    return target_image


@task(name="Lancer le conteneur FastAPI")
def docker_run_task(
    image: str,
    container_name: str = "api-sejour-prefect",
    host_port: int = 8001,
    container_port: int = 8000,
) -> str:
    """Remplace uniquement le conteneur géré par ce flow, puis le démarre."""
    if not (1 <= int(host_port) <= 65535 and 1 <= int(container_port) <= 65535):
        raise ValueError("Les ports Docker doivent être compris entre 1 et 65535.")
    if not container_name or any(char.isspace() for char in container_name):
        raise ValueError("Nom de conteneur invalide.")

    existing = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^{container_name}$"],
        capture_output=True,
        text=True,
        check=False,
    )
    if existing.returncode != 0:
        message = existing.stderr.strip() or "Impossible de vérifier les conteneurs Docker."
        raise RuntimeError(message)
    existing_ids = existing.stdout.split()
    if existing_ids:
        run_cmd(["docker", "rm", "--force", *existing_ids])

    run_cmd(
        [
            "docker",
            "run",
            "--detach",
            "--restart",
            "unless-stopped",
            "--name",
            container_name,
            "--publish",
            f"{host_port}:{container_port}",
            image,
        ]
    )
    return container_name


@task(name="Vérifier la santé de l'API conteneurisée")
def docker_healthcheck_task(
    url: str,
    container_name: str = "api-sejour-prefect",
    attempts: int = 20,
    interval_seconds: float = 2.0,
) -> dict[str, str]:
    """Attend que /health retourne HTTP 200 et status=ok."""
    logger = get_run_logger()
    last_error = "aucune réponse"
    for attempt in range(1, attempts + 1):
        try:
            # URL locale construite par le flow, et non fournie par un utilisateur externe.
            with urlopen(url, timeout=4) as response:  # nosec B310
                body = response.read().decode("utf-8")
                if response.status == 200 and '"status"' in body and '"ok"' in body:
                    logger.info("Health check réussi : %s -> %s", url, body)
                    return {"url": url, "status": "ok", "body": body}
                last_error = f"HTTP {response.status} : {body}"
        except (OSError, URLError, TimeoutError) as exc:
            last_error = str(exc)
        logger.info(
            "Health check %d/%d : API pas encore prête (%s)",
            attempt,
            attempts,
            last_error,
        )
        time.sleep(interval_seconds)

    logger.error("Le conteneur ne répond pas au health check. Logs Docker :")
    logs = subprocess.run(
        ["docker", "logs", "--tail", "100", container_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if logs.stdout:
        logger.error(logs.stdout.rstrip())
    if logs.stderr:
        logger.error(logs.stderr.rstrip())
    raise RuntimeError(f"Health check échoué pour {url} : {last_error}")


@task(name="Publier l'image sur Docker Hub")
def docker_push_task(image: str) -> str:
    """Pousse un tag vers Docker Hub. docker login doit avoir été exécuté avant."""
    run_cmd(["docker", "push", image])
    return image


@flow(name="cd-docker-fastapi")
def cd_flow(
    dockerhub_username: str = DEFAULT_DOCKERHUB_USERNAME,
    dockerhub_repository: str = DEFAULT_DOCKERHUB_REPOSITORY,
    version: str = "1.0",
    local_image: str = DEFAULT_DOCKER_IMAGE,
    dockerfile: str = "Dockerfile",
    context: str = ".",
    container_name: str = "api-sejour-prefect",
    host_port: int = 8001,
    container_port: int = 8000,
    push: bool = True,
) -> dict[str, Any]:
    """Flow CD : build -> tags -> run -> health check -> push Docker Hub.

    L'image n'est publiée qu'après un health check réussi de l'API.
    """
    username = dockerhub_username.strip().lower()
    repository = dockerhub_repository.strip().lower()
    if not username or not repository or not version.strip():
        raise ValueError("Docker Hub username, repository et version sont obligatoires.")
    if any(char.isspace() for char in username + repository + version):
        raise ValueError("Les tags Docker ne doivent pas contenir d'espaces.")

    registry_image = f"{username}/{repository}"
    versioned_image = f"{registry_image}:{version}"
    latest_image = f"{registry_image}:latest"

    # 1) Build de l'image locale.
    docker_build_task(image=local_image, dockerfile=dockerfile, context=context)

    # 2) Tags Docker Hub.
    docker_tag_task(local_image, versioned_image)
    docker_tag_task(local_image, latest_image)

    # 3) Déploiement local sur un port distinct du conteneur api-sejour manuel.
    docker_run_task(
        image=versioned_image,
        container_name=container_name,
        host_port=host_port,
        container_port=container_port,
    )

    # 4) Vérification avant publication.
    health_url = f"http://127.0.0.1:{host_port}/health"
    health = docker_healthcheck_task(health_url, container_name=container_name)

    # 5) Push uniquement si le health check est bon.
    pushed_images: list[str] = []
    if push:
        docker_push_task(versioned_image)
        docker_push_task(latest_image)
        pushed_images = [versioned_image, latest_image]

    print("Flow CD Docker terminé avec succès.", flush=True)
    print(f"API locale : http://127.0.0.1:{host_port}/docs", flush=True)
    print(f"Health check : {health['status']}", flush=True)
    if push:
        print("Images publiées : " + ", ".join(pushed_images), flush=True)
    else:
        print("Push Docker Hub ignoré (--skip-push).", flush=True)
    return {
        "local_image": local_image,
        "container_name": container_name,
        "health": health,
        "pushed_images": pushed_images,
        "swagger_url": f"http://127.0.0.1:{host_port}/docs",
    }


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
        description="Orchestration Prefect du pipeline MLflow et de la livraison Docker (CD)."
    )
    parser.add_argument(
        "--flow",
        default="all",
        choices=[
            "all", "train", "entrainement", "evaluate", "code", "install",
            "predict", "cd", "docker",
        ],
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
    parser.add_argument(
        "--dockerhub-username",
        default=DEFAULT_DOCKERHUB_USERNAME,
        help="Namespace Docker Hub (en minuscules).",
    )
    parser.add_argument(
        "--dockerhub-repository",
        default=DEFAULT_DOCKERHUB_REPOSITORY,
        help="Nom du repository Docker Hub.",
    )
    parser.add_argument("--docker-version", default="1.0", help="Tag version Docker Hub.")
    parser.add_argument(
        "--docker-image",
        default=DEFAULT_DOCKER_IMAGE,
        help="Tag local de l'image.",
    )
    parser.add_argument("--dockerfile", default="Dockerfile", help="Chemin du Dockerfile.")
    parser.add_argument("--docker-context", default=".", help="Contexte de construction Docker.")
    parser.add_argument(
        "--container-name",
        default="api-sejour-prefect",
        help="Nom du conteneur CD.",
    )
    parser.add_argument("--host-port", type=int, default=8001, help="Port exposé sur Ubuntu.")
    parser.add_argument(
        "--container-port",
        type=int,
        default=8000,
        help="Port FastAPI dans le conteneur.",
    )
    parser.add_argument(
        "--skip-push",
        action="store_true",
        help="Construit et teste le conteneur sans le publier sur Docker Hub.",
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
                "Place diabetic_data.csv dans le répertoire du projet ou utilise "
                "--csv /chemin/fichier.csv."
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
    elif args.flow in {"cd", "docker"}:
        cd_flow(
            dockerhub_username=args.dockerhub_username,
            dockerhub_repository=args.dockerhub_repository,
            version=args.docker_version,
            local_image=args.docker_image,
            dockerfile=args.dockerfile,
            context=args.docker_context,
            container_name=args.container_name,
            host_port=args.host_port,
            container_port=args.container_port,
            push=not args.skip_push,
        )


if __name__ == "__main__":
    main()

