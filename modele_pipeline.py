"""
modele_pipeline.py
Pipeline de classification binaire : prédire un séjour long (>= 7 jours)
sur diabetic_data.csv (XGBoost / LightGBM) avec suivi et registre MLflow.

Fonctions principales :
    prepare_data()        : charge et prétraite les données, split train/test par patient
    train_model()         : entraîne un modèle (XGBoost ou LightGBM)
    evaluate_model()      : calcule les métriques pour plusieurs seuils
    save_model()          : sauvegarde le modèle et ses métadonnées
    load_model()          : recharge un modèle sauvegardé
    configure_mlflow()    : configure l'URI, l'expérience et l'autologging MLflow
    log_run_to_mlflow()   : journalise un entraînement complet (+ Model Registry optionnel)
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.lightgbm
import mlflow.xgboost
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
LONG_STAY_DAYS = 7
DEFAULT_MODEL_PATH = "resultats_xgboost_binaire/xgboost_sans_equilibrage.joblib"
DEFAULT_EXPERIMENT_NAME = "sejour_long_diabete"

# Patient d'exemple (format de diabetic_data.csv) : API, flow Prefect "predict" et "all"
EXAMPLE_FEATURES = {
    "race": "Caucasian",
    "gender": "Female",
    "age": "[60-70)",
    "admission_type_id": 1,
    "admission_source_id": 7,
    "payer_code": "MC",
    "medical_specialty": "InternalMedicine",
    "num_lab_procedures": 44,
    "num_procedures": 1,
    "num_medications": 16,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 0,
    "diag_1": "428",
    "diag_2": "250",
    "diag_3": "401",
    "number_diagnoses": 9,
    "max_glu_serum": "None",
    "A1Cresult": "None",
    "insulin": "Steady",
    "change": "Ch",
    "diabetesMed": "Yes",
}

# Colonnes exclues pour éviter les fuites de données (cible, identifiants, variables de sortie)
EXCLUDE_COLS = [
    "encounter_id",
    "patient_nbr",
    "time_in_hospital",
    "discharge_disposition_id",
    "readmitted",
    "weight",
]
NUMERIC_COLS = [
    "age_num",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]


# --------------------------------------------------------------------------- #
# 1. Préparation des données
# --------------------------------------------------------------------------- #
def prepare_data(
    csv_path: str | Path,
    random_state: int = RANDOM_STATE,
    n_splits: int = 5,
    long_stay_days: int = LONG_STAY_DAYS,
) -> dict:
    """Charge le CSV, prétraite les variables et sépare train/test par patient.

    Retourne un dictionnaire : X_train, X_test, y_train, y_test, scale_pos_weight,
    feature_columns, numeric_columns, categorical_columns, train_patients, test_patients.
    """
    df = pd.read_csv(csv_path, na_values=["?"], keep_default_na=False, low_memory=False)

    # Cible binaire : séjour long
    stay_days = pd.to_numeric(df["time_in_hospital"], errors="raise").astype(int)
    y = (stay_days >= long_stay_days).astype(int)
    strat_labels = pd.Series(
        np.select([stay_days <= 3, stay_days <= 6], [0, 1], default=2), index=df.index
    ).astype(int)

    # Âge : tranche "[a-b)" -> milieu numérique
    work = df.copy()
    if "age" in work:
        bounds = work["age"].astype("string").str.extract(r"\[(\d+)-(\d+)\)")
        work["age_num"] = bounds.astype(float).mean(axis=1)
        work = work.drop(columns=["age"])

    X = work.drop(columns=[c for c in EXCLUDE_COLS if c in work.columns]).copy()
    constant = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=constant)

    num_cols = [c for c in NUMERIC_COLS if c in X.columns]
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in cat_cols:
        X[c] = (
            X[c]
            .astype("string")
            .fillna("Inconnu")
            .replace({"?": "Inconnu"})
            .astype(str)
            .astype("category")
        )

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    strat_labels = strat_labels.reset_index(drop=True)
    groups = df["patient_nbr"].reset_index(drop=True)

    # Split par patient : aucun patient commun entre train et test
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, strat_labels, groups=groups))
    assert not (
        set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    ), "Fuite patient train/test"

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    # Ratio négatifs/positifs calculé sur le train uniquement
    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())

    print(
        f"Dataset {df.shape} | train/test {len(X_train)}/{len(X_test)} | "
        f"positifs train {y_train.mean():.4f} | scale_pos_weight {scale_pos:.4f}",
        flush=True,
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scale_pos_weight": scale_pos,
        "feature_columns": list(X.columns),
        "categories": {c: list(X[c].cat.categories) for c in cat_cols},
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "train_patients": int(groups.iloc[train_idx].nunique()),
        "test_patients": int(groups.iloc[test_idx].nunique()),
        "n_rows": len(df),
        "n_columns": len(df.columns),
    }


# --------------------------------------------------------------------------- #
# 2. Entraînement
# --------------------------------------------------------------------------- #
def xgb_params(random_state: int = RANDOM_STATE) -> dict:
    return dict(
        n_estimators=350,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        enable_categorical=True,
        n_jobs=min(4, os.cpu_count() or 2),
        random_state=random_state,
    )


def lgbm_params(random_state: int = RANDOM_STATE) -> dict:
    return dict(
        n_estimators=180,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=50,
        colsample_bytree=0.9,
        reg_lambda=3.0,
        subsample=0.9,
        subsample_freq=1,
        max_bin=127,
        random_state=random_state,
        n_jobs=min(4, os.cpu_count() or 2),
        verbosity=-1,
    )


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "xgboost",
    balanced: bool = False,
    random_state: int = RANDOM_STATE,
):
    """Entraîne un modèle.

    model_type : "xgboost" ou "lightgbm"
    balanced   : si True, scale_pos_weight = nb négatifs / nb positifs (train uniquement)
    """
    weight = float((y_train == 0).sum() / (y_train == 1).sum()) if balanced else 1.0
    t = time.time()

    if model_type == "xgboost":
        model = XGBClassifier(**xgb_params(random_state), scale_pos_weight=weight)
        model.fit(X_train, y_train, verbose=False)
    elif model_type == "lightgbm":
        model = LGBMClassifier(**lgbm_params(random_state), scale_pos_weight=weight)
        model.fit(X_train, y_train)
    else:
        raise ValueError("model_type doit être 'xgboost' ou 'lightgbm'")

    print(
        f"Entraînement {model_type} (balanced={balanced}) : {(time.time() - t) / 60:.2f} min",
        flush=True,
    )
    return model


# --------------------------------------------------------------------------- #
# 3. Évaluation
# --------------------------------------------------------------------------- #
def _metrics(name: str, y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "Modèle": name,
        "Seuil": threshold,
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, pred),
        "Précision séjour long": precision_score(y_true, pred, zero_division=0),
        "Rappel séjour long": recall_score(y_true, pred, zero_division=0),
        "F1 séjour long": f1_score(y_true, pred, zero_division=0),
        "Macro-F1": f1_score(y_true, pred, average="macro", zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, prob),
        "PR-AUC": average_precision_score(y_true, prob),
        "Prédictions positives (%)": 100 * pred.mean(),
    }


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    name: str = "Modèle",
    thresholds: tuple = (0.5, 0.27),
    verbose: bool = True,
):
    """Évalue un modèle à plusieurs seuils.

    Retourne (DataFrame des métriques, probabilités prédites).
    """
    proba = model.predict_proba(X_test)[:, 1]
    results = pd.DataFrame([_metrics(name, y_test, proba, th) for th in thresholds])

    if verbose:
        for th in thresholds:
            pred = (proba >= th).astype(int)
            print(f"\n[{name}] seuil {th}")
            print("Matrice de confusion :", confusion_matrix(y_test, pred).tolist())
            print(classification_report(y_test, pred, digits=4))
    return results, proba


# --------------------------------------------------------------------------- #
# 4. Sauvegarde / chargement (joblib)
# --------------------------------------------------------------------------- #
def save_model(model, path: str | Path, **metadata) -> Path:
    """Sauvegarde le modèle avec ses métadonnées (colonnes, seuil, etc.) via joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, **metadata}, path)
    print(f"Modèle sauvegardé : {path}", flush=True)
    return path


def load_model(path: str | Path) -> dict:
    """Recharge un modèle sauvegardé. Retourne le dictionnaire {'model': ..., ...métadonnées}."""
    bundle = joblib.load(path)
    print(f"Modèle chargé : {path}", flush=True)
    return bundle


# --------------------------------------------------------------------------- #
# 5. Configuration & journalisation MLflow (Tracking + Models + Registry)
# --------------------------------------------------------------------------- #
def configure_mlflow(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    artifact_location: str | None = None,
    autolog: bool = False,
):
    """Configure MLflow, crée l'expérience si nécessaire et l'active toujours.

    Par défaut, le client se connecte au serveur local MLflow sur le port 5000.
    La variable MLFLOW_TRACKING_URI peut remplacer cette adresse.
    """
    resolved_uri = (
        tracking_uri
        or os.getenv("MLFLOW_TRACKING_URI")
        or "http://127.0.0.1:5000"
    )
    mlflow.set_tracking_uri(resolved_uri)

    if autolog:
        mlflow.xgboost.autolog(log_models=False)
        mlflow.lightgbm.autolog(log_models=False)

    # Créer l'expérience si elle n'existe pas.
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifact_location,
        )
        # La création seule ne définit pas l'expérience active.
        mlflow.set_experiment(experiment_id=experiment_id)
    else:
        mlflow.set_experiment(experiment_name=experiment_name)

    # Relire l'expérience active pour retourner ses informations à Prefect.
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(
            f"Impossible de créer ou sélectionner l'expérience MLflow : {experiment_name}"
        )

    print(f"[MLflow] Tracking URI : {mlflow.get_tracking_uri()}", flush=True)
    print(
        f"[MLflow] Expérience active : {experiment.name} "
        f"(id={experiment.experiment_id})",
        flush=True,
    )
    return experiment

def _flatten_metrics_for_mlflow(results_df: pd.DataFrame) -> dict[str, float]:
    """Convertit le DataFrame d'évaluation multi-seuils en métriques numériques plates."""
    flat: dict[str, float] = {}
    metric_key_map = {
        "Accuracy": "accuracy",
        "Balanced accuracy": "balanced_accuracy",
        "Précision séjour long": "precision_long_stay",
        "Rappel séjour long": "recall_long_stay",
        "F1 séjour long": "f1_long_stay",
        "Macro-F1": "macro_f1",
        "ROC-AUC": "roc_auc",
        "PR-AUC": "pr_auc",
        "Prédictions positives (%)": "pred_positive_pct",
    }
    for _, row in results_df.iterrows():
        th_tag = str(row["Seuil"]).replace(".", "_")
        for col, slug in metric_key_map.items():
            flat[f"{slug}_th_{th_tag}"] = float(row[col])
    return flat


def log_run_to_mlflow(
    model,
    data: dict,
    results_df: pd.DataFrame,
    model_type: str = "xgboost",
    balanced: bool = False,
    threshold_reference: float = 0.27,
    run_name: str | None = None,
    registered_model_name: str | None = None,
    local_bundle_path: str | Path | None = None,
    extra_tags: dict | None = None,
) -> dict:
    """Journalise paramètres, métriques, artefacts et modèle MLflow (+ Registry optionnel)."""
    # Sécurise le tracking même si cette fonction est appelée depuis une tâche Prefect
    # sans que configure_mlflow() ait été exécutée auparavant dans ce processus.
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME)
    configure_mlflow(
        experiment_name=experiment_name,
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
    )

    weight = float((data["y_train"] == 0).sum() / (data["y_train"] == 1).sum()) if balanced else 1.0
    base_params = xgb_params(RANDOM_STATE) if model_type == "xgboost" else lgbm_params(RANDOM_STATE)
    logged_params = {
        **base_params,
        "model_type": model_type,
        "balanced": balanced,
        "scale_pos_weight": round(weight, 6),
        "long_stay_days": LONG_STAY_DAYS,
        "threshold_reference": threshold_reference,
        "n_features": len(data["feature_columns"]),
        "train_patients": data["train_patients"],
        "test_patients": data["test_patients"],
    }

    resolved_run_name = run_name or f"{model_type}_{'balanced' if balanced else 'unbalanced'}"

    with mlflow.start_run(run_name=resolved_run_name) as run:
        mlflow.log_params(logged_params)
        mlflow.set_tags({
            "pipeline": "modele_pipeline.py",
            "target": f"time_in_hospital >= {LONG_STAY_DAYS}",
            "model_type": model_type,
            **(extra_tags or {}),
        })

        mlflow.log_metrics(_flatten_metrics_for_mlflow(results_df))

        # Artefact CSV des métriques par seuil
        with tempfile.TemporaryDirectory() as tmp_dir:
            metrics_csv = Path(tmp_dir) / "evaluation_metrics.csv"
            results_df.to_csv(metrics_csv, index=False)
            mlflow.log_artifact(str(metrics_csv), artifact_path="evaluation")

        # Sauvegarde locale joblib optionnelle + log en artefact
        if local_bundle_path is not None:
            saved_path = save_model(
                model,
                local_bundle_path,
                model_type=model_type,
                balanced=balanced,
                threshold_reference=threshold_reference,
                feature_columns=data["feature_columns"],
                categories=data["categories"],
                numeric_columns=data["numeric_columns"],
                categorical_columns=data["categorical_columns"],
            )
            mlflow.log_artifact(str(saved_path), artifact_path="joblib_bundle")

        # Empaquetage MLflow Model (signature + exemple d'entrée) + Model Registry optionnel
        X_sample = data["X_train"].head(5)
        signature = infer_signature(X_sample, model.predict_proba(X_sample)[:, 1])
        log_fn = mlflow.xgboost.log_model if model_type == "xgboost" else mlflow.lightgbm.log_model

        model_info = log_fn(
            model,
            artifact_path="model",
            signature=signature,
            input_example=X_sample,
            registered_model_name=registered_model_name,
        )

        return {
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "registered_model_name": registered_model_name,
        }


# --------------------------------------------------------------------------- #
# 6. Prédiction (utilisée par l'API FastAPI, app.py)
# --------------------------------------------------------------------------- #
def _age_to_num(value) -> float:
    """Convertit une tranche d'âge '[60-70)' en milieu de tranche (65.0)."""
    match = re.fullmatch(r"\[(\d+)-(\d+)\)", str(value).strip())
    if not match:
        raise ValueError("'age' doit avoir le format '[60-70)'")
    return (float(match.group(1)) + float(match.group(2))) / 2


def _category_label(value) -> str:
    """Texte d'une valeur catégorielle (1.0 devient '1', comme à l'entraînement)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def build_feature_frame(
    features: dict, feature_columns: list, numeric_columns: list, categories: dict
) -> pd.DataFrame:
    """Construit la ligne de variables attendue par le modèle à partir d'un dictionnaire.

- 'age' (ex. '[60-70)') est converti en 'age_num' ;
- les variables absentes valent NaN (numériques) ou 'Inconnu' (catégorielles) ;
- une modalité jamais vue à l'entraînement devient 'Inconnu' (ou NaN) ;
- une variable inconnue du modèle (ex. patient_nbr) est refusée.
    """
    row = dict(features)
    if "age" in row:
        age = row.pop("age")
        row.setdefault("age_num", _age_to_num(age))

    unknown = sorted(set(row) - set(feature_columns))
    if unknown:
        raise ValueError(f"Variables inconnues : {', '.join(unknown)}")

    data = {}
    for col in feature_columns:
        value = row.get(col)
        if col in numeric_columns:
            if value is None:
                data[col] = [np.nan]
                continue
            try:
                data[col] = [float(value)]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"'{col}' doit être numérique") from exc
        else:
            cats = categories[col]
            label = "Inconnu" if value is None else _category_label(value)
            if label not in cats:
                label = "Inconnu" if "Inconnu" in cats else None
            data[col] = pd.Categorical([label], categories=cats)
    return pd.DataFrame(data, columns=feature_columns)


def predict(bundle: dict, features: dict, threshold: float | None = None) -> dict:
    """Prédit si le séjour sera long (>= 7 jours) pour un patient.

    bundle   : dictionnaire retourné par load_model() (modèle + métadonnées)
    features : dictionnaire {variable: valeur}
    threshold: seuil de décision (par défaut, le seuil de référence sauvegardé, sinon 0.5)
    """
    frame = build_feature_frame(
        features,
        bundle["feature_columns"],
        bundle["numeric_columns"],
        bundle["categories"],
    )
    probability = float(bundle["model"].predict_proba(frame)[:, 1][0])
    default = bundle.get("threshold_reference", 0.5)
    used = float(threshold) if threshold is not None else float(default)
    prediction = int(probability >= used)
    return {
        "prediction": prediction,
        "probability": round(probability, 4),
        "threshold": used,
        "label": "séjour long (>= 7 jours)" if prediction else "séjour court (< 7 jours)",
    }


if __name__ == "__main__":
    configure_mlflow(experiment_name=DEFAULT_EXPERIMENT_NAME)
