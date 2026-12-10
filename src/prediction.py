"""Módulo de carregamento dos modelos persistidos e execução de previsões."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_loader import CLASS_LABELS, FEATURE_COLUMNS, PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"

MODEL_FILES = {
    "knn": "knn_model.joblib",
    "decision_tree": "decision_tree_model.joblib",
    "svm": "svm_model.joblib",
}

MODEL_DISPLAY_NAMES = {
    "knn": "KNN",
    "decision_tree": "Árvore de Decisão",
    "svm": "SVM",
}


def load_model(model_key: str, models_dir: Path = MODELS_DIR) -> Pipeline:
    """Carrega um Pipeline treinado salvo com Joblib.

    Args:
        model_key: Chave do modelo (`knn`, `decision_tree` ou `svm`).
        models_dir: Diretório onde os arquivos `.joblib` estão armazenados.

    Returns:
        Pipeline completo treinado do Scikit-learn.
    """
    if model_key not in MODEL_FILES:
        raise ValueError(
            f"Modelo '{model_key}' inválido. Opções disponíveis: {list(MODEL_FILES.keys())}"
        )

    model_path = Path(models_dir) / MODEL_FILES[model_key]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Arquivo do modelo não encontrado em '{model_path}'. "
            "Execute o treinamento antes de realizar previsões (`python -m src.train`)."
        )

    return joblib.load(model_path)


def load_all_models(models_dir: Path = MODELS_DIR) -> dict[str, Pipeline]:
    """Carrega todos os modelos treinados disponíveis."""
    return {key: load_model(key, models_dir=models_dir) for key in MODEL_FILES}


def load_metadata(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Carrega o arquivo JSON com metadados dos modelos e estatísticas do dataset."""
    metadata_path = Path(models_dir) / "model_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadados não encontrados em '{metadata_path}'. "
            "Execute `python -m src.train` primeiro."
        )
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def predict_banknote(
    model: Pipeline,
    variance: float,
    skewness: float,
    curtosis: float,
    entropy: float,
) -> dict[str, Any]:
    """Realiza a classificação de uma cédula a partir das 4 características Wavelet.

    Returns:
        Dicionário contendo a classe prevista (0 ou 1), o rótulo textual e as
        probabilidades estimadas para cada classe (quando suportado pelo modelo).
    """
    values = [variance, skewness, curtosis, entropy]
    for name, val in zip(FEATURE_COLUMNS, values):
        if val is None or not np.isfinite(float(val)):
            raise ValueError(f"Valor inválido para a característica '{name}': {val}")

    input_df = pd.DataFrame(
        [[float(variance), float(skewness), float(curtosis), float(entropy)]],
        columns=FEATURE_COLUMNS,
    )

    predicted_class = int(model.predict(input_df)[0])
    predicted_label = CLASS_LABELS.get(predicted_class, str(predicted_class))

    probabilities: dict[str, float] | None = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        probabilities = {
            CLASS_LABELS[0]: round(float(proba[0]), 4),
            CLASS_LABELS[1]: round(float(proba[1]), 4),
        }

    return {
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "probabilities": probabilities,
        "features": {
            "variance": float(variance),
            "skewness": float(skewness),
            "curtosis": float(curtosis),
            "entropy": float(entropy),
        },
    }

