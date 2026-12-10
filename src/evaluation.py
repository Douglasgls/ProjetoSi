"""Módulo de avaliação de modelos, cálculo de métricas e geração de gráficos comparativos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import plot_tree

from src.data_loader import CLASS_LABELS, FEATURE_COLUMNS


def _get_positive_scores(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Obtém a pontuação contínua (probabilidade ou decision_function) para a classe positiva (1)."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return np.asarray(proba[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    raise AttributeError(
        f"O modelo {type(model).__name__} não implementa predict_proba nem decision_function."
    )


def evaluate_model(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict[str, Any]:
    """Avalia um modelo no conjunto de teste considerando a classe 1 (Falsificada) como positiva.

    Returns:
        Dicionário com métricas escalares, matriz de confusão e dados para a curva ROC.
    """
    y_pred = model.predict(X_test)
    y_scores = _get_positive_scores(model, X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    auc = float(roc_auc_score(y_test, y_scores))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr, tpr, _ = roc_curve(y_test, y_scores, pos_label=1)

    return {
        "model_name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "auc_roc": auc,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": cm.tolist(),
        },
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        },
    }


def save_confusion_matrix_plot(
    cm_matrix: list[list[int]] | np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Salva o gráfico da matriz de confusão individual de um modelo."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm_array = np.asarray(cm_matrix)
    labels = [f"0 - {CLASS_LABELS[0]}", f"1 - {CLASS_LABELS[1]}"]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusão — {model_name}")
    ax.set_xlabel("Classe Prevista")
    ax.set_ylabel("Classe Real")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_roc_comparison_plot(
    evaluations: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Gera e salva o gráfico comparativo das curvas ROC dos três modelos."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        "knn": "#1f77b4",
        "decision_tree": "#ff7f0e",
        "svm": "#2ca02c",
    }

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for key, ev in evaluations.items():
        fpr = ev["roc_curve"]["fpr"]
        tpr = ev["roc_curve"]["tpr"]
        auc = ev["auc_roc"]
        ax.plot(
            fpr,
            tpr,
            label=f"{ev['model_name']} (AUC = {auc:.4f})",
            linewidth=2.2,
            color=colors.get(key),
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Classificador Aleatório (AUC = 0.50)")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.03])
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
    ax.set_title("Comparação das Curvas ROC (Conjunto de Teste)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.7)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_metrics_comparison_plot(
    metrics_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Gera e salva o gráfico de barras agrupadas comparando todas as métricas dos modelos."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_cols = ["Acurácia", "Precisão", "Recall", "F1-Score", "AUC-ROC"]
    melted = metrics_df.melt(
        id_vars="Modelo",
        value_vars=metric_cols,
        var_name="Métrica",
        value_name="Valor",
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=melted,
        x="Métrica",
        y="Valor",
        hue="Modelo",
        palette=["#1f77b4", "#ff7f0e", "#2ca02c"],
        ax=ax,
    )
    ax.set_ylim(0.85, 1.02)
    ax.set_title("Comparação de Métricas no Conjunto de Teste")
    ax.set_ylabel("Pontuação")
    ax.set_xlabel("")
    ax.legend(title="Modelo", loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.7)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", fontsize=8, padding=2, rotation=90)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_decision_tree_plot(
    tree_pipeline: BaseEstimator,
    output_path: Path,
    max_depth_display: int = 4,
) -> None:
    """Salva a visualização gráfica da Árvore de Decisão treinada para interpretação das regras."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    classifier = tree_pipeline.named_steps["classifier"]
    actual_depth = classifier.get_depth()

    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        classifier,
        feature_names=FEATURE_COLUMNS,
        class_names=[CLASS_LABELS[0], CLASS_LABELS[1]],
        filled=True,
        rounded=True,
        fontsize=9,
        max_depth=max_depth_display if actual_depth > max_depth_display else None,
        ax=ax,
    )
    title = f"Árvore de Decisão Treinada (profundidade total = {actual_depth})"
    if actual_depth > max_depth_display:
        title += f" — exibindo até profundidade {max_depth_display}"
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_metrics_table(evaluations: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Constrói o DataFrame com a tabela comparativa de métricas reais no conjunto de teste."""
    rows = []
    for ev in evaluations.values():
        rows.append(
            {
                "Modelo": ev["model_name"],
                "Acurácia": round(ev["accuracy"], 4),
                "Precisão": round(ev["precision"], 4),
                "Recall": round(ev["recall"], 4),
                "F1-Score": round(ev["f1_score"], 4),
                "AUC-ROC": round(ev["auc_roc"], 4),
            }
        )
    return pd.DataFrame(rows)

