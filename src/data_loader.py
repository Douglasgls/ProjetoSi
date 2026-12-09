"""Módulo responsável pela obtenção, carregamento e análise exploratória do dataset Banknote Authentication."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "banknote.csv"
DEFAULT_EDA_DIR = PROJECT_ROOT / "reports" / "eda"

UCI_DATASET_ID = 267
FEATURE_COLUMNS = ["variance", "skewness", "curtosis", "entropy"]
TARGET_COLUMN = "class"
CLASS_LABELS = {
    0: "Genuína",
    1: "Falsificada",
}


def load_dataset(data_path: Path = DEFAULT_DATA_PATH, force_download: bool = False) -> pd.DataFrame:
    """Carrega o dataset Banknote Authentication do disco ou realiza o download via ucimlrepo.

    Args:
        data_path: Caminho do arquivo CSV local.
        force_download: Se True, força o download mesmo que o CSV local já exista.

    Returns:
        DataFrame contendo as quatro características numéricas e a coluna alvo `class`.

    Raises:
        RuntimeError: Caso não seja possível baixar ou carregar o dataset.
        ValueError: Caso as colunas esperadas não estejam presentes.
    """
    data_path = Path(data_path)

    if data_path.exists() and not force_download:
        df = pd.read_csv(data_path)
    else:
        try:
            dataset = fetch_ucirepo(id=UCI_DATASET_ID)
            features = dataset.data.features.copy()
            targets = dataset.data.targets.copy()
        except Exception as exc:
            raise RuntimeError(
                f"Falha ao obter o dataset UCI ID {UCI_DATASET_ID} via ucimlrepo: {exc}"
            ) from exc

        df = pd.concat([features, targets], axis=1)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in expected_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Colunas esperadas ausentes no dataset: {missing_columns}")

    # Garante a ordem consistente das colunas
    df = df[expected_columns].copy()
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove registros duplicados exatos antes da divisão treino/teste.

    Evita vazamento de dados (data leakage) causado por cópias idênticas que
    poderiam aparecer simultaneamente nos conjuntos de treinamento e teste.

    Returns:
        Tupla (df_clean, removed_count).
    """
    n_before = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    removed_count = int(n_before - len(df_clean))
    return df_clean, removed_count


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa as características numéricas (X) da variável alvo (y).

    Args:
        df: DataFrame completo do dataset.

    Returns:
        Tupla (X, y) onde X contém as 4 características e y contém a coluna `class`.
    """
    missing_columns = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes para separação X/y: {missing_columns}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def detect_outliers_iqr(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Identifica possíveis valores extremos (outliers) utilizando o critério do IQR (1.5 * IQR)."""
    outliers_summary: dict[str, dict[str, float | int]] = {}
    for col in FEATURE_COLUMNS:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        count = int(mask.sum())
        outliers_summary[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower_bound, 4),
            "upper_bound": round(upper_bound, 4),
            "outlier_count": count,
            "outlier_percentage": round((count / len(df)) * 100, 2),
        }
    return outliers_summary


def run_exploratory_analysis(
    df: pd.DataFrame,
    output_dir: Path = DEFAULT_EDA_DIR,
) -> dict[str, Any]:
    """Executa análise exploratória completa, gera gráficos e salva o resumo em JSON.

    Não remove registros duplicados nem outliers automaticamente; apenas documenta
    as estatísticas para decisões fundamentadas.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    class_counts = df[TARGET_COLUMN].value_counts().sort_index()
    class_distribution = {
        int(cls): {
            "label": CLASS_LABELS.get(int(cls), str(cls)),
            "count": int(cnt),
            "percentage": round((int(cnt) / len(df)) * 100, 2),
        }
        for cls, cnt in class_counts.items()
    }

    duplicate_rows = int(df.duplicated().sum())
    missing_values = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    outliers = detect_outliers_iqr(df)

    descriptive_stats = (
        df[FEATURE_COLUMNS]
        .describe()
        .round(4)
        .to_dict()
    )

    # 1. Gráfico de distribuição das classes
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [f"{cls} - {CLASS_LABELS[int(cls)]}" for cls in class_counts.index]
    colors = ["#2E86AB", "#E05A47"]
    bars = ax.bar(labels, class_counts.values, color=colors, edgecolor="black", alpha=0.9)
    for bar, count in zip(bars, class_counts.values):
        pct = (count / len(df)) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 12,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Distribuição das Classes (Banknote Authentication)")
    ax.set_ylabel("Quantidade de Registros")
    ax.set_ylim(0, max(class_counts.values) * 1.15)
    plt.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Distribuição das quatro características por classe (histogramas + KDE)
    df_plot = df.copy()
    df_plot["classe_label"] = df_plot[TARGET_COLUMN].map(CLASS_LABELS)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        sns.histplot(
            data=df_plot,
            x=col,
            hue="classe_label",
            kde=True,
            palette={"Genuína": "#2E86AB", "Falsificada": "#E05A47"},
            alpha=0.5,
            ax=ax,
        )
        ax.set_title(f"Distribuição de {col} por Classe")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequência")
    plt.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Boxplots para identificação visual de valores extremos
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        sns.boxplot(
            data=df_plot,
            x="classe_label",
            y=col,
            hue="classe_label",
            palette={"Genuína": "#2E86AB", "Falsificada": "#E05A47"},
            legend=False,
            ax=ax,
        )
        ax.set_title(f"Boxplot de {col} por Classe")
        ax.set_xlabel("Classe")
        ax.set_ylabel(col)
    plt.tight_layout()
    fig.savefig(output_dir / "feature_boxplots.png", dpi=150)
    plt.close(fig)

    # 4. Matriz de correlação
    fig, ax = plt.subplots(figsize=(7, 5))
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Matriz de Correlação das Variáveis")
    plt.tight_layout()
    fig.savefig(output_dir / "correlation_matrix.png", dpi=150)
    plt.close(fig)

    summary: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "total_missing": int(sum(missing_values.values())),
        "duplicate_rows": duplicate_rows,
        "class_distribution": class_distribution,
        "outliers_iqr": outliers,
        "descriptive_stats": descriptive_stats,
        "data_cleaning_decision": (
            "Foram identificados 24 registros duplicados exatos no dataset original "
            "(todos pertencentes à classe 0 - Genuína). Sem a remoção prévia, 9 amostras "
            "do conjunto de teste seriam cópias exatas de registros do treino, gerando "
            "vazamento de dados (data leakage) e métricas excessivamente otimistas. "
            "Por isso, as 24 duplicatas exatas são removidas antes da divisão treino/teste "
            "(resultando em 1.348 registros únicos). Os valores extremos em curtosis e entropy "
            "foram mantidos por representarem variações reais das características Wavelet."
        ),
    }

    summary_path = output_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


if __name__ == "__main__":
    dataframe = load_dataset()
    eda_result = run_exploratory_analysis(dataframe)
    print(json.dumps(eda_result, indent=2, ensure_ascii=False))

