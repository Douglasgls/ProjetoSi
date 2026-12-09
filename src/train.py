"""Módulo principal de treinamento, seleção de hiperparâmetros, avaliação e persistência dos modelos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.data_loader import (
    CLASS_LABELS,
    DEFAULT_DATA_PATH,
    DEFAULT_EDA_DIR,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    load_dataset,
    remove_exact_duplicates,
    run_exploratory_analysis,
    split_features_target,
)
from src.evaluation import (
    build_metrics_table,
    evaluate_model,
    save_confusion_matrix_plot,
    save_decision_tree_plot,
    save_metrics_comparison_plot,
    save_roc_comparison_plot,
)
from src.preprocessing import (
    RANDOM_STATE,
    build_decision_tree_pipeline,
    build_knn_pipeline,
    build_svm_pipeline,
    split_train_test,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFUSION_MATRICES_DIR = REPORTS_DIR / "confusion_matrices"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "knn": {
        "display_name": "KNN",
        "filename": "knn_model.joblib",
        "builder": build_knn_pipeline,
        "param_grid": {
            "classifier__n_neighbors": [3, 5, 7],
            "classifier__metric": ["euclidean", "manhattan"],
        },
    },
    "decision_tree": {
        "display_name": "Árvore de Decisão",
        "filename": "decision_tree_model.joblib",
        "builder": build_decision_tree_pipeline,
        "param_grid": {
            "classifier__max_depth": [3, 5, 7, 10, None],
        },
    },
    "svm": {
        "display_name": "SVM",
        "filename": "svm_model.joblib",
        "builder": build_svm_pipeline,
        "param_grid": {
            "classifier__estimator__kernel": ["linear", "rbf"],
            "classifier__estimator__C": [0.1, 1, 10],
        },
    },
}


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    """Remove os prefixos do Pipeline dos nomes dos hiperparâmetros para exibição amigável."""
    cleaned: dict[str, Any] = {}
    for key, value in params.items():
        clean_key = key.replace("classifier__estimator__", "").replace("classifier__", "")
        cleaned[clean_key] = None if value is None else (
            int(value) if isinstance(value, np.integer) else (
                float(value) if isinstance(value, np.floating) else value
            )
        )
    return cleaned


def _extract_cv_results(grid_search: GridSearchCV) -> list[dict[str, Any]]:
    """Extrai o histórico de todas as configurações testadas no GridSearchCV."""
    results = grid_search.cv_results_
    records: list[dict[str, Any]] = []
    for idx in range(len(results["params"])):
        records.append(
            {
                "params": _clean_params(results["params"][idx]),
                "mean_train_f1": round(float(results["mean_train_score"][idx]), 4),
                "std_train_f1": round(float(results["std_train_score"][idx]), 4),
                "mean_cv_f1": round(float(results["mean_test_score"][idx]), 4),
                "std_cv_f1": round(float(results["std_test_score"][idx]), 4),
                "rank": int(results["rank_test_score"][idx]),
            }
        )
    records.sort(key=lambda item: item["rank"])
    return records


def _run_knn_scaling_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_knn_params: dict[str, Any],
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Compara o KNN com e sem StandardScaler na validação cruzada para análise científica."""
    unscaled_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                KNeighborsClassifier(
                    n_neighbors=best_knn_params["n_neighbors"],
                    metric=best_knn_params["metric"],
                ),
            ),
        ]
    )
    scaled_pipeline = build_knn_pipeline()
    scaled_pipeline.set_params(
        classifier__n_neighbors=best_knn_params["n_neighbors"],
        classifier__metric=best_knn_params["metric"],
    )

    unscaled_scores = cross_validate(unscaled_pipeline, X_train, y_train, cv=cv, scoring="f1")
    scaled_scores = cross_validate(scaled_pipeline, X_train, y_train, cv=cv, scoring="f1")

    return {
        "params_used": best_knn_params,
        "without_scaler_mean_cv_f1": round(float(np.mean(unscaled_scores["test_score"])), 4),
        "without_scaler_std_cv_f1": round(float(np.std(unscaled_scores["test_score"])), 4),
        "with_scaler_mean_cv_f1": round(float(np.mean(scaled_scores["test_score"])), 4),
        "with_scaler_std_cv_f1": round(float(np.std(scaled_scores["test_score"])), 4),
    }


def train_and_evaluate_all(
    data_path: Path = DEFAULT_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Executa o fluxo completo: carga, EDA, split 80/20, GridSearchCV, avaliação e persistência."""
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    cm_dir = reports_dir / "confusion_matrices"
    eda_dir = reports_dir / "eda"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carregamento, Análise Exploratória e remoção de duplicatas exatas
    df_raw = load_dataset(data_path=data_path)
    eda_summary = run_exploratory_analysis(df_raw, output_dir=eda_dir)

    # Remove duplicatas exatas ANTES da divisão treino/teste para evitar data leakage
    df, duplicates_removed = remove_exact_duplicates(df_raw)
    X, y = split_features_target(df)

    # 2. Divisão estratificada (80% treino / 20% teste) sem sobreposição exata
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    train_tuples = set(map(tuple, X_train.to_numpy()))
    test_overlap = sum(1 for row in X_test.to_numpy() if tuple(row) in train_tuples)
    if test_overlap > 0:
        raise RuntimeError(
            f"Detectado vazamento por duplicatas entre treino e teste ({test_overlap} amostras)."
        )

    # 3. Validação cruzada estratificada de 5 folds exclusivamente no conjunto de treino
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    trained_models: dict[str, Pipeline] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    experiments: dict[str, Any] = {}

    for key, spec in MODEL_SPECS.items():
        pipeline = spec["builder"]()
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring="f1",
            cv=cv,
            return_train_score=True,
            refit=True,
            n_jobs=-1,
        )
        grid_search.fit(X_train, y_train)

        best_model: Pipeline = grid_search.best_estimator_
        best_params = _clean_params(grid_search.best_params_)
        trained_models[key] = best_model

        # Avaliação final no conjunto de teste mantido isolado
        ev = evaluate_model(best_model, X_test, y_test, model_name=spec["display_name"])
        ev["best_params"] = best_params
        ev["best_cv_f1"] = round(float(grid_search.best_score_), 4)
        evaluations[key] = ev

        # Persistência do Pipeline completo (pré-processamento + classificador)
        model_path = models_dir / spec["filename"]
        joblib.dump(best_model, model_path)

        # Matriz de confusão individual
        save_confusion_matrix_plot(
            cm_matrix=ev["confusion_matrix"]["matrix"],
            model_name=spec["display_name"],
            output_path=cm_dir / f"{key}_confusion_matrix.png",
        )

        # Registro das configurações experimentadas
        experiments[key] = {
            "display_name": spec["display_name"],
            "best_params": best_params,
            "best_cv_f1": round(float(grid_search.best_score_), 4),
            "cv_results": _extract_cv_results(grid_search),
        }

        if key == "decision_tree":
            clf = best_model.named_steps["classifier"]
            experiments[key]["tree_depth"] = int(clf.get_depth())
            experiments[key]["n_leaves"] = int(clf.get_n_leaves())
            save_decision_tree_plot(
                best_model,
                output_path=reports_dir / "decision_tree_visualization.png",
            )

    # Experimento científico: impacto da padronização no KNN
    experiments["knn_scaling_comparison"] = _run_knn_scaling_experiment(
        X_train=X_train,
        y_train=y_train,
        best_knn_params=experiments["knn"]["best_params"],
        cv=cv,
    )

    # 4. Relatórios comparativos (tabela CSV, curvas ROC, gráfico de métricas)
    metrics_df = build_metrics_table(evaluations)
    metrics_df.to_csv(reports_dir / "metrics.csv", index=False)

    save_roc_comparison_plot(evaluations, output_path=reports_dir / "roc_comparison.png")
    save_metrics_comparison_plot(metrics_df, output_path=reports_dir / "metrics_comparison.png")

    # 5. Salvar metadados para a interface web e documentação
    sample_genuine = df[df["class"] == 0].iloc[:5].to_dict(orient="records")
    sample_forged = df[df["class"] == 1].iloc[:5].to_dict(orient="records")

    feature_stats = {
        col: {
            "min": round(float(df[col].min()), 4),
            "max": round(float(df[col].max()), 4),
            "mean": round(float(df[col].mean()), 4),
            "median": round(float(df[col].median()), 4),
        }
        for col in FEATURE_COLUMNS
    }

    metadata = {
        "dataset": {
            "name": "Banknote Authentication (UCI ML Repository ID 267)",
            "raw_rows": int(len(df_raw)),
            "duplicates_removed": int(duplicates_removed),
            "n_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_test_exact_overlap": int(test_overlap),
            "random_state": RANDOM_STATE,
            "feature_columns": FEATURE_COLUMNS,
            "class_labels": CLASS_LABELS,
            "feature_stats": feature_stats,
        },
        "models": {
            key: {
                "display_name": spec["display_name"],
                "filename": spec["filename"],
                "best_params": evaluations[key]["best_params"],
                "best_cv_f1": evaluations[key]["best_cv_f1"],
                "test_metrics": {
                    "accuracy": round(evaluations[key]["accuracy"], 4),
                    "precision": round(evaluations[key]["precision"], 4),
                    "recall": round(evaluations[key]["recall"], 4),
                    "f1_score": round(evaluations[key]["f1_score"], 4),
                    "auc_roc": round(evaluations[key]["auc_roc"], 4),
                },
                "confusion_matrix": evaluations[key]["confusion_matrix"],
            }
            for key, spec in MODEL_SPECS.items()
        },
        "examples": {
            "genuine": sample_genuine,
            "forged": sample_forged,
        },
    }

    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    full_experiments = {
        "eda": eda_summary,
        "deduplication": {
            "raw_rows": int(len(df_raw)),
            "duplicates_removed": int(duplicates_removed),
            "clean_rows": int(len(df)),
            "clean_class_counts": {int(k): int(v) for k, v in y.value_counts().sort_index().items()},
            "train_test_exact_overlap": int(test_overlap),
        },
        "split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_class_counts": {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
        "experiments": experiments,
        "test_evaluations": {
            key: {
                "model_name": ev["model_name"],
                "best_params": ev["best_params"],
                "best_cv_f1": ev["best_cv_f1"],
                "accuracy": round(ev["accuracy"], 4),
                "precision": round(ev["precision"], 4),
                "recall": round(ev["recall"], 4),
                "f1_score": round(ev["f1_score"], 4),
                "auc_roc": round(ev["auc_roc"], 4),
                "confusion_matrix": ev["confusion_matrix"],
            }
            for key, ev in evaluations.items()
        },
    }

    (reports_dir / "experiments_summary.json").write_text(
        json.dumps(full_experiments, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "metrics_table": metrics_df,
        "metadata": metadata,
        "experiments": full_experiments,
    }


if __name__ == "__main__":
    result = train_and_evaluate_all()
    print("\n=== Tabela Comparativa de Métricas (Conjunto de Teste) ===")
    print(result["metrics_table"].to_string(index=False))
    print("\n=== Melhores Hiperparâmetros ===")
    for model_key, info in result["metadata"]["models"].items():
        print(f"- {info['display_name']}: {info['best_params']} (CV F1 = {info['best_cv_f1']:.4f})")
