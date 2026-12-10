"""Testes automatizados para carregamento, pré-processamento, treinamento e previsão."""

from __future__ import annotations

import math

import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    CLASS_LABELS,
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    remove_exact_duplicates,
    split_features_target,
)
from src.prediction import (
    MODEL_FILES,
    load_all_models,
    load_metadata,
    load_model,
    predict_banknote,
)
from src.preprocessing import (
    build_decision_tree_pipeline,
    build_knn_pipeline,
    build_svm_pipeline,
    split_train_test,
)


def test_load_dataset_structure():
    """Verifica se o dataset oficial é carregado corretamente com 1.372 registros e 5 colunas."""
    df = load_dataset(DEFAULT_DATA_PATH)
    assert len(df) == 1372
    assert list(df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert df.isna().sum().sum() == 0
    assert set(df[TARGET_COLUMN].unique()) == {0, 1}


def test_split_features_and_target():
    """Verifica a separação entre características (X) e variável de saída (y)."""
    df = load_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(df)
    assert len(y) == len(df)
    assert TARGET_COLUMN not in X.columns
    assert set(y.unique()) == {0, 1}


def test_remove_exact_duplicates_and_no_train_test_leakage():
    """Verifica remoção das 24 duplicatas exatas e ausência de sobreposição treino/teste."""
    df_raw = load_dataset(DEFAULT_DATA_PATH)
    df_clean, removed = remove_exact_duplicates(df_raw)

    assert removed == 24
    assert len(df_clean) == 1348
    assert int(df_clean.duplicated().sum()) == 0

    X, y = split_features_target(df_clean)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    assert len(X_train) == 1078
    assert len(X_test) == 270
    assert abs(y_train.mean() - y_test.mean()) < 0.01

    train_tuples = set(map(tuple, X_train.to_numpy()))
    overlap = sum(1 for row in X_test.to_numpy() if tuple(row) in train_tuples)
    assert overlap == 0


def test_pipelines_configuration():
    """Verifica se KNN e SVM usam StandardScaler e se Árvore de Decisão não usa normalização."""
    knn_pipe = build_knn_pipeline()
    tree_pipe = build_decision_tree_pipeline()
    svm_pipe = build_svm_pipeline()

    assert isinstance(knn_pipe, Pipeline)
    assert isinstance(tree_pipe, Pipeline)
    assert isinstance(svm_pipe, Pipeline)

    assert "scaler" in knn_pipe.named_steps
    assert isinstance(knn_pipe.named_steps["scaler"], StandardScaler)

    assert "scaler" not in tree_pipe.named_steps

    assert "scaler" in svm_pipe.named_steps
    assert isinstance(svm_pipe.named_steps["scaler"], StandardScaler)


def test_pipelines_training_and_prediction():
    """Testa o treinamento direto dos três pipelines e a geração de previsões."""
    df = load_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df)
    X_train, X_test, y_train, _ = split_train_test(X, y)

    for builder in (build_knn_pipeline, build_decision_tree_pipeline, build_svm_pipeline):
        pipeline = builder()
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test.iloc[:10])
        assert len(preds) == 10
        assert set(preds).issubset({0, 1})


def test_load_saved_models_and_metadata():
    """Verifica o carregamento dos três modelos salvos em Joblib e seus metadados."""
    models = load_all_models()
    assert set(models.keys()) == set(MODEL_FILES.keys())
    for model in models.values():
        assert isinstance(model, Pipeline)

    metadata = load_metadata()
    assert "models" in metadata
    assert set(metadata["models"].keys()) == {"knn", "decision_tree", "svm"}
    assert "examples" in metadata
    assert len(metadata["examples"]["genuine"]) > 0
    assert len(metadata["examples"]["forged"]) > 0


@pytest.mark.parametrize("model_key", ["knn", "decision_tree", "svm"])
def test_predict_banknote_with_real_examples(model_key: str):
    """Garante que cada modelo salvo classifica corretamente exemplos reais do dataset."""
    model = load_model(model_key)
    metadata = load_metadata()

    genuine_sample = metadata["examples"]["genuine"][0]
    forged_sample = metadata["examples"]["forged"][0]

    res_genuine = predict_banknote(
        model,
        variance=genuine_sample["variance"],
        skewness=genuine_sample["skewness"],
        curtosis=genuine_sample["curtosis"],
        entropy=genuine_sample["entropy"],
    )
    assert res_genuine["predicted_class"] == 0
    assert res_genuine["predicted_label"] == CLASS_LABELS[0]
    assert res_genuine["probabilities"] is not None
    assert math.isclose(
        res_genuine["probabilities"]["Genuína"] + res_genuine["probabilities"]["Falsificada"],
        1.0,
        abs_tol=1e-3,
    )

    res_forged = predict_banknote(
        model,
        variance=forged_sample["variance"],
        skewness=forged_sample["skewness"],
        curtosis=forged_sample["curtosis"],
        entropy=forged_sample["entropy"],
    )
    assert res_forged["predicted_class"] == 1
    assert res_forged["predicted_label"] == CLASS_LABELS[1]
    assert res_forged["probabilities"] is not None
    assert math.isclose(
        res_forged["probabilities"]["Genuína"] + res_forged["probabilities"]["Falsificada"],
        1.0,
        abs_tol=1e-3,
    )


def test_predict_banknote_rejects_invalid_values():
    """Garante tratamento de exceção quando uma característica inválida (NaN) é informada."""
    model = load_model("knn")
    with pytest.raises(ValueError, match="Valor inválido"):
        predict_banknote(model, variance=float("nan"), skewness=1.0, curtosis=1.0, entropy=0.0)


def test_load_model_invalid_key():
    """Garante tratamento de exceção ao solicitar uma chave de modelo inexistente."""
    with pytest.raises(ValueError, match="inválido"):
        load_model("modelo_inexistente")

