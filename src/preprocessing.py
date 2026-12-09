"""Módulo de pré-processamento, divisão estratificada dos dados e construção de Pipelines."""

from __future__ import annotations

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.20


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em treino (80%) e teste (20%) com estratificação pela classe.

    Mantém o conjunto de teste completamente isolado durante a seleção de hiperparâmetros
    para evitar vazamento de dados (data leakage).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def build_knn_pipeline() -> Pipeline:
    """Cria o Pipeline para KNN.

    O KNN calcula distâncias no espaço de atributos; por isso, a padronização com
    StandardScaler é essencial para evitar que características com maior amplitude
    (como `curtosis`) dominem o cálculo de distância sobre características de menor
    escala (como `entropy`).
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier()),
        ]
    )


def build_decision_tree_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Cria o Pipeline para Árvore de Decisão.

    Árvores de Decisão realizam cortes baseados em limiares individuais de cada
    atributo e são invariantes a transformações monotônicas de escala; portanto,
    não utilizam StandardScaler e operam sobre os valores originais das características.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(random_state=random_state)),
        ]
    )


def build_svm_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Cria o Pipeline para Support Vector Machine (SVM).

    O SVM busca o hiperplano de margem máxima e (no caso do kernel RBF) depende de
    distâncias euclidianas entre amostras. Assim, a padronização com StandardScaler
    dentro do Pipeline é indispensável e evita vazamento de dados na validação cruzada.
    `CalibratedClassifierCV(..., ensemble=False)` envolve o `SVC` para estimar
    probabilidades calibradas sem avisos de depreciação no Scikit-learn >= 1.9.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=SVC(random_state=random_state),
                    cv=5,
                    ensemble=False,
                ),
            ),
        ]
    )
