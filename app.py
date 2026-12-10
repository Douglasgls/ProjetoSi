"""Interface web em Streamlit para classificação de cédulas (Banknote Classifier).

Esta aplicação carrega exclusivamente os Pipelines já treinados e persistidos em
`models/*.joblib`, sem executar treinamento durante as previsões.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT
from src.prediction import (
    MODEL_DISPLAY_NAMES,
    load_all_models,
    load_metadata,
    predict_banknote,
)

REPORTS_DIR = PROJECT_ROOT / "reports"

st.set_page_config(
    page_title="Banknote Classifier",
    page_icon="💵",
    layout="wide",
)


@st.cache_resource
def get_trained_models():
    """Carrega em cache os três Pipelines previamente treinados com Joblib."""
    return load_all_models()


@st.cache_data
def get_metadata():
    """Carrega em cache os metadados dos modelos e exemplos reais do dataset."""
    return load_metadata()


@st.cache_data
def get_metrics_table() -> pd.DataFrame | None:
    """Carrega a tabela real de métricas gerada na fase de avaliação."""
    metrics_path = REPORTS_DIR / "metrics.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path)
    return None


def _init_session_state(metadata: dict) -> None:
    """Inicializa os valores das características no estado da sessão."""
    stats = metadata["dataset"]["feature_stats"]
    defaults = {
        "variance": float(stats["variance"]["median"]),
        "skewness": float(stats["skewness"]["median"]),
        "curtosis": float(stats["curtosis"]["median"]),
        "entropy": float(stats["entropy"]["median"]),
        "loaded_example_note": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_example(example: dict, label: str) -> None:
    """Preenche os campos de entrada com um registro real do dataset."""
    st.session_state["variance"] = float(example["variance"])
    st.session_state["skewness"] = float(example["skewness"])
    st.session_state["curtosis"] = float(example["curtosis"])
    st.session_state["entropy"] = float(example["entropy"])
    st.session_state["loaded_example_note"] = (
        f"Exemplo real carregado do dataset UCI — Classe real: **{label}** "
        f"(class = {int(example['class'])})."
    )


def main() -> None:
    st.title("💵 Banknote Classifier — Classificação de Cédulas")
    st.markdown(
        "Aplicação de Aprendizado de Máquina para classificar cédulas em **Genuína (classe 0)** "
        "ou **Falsificada (classe 1)** utilizando o dataset oficial **Banknote Authentication (UCI)**."
    )

    st.info(
        "**Aviso importante sobre os dados de entrada:** este sistema **não realiza processamento "
        "de imagens**. Os quatro campos abaixo (`variance`, `skewness`, `curtosis` e `entropy`) "
        "correspondem a características numéricas previamente extraídas de imagens de cédulas por "
        "meio da **Transformação Wavelet** — portanto, não são medidas obtidas diretamente de uma "
        "cédula física. Utilize os botões de exemplo real para facilitar testes e demonstrações."
    )

    try:
        models = get_trained_models()
        metadata = get_metadata()
    except FileNotFoundError as exc:
        st.error(
            f"Modelos treinados não encontrados: {exc}\n\n"
            "Execute primeiro o treinamento via terminal: `python -m src.train`"
        )
        return

    _init_session_state(metadata)

    tab_predict, tab_comparison = st.tabs(
        ["🔍 Classificar Cédula", "📊 Comparação dos Modelos"]
    )

    with tab_predict:
        col_left, col_right = st.columns([1.2, 1.0], gap="large")

        with col_left:
            st.subheader("1. Carregar exemplo real do dataset (opcional)")
            genuine_examples = metadata["examples"]["genuine"]
            forged_examples = metadata["examples"]["forged"]

            ex_col1, ex_col2 = st.columns(2)
            with ex_col1:
                genuine_idx = st.selectbox(
                    "Exemplo de Cédula Genuína (classe 0)",
                    options=list(range(len(genuine_examples))),
                    format_func=lambda i: f"Genuína #{i + 1} (var={genuine_examples[i]['variance']:.2f})",
                )
                if st.button("Carregar exemplo Genuína", width="stretch"):
                    _apply_example(genuine_examples[genuine_idx], "Genuína")

            with ex_col2:
                forged_idx = st.selectbox(
                    "Exemplo de Cédula Falsificada (classe 1)",
                    options=list(range(len(forged_examples))),
                    format_func=lambda i: f"Falsificada #{i + 1} (var={forged_examples[i]['variance']:.2f})",
                )
                if st.button("Carregar exemplo Falsificada", width="stretch"):
                    _apply_example(forged_examples[forged_idx], "Falsificada")

            if st.session_state.get("loaded_example_note"):
                st.caption(st.session_state["loaded_example_note"])

            st.divider()
            st.subheader("2. Informar características numéricas (Wavelet)")

            stats = metadata["dataset"]["feature_stats"]
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                variance = st.number_input(
                    "Variance (variância da imagem Wavelet)",
                    key="variance",
                    format="%.4f",
                    step=0.1,
                    help=f"Faixa no dataset: [{stats['variance']['min']}, {stats['variance']['max']}]",
                )
                curtosis = st.number_input(
                    "Curtosis (curtose da imagem Wavelet)",
                    key="curtosis",
                    format="%.4f",
                    step=0.1,
                    help=f"Faixa no dataset: [{stats['curtosis']['min']}, {stats['curtosis']['max']}]",
                )
            with f_col2:
                skewness = st.number_input(
                    "Skewness (assimetria da imagem Wavelet)",
                    key="skewness",
                    format="%.4f",
                    step=0.1,
                    help=f"Faixa no dataset: [{stats['skewness']['min']}, {stats['skewness']['max']}]",
                )
                entropy = st.number_input(
                    "Entropy (entropia da imagem)",
                    key="entropy",
                    format="%.4f",
                    step=0.1,
                    help=f"Faixa no dataset: [{stats['entropy']['min']}, {stats['entropy']['max']}]",
                )

            st.subheader("3. Selecionar algoritmo")
            model_options = {
                "knn": "KNN — K-Nearest Neighbors (Obrigatório)",
                "decision_tree": "Árvore de Decisão — Decision Tree (Obrigatório)",
                "svm": "SVM — Support Vector Machine (Algoritmo Extra)",
            }
            selected_key = st.selectbox(
                "Modelo pré-treinado",
                options=list(model_options.keys()),
                format_func=lambda k: model_options[k],
            )

            classify_clicked = st.button(
                "Classificar Cédula",
                type="primary",
                width="stretch",
            )

        with col_right:
            st.subheader("Resultado da Classificação")
            selected_meta = metadata["models"][selected_key]
            st.caption(
                f"Modelo selecionado: **{MODEL_DISPLAY_NAMES[selected_key]}** | "
                f"Melhores hiperparâmetros: `{selected_meta['best_params']}`"
            )

            if classify_clicked:
                try:
                    prediction = predict_banknote(
                        model=models[selected_key],
                        variance=variance,
                        skewness=skewness,
                        curtosis=curtosis,
                        entropy=entropy,
                    )
                except Exception as exc:
                    st.error(f"Erro ao executar a previsão: {exc}")
                else:
                    if prediction["predicted_class"] == 0:
                        st.success("### ✅ Cédula Genuína (Classe 0)")
                    else:
                        st.error("### ⚠️ Cédula Falsificada (Classe 1)")

                    probs = prediction["probabilities"]
                    if probs is not None:
                        st.markdown("#### Probabilidade estimada por classe")
                        p_gen = probs["Genuína"]
                        p_for = probs["Falsificada"]

                        m_col1, m_col2 = st.columns(2)
                        m_col1.metric("Genuína (Classe 0)", f"{p_gen * 100:.2f}%")
                        m_col2.metric("Falsificada (Classe 1)", f"{p_for * 100:.2f}%")

                        st.progress(p_gen, text=f"Genuína: {p_gen * 100:.2f}%")
                        st.progress(p_for, text=f"Falsificada: {p_for * 100:.2f}%")
                    else:
                        st.info("Este modelo não disponibiliza probabilidades estimadas.")

                    with st.expander("Detalhes da entrada enviada ao Pipeline"):
                        st.json(prediction["features"])
            else:
                st.markdown(
                    "Informe os valores das quatro características (ou carregue um exemplo real) "
                    "e clique em **Classificar Cédula** para visualizar o resultado."
                )

    with tab_comparison:
        ds_info = metadata["dataset"]
        st.subheader(
            f"Desempenho Real no Conjunto de Teste (20% — {ds_info['test_rows']} amostras únicas)"
        )
        st.caption(
            f"Dataset original: {ds_info['raw_rows']} registros | "
            f"Duplicatas exatas removidas antes do split: {ds_info['duplicates_removed']} | "
            f"Registros únicos utilizados: {ds_info['n_rows']} "
            f"({ds_info['train_rows']} treino / {ds_info['test_rows']} teste)."
        )
        metrics_df = get_metrics_table()
        if metrics_df is not None:
            st.dataframe(metrics_df, width="stretch", hide_index=True)

        st.markdown("#### Melhores hiperparâmetros selecionados via GridSearchCV (5-fold)")
        hp_rows = [
            {
                "Modelo": info["display_name"],
                "Melhores Hiperparâmetros": str(info["best_params"]),
                "F1 Médio (Validação Cruzada)": info["best_cv_f1"],
                "F1 (Conjunto de Teste)": info["test_metrics"]["f1_score"],
            }
            for info in metadata["models"].values()
        ]
        st.dataframe(pd.DataFrame(hp_rows), width="stretch", hide_index=True)

        img_col1, img_col2 = st.columns(2)
        roc_path = REPORTS_DIR / "roc_comparison.png"
        metrics_plot_path = REPORTS_DIR / "metrics_comparison.png"
        if roc_path.exists():
            img_col1.image(str(roc_path), caption="Comparação das Curvas ROC")
        if metrics_plot_path.exists():
            img_col2.image(str(metrics_plot_path), caption="Comparação das Métricas no Teste")

        st.markdown("#### Matrizes de Confusão")
        cm_cols = st.columns(3)
        for col, key in zip(cm_cols, ["knn", "decision_tree", "svm"]):
            cm_path = REPORTS_DIR / "confusion_matrices" / f"{key}_confusion_matrix.png"
            if cm_path.exists():
                col.image(str(cm_path), caption=MODEL_DISPLAY_NAMES[key])


if __name__ == "__main__":
    main()
