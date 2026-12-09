# Banknote Classifier

Aplicação de Aprendizado de Máquina para classificação binária de cédulas em **Genuína (classe 0)** ou **Falsificada (classe 1)**, utilizando o dataset oficial **Banknote Authentication** do UCI Machine Learning Repository.

---

## 1. Apresentação e Problema Resolvido

A identificação de cédulas falsificadas é um problema clássico de classificação binária supervisionada. Neste projeto, implementamos, comparamos e disponibilizamos em uma interface web três modelos de classificação treinados sob exatamente o mesmo protocolo experimental:

- **K-Nearest Neighbors (KNN)** — algoritmo obrigatório.
- **Árvore de Decisão (Decision Tree)** — algoritmo obrigatório.
- **Support Vector Machine (SVM)** — algoritmo adicional (extra).

> **Importante:** o sistema **não realiza processamento de imagens**. Ele recebe as quatro características numéricas já extraídas de imagens de cédulas por meio da Transformação Wavelet e realiza a classificação a partir desses valores.

---

## 2. Descrição do Dataset

- **Fonte oficial:** [UCI Machine Learning Repository — Banknote Authentication (ID 267)](https://archive.ics.uci.edu/dataset/267/banknote)
- **Obtenção:** download automatizado via `ucimlrepo` com cópia local salva em `data/banknote.csv`.
- **Total de registros:** `1.372`
- **Variável alvo (`class`):**
  - `0` — **Genuína:** `762` registros (`55,54%`)
  - `1` — **Falsificada (classe positiva nas métricas binárias):** `610` registros (`44,46%`)
- **Tipos de dados:** todas as 4 características são `float64` e a variável alvo `class` é `int64`.
- **Valores ausentes:** `0` em todas as colunas.
- **Registros duplicados:** `24` linhas duplicadas identificadas.
- **Valores extremos (critério 1,5 × IQR):**
  - `variance`: `0` outliers (`0,00%`)
  - `skewness`: `0` outliers (`0,00%`)
  - `curtosis`: `59` outliers (`4,30%`)
  - `entropy`: `33` outliers (`2,41%`)

### Decisões de pré-processamento e divisão dos dados

- **Remoção de duplicatas exatas antes do split:** na auditoria dos dados originais, foram identificados `24` registros duplicados exatos (todos pertencentes à classe `0` — Genuína). Verificou-se que, sem a remoção prévia, `9` amostras do conjunto de teste seriam cópias exatas de registros presentes no conjunto de treino, causando vazamento de dados (*data leakage*) e resultados artificialmente otimistas. Por isso, as `24` duplicatas exatas são removidas **antes** da divisão treino/teste, resultando em **`1.348` registros únicos** (`738` genuínas e `610` falsificadas) e **sobreposição exata = `0`** entre treino e teste.
- **Manutenção de outliers:** os valores extremos em `curtosis` e `entropy` não foram excluídos automaticamente, pois refletem a distribuição real das extrações Wavelet.
- **Divisão treino/teste:** `80%` para treinamento (`1.078` amostras únicas: `590` genuínas e `488` falsificadas) e `20%` para teste (`270` amostras únicas: `148` genuínas e `122` falsificadas), com `random_state=42` e `stratify=y`.
- **Prevenção de vazamento de dados (data leakage):** o conjunto de teste foi mantido isolado durante toda a seleção de hiperparâmetros (`GridSearchCV` com `StratifiedKFold(n_splits=5)`). Todas as transformações (`SimpleImputer` e `StandardScaler`) estão encapsuladas em `Pipeline` do Scikit-learn.

### Gráficos da Análise Exploratória (EDA)

![Distribuição das Classes](reports/eda/class_distribution.png)

![Distribuição das Características por Classe](reports/eda/feature_distributions.png)

![Boxplots das Características por Classe](reports/eda/feature_boxplots.png)

![Matriz de Correlação](reports/eda/correlation_matrix.png)

---

## 3. Explicação das Quatro Características

As amostras foram originalmente geradas a partir de imagens em tons de cinza (400 × 400 pixels) de cédulas genuínas e falsificadas submetidas à **Transformação Wavelet**, da qual foram extraídas quatro medidas estatísticas:

| Característica | Descrição | Mínimo | Mediana | Máximo |
|---|---|---:|---:|---:|
| `variance` | Variância da imagem transformada por Wavelet (mede a dispersão dos coeficientes). | -7,0421 | 0,4962 | 6,8248 |
| `skewness` | Assimetria da distribuição dos coeficientes Wavelet. | -13,7731 | 2,3197 | 12,9516 |
| `curtosis` | Curtose (grau de achatamento/caudas) dos coeficientes Wavelet. | -5,2861 | 0,6166 | 17,9274 |
| `entropy` | Entropia da imagem, relacionada à complexidade/desordem dos tons. | -8,5482 | -0,5866 | 2,4495 |

---

## 4. Explicação dos Três Algoritmos

### 4.1 K-Nearest Neighbors (KNN) — Obrigatório

O **KNN** é um algoritmo baseado em instâncias que classifica uma nova amostra consultando os `K` vizinhos mais próximos no conjunto de treinamento segundo uma métrica de distância (neste projeto testamos `K ∈ {3, 5, 7}` com distâncias **Euclidiana** e **Manhattan**). Por depender diretamente do cálculo de distâncias entre pontos, o pipeline aplica `StandardScaler` para colocar todas as variáveis na mesma escala.

### 4.2 Árvore de Decisão (Decision Tree) — Obrigatório

A **Árvore de Decisão** particiona recursivamente o espaço de características por meio de regras do tipo *"se característica ≤ limiar"*, buscando subconjuntos cada vez mais puros em relação à classe. Como os cortes dependem apenas da ordenação relativa de cada variável isoladamente, **não exige normalização** (`StandardScaler`), trabalhando com os valores originais das características. Foram avaliadas profundidades `max_depth ∈ {3, 5, 7, 10, None}` para analisar o equilíbrio entre viés e overfitting.

### 4.3 Support Vector Machine (SVM) — Algoritmo Extra

A **Support Vector Machine (SVM)** é um algoritmo de classificação supervisionada que busca encontrar a fronteira de decisão ótima entre as classes maximizando a distância até os pontos mais próximos de cada classe.

- **Hiperplano:** é a fronteira de decisão que separa as classes no espaço de características (uma linha em 2D, um plano em 3D ou um hiperplano em dimensões superiores).
- **Vetores de suporte:** são as amostras de treinamento posicionadas mais próximas do hiperplano de separação. São exatamente esses pontos críticos que definem a posição e a inclinação da fronteira de decisão.
- **Margem de separação:** é a distância entre o hiperplano e os vetores de suporte mais próximos de cada classe. A SVM maximiza essa margem para melhorar a capacidade de generalização em dados novos. O hiperparâmetro `C` controla o equilíbrio entre manter uma margem mais larga e penalizar erros de classificação no treino.
- **Kernel Linear vs. Kernel RBF:**
  - **Kernel Linear (`linear`):** busca um hiperplano reto diretamente no espaço original das características. Funciona muito bem quando as classes são linearmente separáveis, mas perde desempenho se a fronteira real for curva.
  - **Kernel RBF (`rbf` — Radial Basis Function):** projeta implicitamente os dados para um espaço de maior dimensão por meio do *kernel trick*, permitindo construir fronteiras de decisão não lineares complexas e suaves.

No projeto, o SVM utiliza `StandardScaler` dentro do `Pipeline` e foi testado com `kernel ∈ {linear, rbf}` e `C ∈ {0.1, 1, 10}`.

---

## 5. Tecnologias Utilizadas

- **Python 3**
- **Pandas** e **NumPy** — manipulação e cálculo numérico
- **Scikit-learn** — pré-processamento, `Pipeline`, `GridSearchCV`, `StratifiedKFold`, modelos e métricas
- **Matplotlib** e **Seaborn** — gráficos exploratórios e relatórios de avaliação
- **Joblib** — persistência dos pipelines treinados
- **Streamlit** — interface web interativa
- **ucimlrepo** — obtenção oficial do dataset da UCI
- **Pytest** — testes automatizados

---

## 6. Estrutura de Diretórios

```text
TPCNN/
├── app.py                              # Interface web Streamlit (apenas inferência)
├── requirements.txt                    # Dependências do projeto
├── pytest.ini                          # Configuração do Pytest
├── README.md                           # Documentação completa
├── .gitignore
│
├── data/
│   └── banknote.csv                    # Cópia local do dataset oficial da UCI
│
├── models/
│   ├── knn_model.joblib                # Pipeline completo treinado (KNN)
│   ├── decision_tree_model.joblib      # Pipeline completo treinado (Árvore de Decisão)
│   ├── svm_model.joblib                # Pipeline completo treinado (SVM)
│   └── model_metadata.json             # Hiperparâmetros, métricas e exemplos reais
│
├── reports/
│   ├── metrics.csv                     # Tabela comparativa real no conjunto de teste
│   ├── experiments_summary.json        # Histórico completo da EDA e GridSearchCV
│   ├── roc_comparison.png              # Curvas ROC dos três modelos
│   ├── metrics_comparison.png          # Gráfico comparativo das métricas
│   ├── decision_tree_visualization.png # Visualização da Árvore de Decisão treinada
│   ├── confusion_matrices/
│   │   ├── knn_confusion_matrix.png
│   │   ├── decision_tree_confusion_matrix.png
│   │   └── svm_confusion_matrix.png
│   └── eda/
│       ├── class_distribution.png
│       ├── feature_distributions.png
│       ├── feature_boxplots.png
│       ├── correlation_matrix.png
│       └── eda_summary.json
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Carga do dataset via ucimlrepo e EDA
│   ├── preprocessing.py                # Split estratificado e construção dos Pipelines
│   ├── train.py                        # GridSearchCV, treinamento e persistência
│   ├── evaluation.py                   # Métricas e geração de gráficos
│   └── prediction.py                   # Carga dos modelos Joblib e previsão
│
└── tests/
    └── test_prediction.py              # Testes automatizados ponta a ponta
```

---

## 7. Instalação e Execução

### 7.1 Instalação das dependências

```bash
# Criar e ativar ambiente virtual (exemplo com uv ou python -m venv)
python3 -m venv .venv
source .venv/bin/activate

# Instalar dependências
pip install -r requirements.txt
```

### 7.2 Executar treinamento, avaliação e geração de relatórios

```bash
python -m src.train
```

O comando realiza o download do dataset (caso ainda não exista localmente), gera os gráficos da EDA, executa o `GridSearchCV` com validação cruzada estratificada (5 folds) exclusivamente no conjunto de treino, avalia os melhores modelos no conjunto de teste (20%), salva os gráficos em `reports/` e persiste os pipelines treinados em `models/`.

### 7.3 Executar a interface web (Streamlit)

```bash
streamlit run app.py
```

### 7.4 Executar os testes automatizados

```bash
pytest -v
```

---

## 8. Métricas de Avaliação e Resultados Reais

Todos os valores abaixo foram calculados exclusivamente a partir das previsões no **conjunto de teste isolado (`270` amostras únicas: `148` genuínas e `122` falsificadas, com `0` sobreposição com o treino)**, considerando a **classe 1 (Falsificada)** como classe positiva.

### 8.1 Tabela comparativa (Conjunto de Teste)

| Modelo | Melhores Hiperparâmetros (CV 5-fold) | F1 Médio (CV) | Acurácia | Precisão | Recall | F1-Score | AUC-ROC |
|---|---|---:|---:|---:|---:|---:|---:|
| **KNN** | `n_neighbors=3`, `metric='euclidean'` | 0,9980 | **1,0000** | **1,0000** | **1,0000** | **1,0000** | **1,0000** |
| **Árvore de Decisão** | `max_depth=7` | 0,9775 | 0,9963 | 1,0000 | 0,9918 | 0,9959 | 0,9959 |
| **SVM (Extra)** | `kernel='rbf'`, `C=10` | **1,0000** | **1,0000** | **1,0000** | **1,0000** | **1,0000** | **1,0000** |

### 8.2 Gráficos de Avaliação

![Comparação das Curvas ROC](reports/roc_comparison.png)

![Comparação de Métricas no Conjunto de Teste](reports/metrics_comparison.png)

#### Matrizes de Confusão

| KNN | Árvore de Decisão | SVM |
| :---: | :---: | :---: |
| ![Matriz KNN](reports/confusion_matrices/knn_confusion_matrix.png) | ![Matriz Árvore](reports/confusion_matrices/decision_tree_confusion_matrix.png) | ![Matriz SVM](reports/confusion_matrices/svm_confusion_matrix.png) |

#### Visualização da Árvore de Decisão Treinada

![Árvore de Decisão](reports/decision_tree_visualization.png)

---

## 9. Análise Científica dos Resultados

1. **Qual modelo apresentou melhor desempenho?**
   No conjunto de teste (`270` amostras únicas), **KNN** e **SVM (kernel RBF)** empataram com desempenho perfeito (`1,0000` em todas as métricas). Na validação cruzada 5-fold sobre os dados de treino, o **SVM (`kernel='rbf', C=10`)** obteve F1 médio de `1,0000 ± 0,0000`, ligeiramente acima do **KNN** (`0,9980 ± 0,0025`) e da **Árvore de Decisão** (`0,9775 ± 0,0041`).

2. **Qual apresentou melhor equilíbrio entre precisão e recall?**
   **KNN** e **SVM** alcançaram `Precisão = 1,0000` e `Recall = 1,0000` (`F1 = 1,0000`). A **Árvore de Decisão** obteve `Precisão = 1,0000` e `Recall = 0,9918` (`F1 = 0,9959`).

3. **Qual teve melhor AUC-ROC?**
   **KNN** e **SVM** empataram com `AUC-ROC = 1,0000`, seguidos de perto pela **Árvore de Decisão** com `AUC-ROC = 0,9959`.

4. **Quais foram os principais erros observados nas matrizes de confusão?**
   - **KNN e SVM:** `0` falsos positivos e `0` falsos negativos (`TN = 148`, `TP = 122`).
   - **Árvore de Decisão:** `0` falsos positivos e apenas `1` falso negativo (`FN = 1` cédula falsificada classificada como genuína), com `TN = 148` e `TP = 121`. No contexto de detecção de falsificação, um falso negativo é o erro mais sensível, o que reforça a vantagem de **KNN** e **SVM** neste cenário.

5. **O KNN foi influenciado pela padronização?**
   Em um experimento comparativo adicional na validação cruzada (com `K=3` e distância Euclidiana), o KNN obteve F1 médio de `0,9980 ± 0,0025` **com** `StandardScaler` e `0,9990 ± 0,0021` **sem** `StandardScaler` (diferença mínima de `0,0010`). Isso ocorre porque, neste dataset específico, as variáveis de maior amplitude natural (`skewness` e `curtosis`) são também altamente discriminativas, enquanto `entropy` tem menor correlação com a classe. Ainda assim, manter o `StandardScaler` no `Pipeline` é a prática cientificamente recomendada para algoritmos baseados em distância, pois evita dependência arbitrária de escala e manteve `1,0000` no conjunto de teste.

6. **A profundidade da árvore influenciou a generalização?**
   Sim, de forma clara na validação cruzada:
   - `max_depth=3`: F1 treino = `0,9411` vs. F1 CV = `0,9289` (subajuste / *underfitting*).
   - `max_depth=5`: F1 treino = `0,9923` vs. F1 CV = `0,9671` (ganho expressivo de capacidade).
   - `max_depth=7`, `10` e `None`: a árvore estabilizou em profundidade real `7` (`23` folhas), atingindo F1 treino = `1,0000` e F1 CV = `0,9775 ± 0,0041`. A diferença entre treino (`1,0000`) e CV (`0,9775`) mostra leve tendência a sobreajuste em relação ao SVM e ao KNN, mas com ótima generalização no teste (`0,9963` de acurácia).

7. **Qual foi o comportamento do SVM com diferentes kernels?**
   - **Kernel Linear:** alcançou F1 CV de `0,9939 ± 0,0020` para `C=0.1`, `C=1` e `C=10`. Isso demonstra que as classes são quase linearmente separáveis, mas existe pequena sobreposição não linear na fronteira.
   - **Kernel RBF:** atingiu F1 CV de `0,9980` (`C=0.1`), `0,9990` (`C=1`) e `1,0000` (`C=10`), evidenciando que a projeção não linear do kernel RBF separa perfeitamente as cédulas genuínas das falsificadas neste espaço de características.

8. **Houve diferença significativa entre os algoritmos?**
   Mesmo após remover as `24` duplicatas exatas (eliminando qualquer vazamento entre treino e teste), todos os três modelos obtiveram desempenho excelente (> `99,5%` de acurácia e F1 no conjunto de teste), reflexo da alta qualidade discriminativa das características extraídas via Transformação Wavelet. Ainda assim, **SVM (RBF)** e **KNN** superaram a **Árvore de Decisão** evitando o falso negativo da árvore, enquanto a **Árvore de Decisão** oferece como vantagem a interpretabilidade direta das regras de decisão.

---

## 10. Limitações do Projeto

- **Sem processamento de imagens:** a aplicação não recebe fotos ou scans de cédulas; ela depende exclusivamente das quatro variáveis numéricas já extraídas por Transformação Wavelet (`variance`, `skewness`, `curtosis`, `entropy`).
- **Escopo do dataset:** os modelos foram treinados e validados apenas sobre o conjunto *Banknote Authentication* da UCI (`1.348` amostras únicas após deduplicação) e não devem ser usados para validação financeira real de moedas contemporâneas sem re-treinamento em dados atualizados e pipeline completo de visão computacional.
- **Alta separabilidade do benchmark:** como o dataset da UCI possui fronteiras muito bem definidas no espaço Wavelet, métricas próximas a 100% são esperadas mesmo sem duplicatas, mas em dados reais com ruído de captura/iluminação o desempenho tende a ser menor.

