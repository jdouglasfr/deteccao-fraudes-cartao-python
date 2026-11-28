# Detecção de Anomalias em Transações Financeiras com Python

Projeto prático de Machine Learning voltado à **detecção de fraudes em transações reais de cartão de crédito**, desenvolvido como Desafio de Projeto do **Bootcamp Bradesco – Agentes de IA do Zero à Prática (DIO)**.

O foco principal do projeto é lidar corretamente com um **cenário altamente desbalanceado**, indo além da acurácia para avaliar, comparar e explicar decisões de modelos de classificação.

---

## 1. O Problema e o Desafio do Desbalanceamento

A base utilizada contém **284.807 transações reais** de cartão de crédito com 31 atributos (`Time`, `Amount`, variáveis anonimizadas `V1` a `V28` via PCA e o alvo `Class`, onde `0` = transação normal e `1` = fraude):

- **Transações normais (`0`):** 99,83% (`0.998273`)
- **Transações fraudulentas (`1`):** 0,17% (`0.001727`)

### Por que a acurácia engana?
Em uma base onde mais de 99,8% dos casos são normais, um modelo que simplesmente classifica todas as transações como "não fraude" atinge **~100% de acurácia (`1.00`)**, mas falha completamente no objetivo do negócio ao deixar 100% das fraudes passarem.

Por isso, a avaliação foi concentrada na **classe de fraude (`1`)**, utilizando:
- **Recall:** proporção de fraudes reais que o modelo conseguiu identificar (métrica prioritária para reduzir prejuízos).
- **Precision (Precisão):** entre as transações marcadas como fraude, quantas eram fraudes reais (controla falsos alarmes).
- **F1-Score:** média harmônica entre Precision e Recall.
- **Curva ROC (AUC)** e **Curva de Precisão-Recall** (especialmente informativa em bases desbalanceadas).

---

## 2. Preparação dos Dados

- **Leitura direta via URL:** o dataset é carregado diretamente pelo link oficial com `pandas.read_csv`, sem armazenar o arquivo `.csv` (> 100 MB) no repositório.
- **Transformação logarítmica (`np.log1p`):** aplicada sobre `Amount` criando `Amount_log`, reduzindo a assimetria causada por valores extremos de compra.
- **Padronização (`StandardScaler`):** criação de `Amount_scaled` e uso posterior de `Pipeline` integrando `StandardScaler` + modelo para evitar vazamento de dados (*data leakage*).
- **Divisão estratificada (`train_test_split`):** separação em **80% treino / 20% teste** (`test_size=0.2`, `random_state=42`, `stratify=y`), preservando a proporção real de 0,17% de fraudes em ambos os conjuntos (**98 fraudes** no conjunto de teste).

---

## 3. Comparação dos Modelos (Classe `1` – Fraude)

| Modelo / Configuração | Precision | Recall | F1-Score | Observações |
| :--- | :---: | :---: | :---: | :--- |
| **Regressão Logística** *(baseline, limiar `0.5`)* | 0.81 | 0.70 | 0.75 | ROC AUC = `0.958`; deixou 30% das fraudes passarem |
| **Pipeline (`StandardScaler` + Reg. Logística, limiar `0.3`)** | 0.74 | 0.69 | 0.72 | Padronização integrada ao Pipeline sem aviso de convergência |
| **Random Forest** *(`n_estimators=50`, `max_depth=10`, `class_weight="balanced"`)* | 0.82 | 0.82 | 0.82 | Ganho expressivo de +12 p.p. no Recall em relação ao baseline |
| **XGBoost** *(`scale_pos_weight=10`, `eval_metric="logloss"`)* | **0.89** | **0.84** | **0.86** | **Melhor desempenho geral** em todas as métricas (treino em ~7s) |

### Ajuste de Hiperparâmetros (`GridSearchCV`)
Foi executada busca em grade com validação cruzada (`cv=3`) otimizando especificamente pelo **`scoring="recall"`** no `XGBClassifier`:
- **Espaço testado:** `max_depth` em `[3, 5]` e `n_estimators` em `[50, 100]`
- **Melhor combinação encontrada:** `{'max_depth': 3, 'n_estimators': 100}`

---

## 4. Limiar de Decisão e Explicabilidade (SHAP)

- **Limiar de decisão (*threshold*):** foi avaliada a redução do limiar padrão de `0.5` para `0.3` para aumentar a sensibilidade a fraudes. Na Regressão Logística inicial, o ajuste elevou o Recall de `0.70` para `0.76` (F1 de `0.75` para `0.77`); já com a padronização completa no `Pipeline`, o desempenho ficou abaixo dos modelos baseados em árvores, consolidando o **XGBoost** como melhor escolha para o problema.
- **Importância das variáveis e SHAP:** a análise de `feature_importances_` do XGBoost e os valores **SHAP** (calculados sobre as 100 primeiras amostras de teste com `shap.Explainer(xgb)`) evidenciaram que as variáveis **`V14` (+1.4)** e **`V4` (+1.2)** tiveram o maior peso individual nas decisões do modelo, seguidas por **`V12` (+0.45)**, **`V10` (+0.43)**, **`V8` (+0.38)**, **`V16` (+0.37)** e **`Time` (+0.35)**.

---

## 5. Diferenciais em Relação à Aula Base

1. **Divisão 80/20 (`test_size=0.2`):** alteração da proporção de divisão estratificada (em vez de 70/30) para oferecer mais exemplos da classe minoritária (fraude) durante o treinamento dos modelos.
2. **Alinhamento das probabilidades no `Pipeline`:** recálculo explícito de `pipeline.predict_proba(X_test)[:, 1]` antes da avaliação com limiar `0.3`, garantindo consistência entre o modelo padronizado no `Pipeline` e as métricas reportadas.
3. **Verificação visual da transformação de `Amount`:** exibição tabular comparativa entre `Amount` e `Amount_log` diretamente no notebook para documentar o impacto do pré-processamento.

---

## 6. Estrutura do Repositório e Execução

```text
.
├── deteccao_fraudes_cartao_python.ipynb   # Notebook completo com código, tabelas e gráficos salvos
└── README.md                              # Documentação e análise dos resultados
```

### Como executar
1. Abra o arquivo `deteccao_fraudes_cartao_python.ipynb` no **Google Colab** (ou Jupyter Notebook).
2. Execute todas as células em ordem (*Ambiente de execução → Executar tudo*).
3. A base é carregada automaticamente via URL: `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`.

---

## Tecnologias Utilizadas
- **Python 3**
- **Pandas** e **NumPy**
- **Scikit-learn** (`StandardScaler`, `train_test_split`, `LogisticRegression`, `RandomForestClassifier`, `Pipeline`, `GridSearchCV`, métricas)
- **XGBoost**
- **Matplotlib**
- **SHAP**
