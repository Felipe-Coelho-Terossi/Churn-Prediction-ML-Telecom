# 📉 Análise de Churn com Machine Learning

Projeto de ciência de dados para prever cancelamento de clientes em uma operadora de telecom, usando o dataset [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) do Kaggle.

---

## 🎯 Objetivo

Identificar clientes com alta probabilidade de cancelar o serviço antes que isso aconteça, permitindo que a empresa tome ações de retenção de forma proativa.

---

## 📊 Resultados

| Modelo | AUC-ROC | Recall (churn) |
|---|---|---|
| Logistic Regression | 0.842 | 0.789 |
| Random Forest | 0.824 | 0.487 |
| XGBoost base | 0.820 | 0.693 |
| **XGBoost + Optuna** | **0.849** | **0.816** |

> O modelo final identifica **82% dos clientes que cancelariam**, com AUC-ROC de 0.849.

### Principais fatores de churn encontrados (SHAP)

- **Tenure** — clientes novos cancelam muito mais. Se a empresa retém o cliente nos primeiros 12 meses, a probabilidade de churn cai drasticamente.
- **Contrato mensal** — clientes sem fidelização têm taxa de churn ~3x maior que contratos anuais.
- **Fiber optic** — serviço mais caro gera mais expectativa e mais frustração.
- **Ausência de suporte técnico e segurança online** — clientes sem serviços agregados não percebem valor suficiente.

---

## 🗂 Estrutura do projeto

```
churn-analysis/
├── data/                          # Dados (não versionados)
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   ├── churn_clean.csv
│   ├── X_train.csv / X_test.csv
│   ├── model_final.pkl
│   └── *.png                      # Gráficos gerados
├── notebooks/
│   ├── 01_eda.ipynb               # Análise exploratória
│   ├── 02_preprocessing.ipynb    # Pré-processamento e feature engineering
│   └── 03_modeling.ipynb         # Modelagem, tuning e avaliação
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔍 Metodologia

### 1. Análise exploratória (EDA)
- Identificação de `TotalCharges` como string com espaços vazios no lugar de nulos
- 11 clientes com `tenure = 0` e `TotalCharges` nulo — preenchidos com 0
- Taxa de churn de **26,5%** — dataset desbalanceado
- Correlação de -0.35 entre tenure e churn, confirmando que tempo de contrato é o fator mais relevante

### 2. Pré-processamento
- Label Encoding para variáveis binárias
- One-Hot Encoding para variáveis com mais de dois valores (`Contract`, `InternetService`, `PaymentMethod`)
- StandardScaler nas variáveis numéricas (`tenure`, `MonthlyCharges`, `TotalCharges`)
- Split 80/20 com `stratify=y` para manter a proporção de churn nos dois conjuntos

### 3. Modelagem
- Treinamento de três algoritmos com tratamento de desbalanceamento (`class_weight='balanced'` e `scale_pos_weight`)
- Otimização de hiperparâmetros com **Optuna** (50 trials, busca bayesiana)
- Interpretabilidade com **SHAP** (TreeExplainer)

---

## 🚀 Como reproduzir

```bash
# 1. Clonar o repositório
git clone https://github.com/Felipe-Coelho-Terossi/churn-analysis.git
cd churn-analysis

# 2. Criar e ativar o ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 3. Instalar dependências
pip install -r requirements.txt

# 4. Baixar o dataset via Kaggle API
kaggle datasets download -d blastchar/telco-customer-churn -p data/ --unzip

# 5. Executar os notebooks em ordem
# notebooks/01_eda.ipynb
# notebooks/02_preprocessing.ipynb
# notebooks/03_modeling.ipynb
```

---

## 🛠 Tecnologias

- Python 3.14
- pandas, numpy
- scikit-learn
- XGBoost
- Optuna
- SHAP
- matplotlib, seaborn

---

## 👤 Autor

**Felipe Terossi**  
Estudante de Sistemas de Informação — Unicamp  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Felipe%20Terossi-blue?logo=linkedin)](https://www.linkedin.com/in/felipe-terossi-5096163b8/)
[![GitHub](https://img.shields.io/badge/GitHub-Felipe--Coelho--Terossi-black?logo=github)](https://github.com/Felipe-Coelho-Terossi)
