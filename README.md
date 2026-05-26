# Credit Risk Scoring

Predicting next-month credit-card default probability using the [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) dataset (30,000 Taiwanese cardholders, Apr–Sep 2005).

A portfolio project demonstrating end-to-end data science: SQL-based feature engineering with DuckDB, multi-model comparison tracked with MLflow, and SHAP explainability.

---

## Results

| Model | ROC-AUC | Gini | KS Stat |
|---|---|---|---|
| Logistic Regression | 0.7445 | 0.4889 | 0.3900 |
| XGBoost | 0.7778 | 0.5555 | 0.4261 |
| LightGBM | **0.7778** | **0.5555** | **0.4315** |

LightGBM and XGBoost tie on ROC-AUC/Gini; LightGBM edges ahead on KS, so it is selected as the production candidate. SHAP explanations are in `docs/shap_summary.png` (global) and `docs/shap_waterfall.png` (highest-risk applicant).

---

## Project Structure

```
credit-risk-scoring/
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb # SQL feature engineering
│   └── 03_modelling.ipynb          # Model training + SHAP
├── src/credit_risk/
│   ├── data.py                     # DuckDB ingestion
│   ├── features.py                 # Feature table builder
│   ├── train.py                    # MLflow training wrapper
│   └── evaluate.py                 # ROC-AUC / Gini / KS
├── tests/                          # pytest unit tests
├── mlruns/                         # MLflow experiment history
└── docs/                           # SHAP plots
```

## Setup

**1. Clone and install**

```bash
git clone <repo-url>
cd credit-risk-scoring
pip install -r requirements.txt
pip install -e .
```

**2. Download data**

The dataset is a single Excel file published by UCI. Download and convert to CSV:

```bash
python -c "import pandas as pd; df = pd.read_excel('https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls', header=1); df = df.rename(columns={'default payment next month': 'DEFAULT'}); df.to_csv('data/raw/default_credit_clients.csv', index=False)"
```

This writes `data/raw/default_credit_clients.csv` (30,000 rows × 25 columns).

**3. Run notebooks in order**

```bash
jupyter notebook
```

Open and run:
1. `notebooks/01_eda.ipynb`
2. `notebooks/02_feature_engineering.ipynb`
3. `notebooks/03_modelling.ipynb`

**4. View MLflow experiment UI**

```bash
mlflow ui --backend-store-uri mlruns
```

Open http://localhost:5000

**5. Run tests**

```bash
pytest tests/ -v
```

---

## Key Design Decisions

- **DuckDB for local SQL** — data lives in a single `.db` file, queryable with full SQL including window functions and CTEs. No database server needed.
- **MLflow for experiment tracking** — every model run is logged. Metrics, params, and model artifacts are reproducible and comparable without rerunning notebooks.
- **SHAP for explainability** — both global (feature importance across all applicants) and local (why this specific applicant is high-risk) explanations.
- **Gini + KS alongside AUC** — industry-standard credit risk metrics, not just sklearn defaults.
- **Class imbalance handled with weights** — `class_weight='balanced'` / `scale_pos_weight`, not SMOTE. Simpler, more transparent, avoids synthetic data artifacts.

---

## Tech Stack

Python · DuckDB · pandas · scikit-learn · XGBoost · LightGBM · MLflow · SHAP
