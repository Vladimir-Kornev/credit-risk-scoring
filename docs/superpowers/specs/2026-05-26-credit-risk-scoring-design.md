# Credit Risk Scoring — Design Spec
Date: 2026-05-26

> **Dataset note (2026-05-26):** Switched from Home Credit Default Risk (Kaggle gated) to UCI Default of Credit Card Clients (public). Project structure unchanged; feature engineering adapted from bureau-join to wide-column aggregation.

## Overview

A portfolio project demonstrating mid-level data science skills through a credit default prediction system. Uses the Home Credit Default Risk dataset (Kaggle). The deliverable is a hybrid project: polished notebooks for narrative and communication, a `src/` package for reusable pipeline code — mirroring how DS teams actually work.

**Goal:** Get hired as a middle data scientist by showing SQL fluency, proper ML evaluation, experiment tracking, and model explainability — without overengineering.

---

## Dataset

**Home Credit Default Risk** (Kaggle)
- Primary table: `application_train.csv` (~307k rows, 122 columns)
- Supporting table: `bureau.csv` (~1.7M rows — past credit history from Credit Bureau)
- Target: `TARGET` (1 = defaulted, 0 = repaid) — ~8% positive rate (imbalanced)
- Data stored in `data/raw/` (gitignored). Reviewer downloads from Kaggle.
- Ingested into a local DuckDB database at `data/processed/credit_risk.db` (gitignored)

---

## Project Structure

```
credit-risk-scoring/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                         # Kaggle CSVs (gitignored)
│   └── processed/                   # DuckDB .db file (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modelling.ipynb
├── src/
│   └── credit_risk/
│       ├── __init__.py
│       ├── data.py                  # DuckDB connection + CSV loading
│       ├── features.py              # SQL-based feature engineering
│       ├── train.py                 # model training + MLflow logging
│       └── evaluate.py             # metrics: ROC-AUC, Gini, KS
├── mlruns/                          # MLflow tracking (committed for portfolio visibility)
└── docs/
    └── superpowers/
        └── specs/
```

---

## Notebooks

### `01_eda.ipynb` — Exploratory Data Analysis
- Load raw CSVs into DuckDB via `src/credit_risk/data.py`
- Explore `application_train.csv`: shape, dtypes, missing values
- Analyze target distribution — show class imbalance (~8% defaults), explain business implications
- Key feature distributions: income, credit amount, age, employment duration
- Correlation heatmap for numeric features
- Bureau table overview: how many past loans per applicant, default history
- Close with 5–7 written business insights in markdown cells

### `02_feature_engineering.ipynb` — Feature Engineering
- Use DuckDB SQL to aggregate `bureau.csv` per applicant:
  - Count of past credits
  - Count of past defaults
  - Mean days credit overdue
  - Ratio of active vs closed credits
- Join bureau aggregates back to main application table
- Create derived features from existing columns:
  - Credit-to-income ratio
  - Annuity-to-income ratio
  - Employment duration ratio (years employed / age)
- Document business rationale for each feature group in markdown
- Save processed feature table back to DuckDB as `features` table

### `03_modelling.ipynb` — Modelling + Evaluation
- Load feature table from DuckDB
- Stratified train/test split (80/20), stratified on `TARGET`
- Train three models with MLflow tracking (one MLflow run per model):
  1. Logistic Regression (baseline)
  2. XGBoost
  3. LightGBM
- Print MLflow comparison table: model, ROC-AUC, Gini, KS
- Declare winning model with written justification
- SHAP summary plot (global feature importance across test set)
- SHAP waterfall plot for one high-risk applicant (local explanation)

---

## `src/credit_risk/` Modules

### `data.py`
```python
create_connection(db_path) -> duckdb.DuckDBPyConnection
load_raw_tables(conn, raw_dir)  # loads CSVs into DuckDB tables
```

### `features.py`
```python
build_feature_table(conn) -> pd.DataFrame  # runs SQL joins/aggregations, returns clean DataFrame
```

### `train.py`
```python
run_experiment(X_train, y_train, model, params, experiment_name) -> mlflow.Run
# fits model, logs: params, ROC-AUC/Gini/KS on train, saves model artifact
```

### `evaluate.py`
```python
compute_metrics(y_true, y_proba) -> dict
# returns: {"roc_auc": float, "gini": float, "ks_stat": float}
# Gini = 2*AUC - 1
# KS = max separation between TPR and FPR curves
```

---

## Models

| Model | Purpose | Imbalance handling |
|---|---|---|
| Logistic Regression | Interpretable baseline | `class_weight='balanced'` |
| XGBoost | Strong tabular performer | `scale_pos_weight=pos/neg ratio` |
| LightGBM | Fast, often wins on large tabular | `class_weight='balanced'` |

No hyperparameter tuning beyond sensible defaults — keeps it honest for mid-level. If one model clearly wins, a brief note on why suffices.

---

## Evaluation Metrics

- **ROC-AUC** — primary metric, threshold-independent
- **Gini coefficient** — `2 * AUC - 1`, industry standard in credit risk
- **KS statistic** — max distance between TPR and FPR curves, used in credit scorecards

These three together signal domain knowledge, not just `sklearn.metrics` defaults.

---

## MLflow Setup

- Local tracking server (`mlruns/` directory)
- One experiment: `"credit-risk-scoring"`
- Each model = one run, named by model type
- Logged per run: hyperparams, train metrics, test metrics, model artifact
- `mlruns/` committed to git so the reviewer can see experiment history without running anything

---

## SHAP

- Library: `shap`
- Global: `shap.summary_plot` on test set (bar + beeswarm)
- Local: `shap.waterfall_plot` for one high-risk applicant
- Both rendered as static images in notebook 03 — no interactive widgets needed

---

## README

Sections:
1. Problem statement (business context)
2. Dataset (where to download, what to place where)
3. Setup (pip install, how to run notebooks in order)
4. Results (MLflow comparison table screenshot, winning model metrics)
5. Project structure tree

---

## What This Project Does NOT Include (intentional scope limits)

- Hyperparameter tuning (Optuna, GridSearch)
- SMOTE / synthetic oversampling
- Model registry or deployment (FastAPI, Streamlit)
- Custom loss functions
- Data validation frameworks (Great Expectations)
- Drift detection

These are senior/MLE concerns. Excluding them is correct, not a gap.
