# Credit Risk Scoring

Predicting loan default probability using the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset.

A portfolio project demonstrating end-to-end data science: SQL-based feature engineering with DuckDB, multi-model comparison tracked with MLflow, and SHAP explainability.

---

## Results

| Model | ROC-AUC | Gini | KS Stat |
|---|---|---|---|
| Logistic Regression | — | — | — |
| XGBoost | — | — | — |
| LightGBM | — | — | — |

*(Fill in after running notebook 03)*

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

Go to [Kaggle competition page](https://www.kaggle.com/c/home-credit-default-risk/data) and download:
- `application_train.csv`
- `bureau.csv`

Place both files in `data/raw/`.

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
