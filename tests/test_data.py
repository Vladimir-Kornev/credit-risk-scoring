import os
import tempfile
import pandas as pd
import pytest
from credit_risk.data import create_connection, load_raw_tables


def test_create_connection_returns_connection():
    with tempfile.TemporaryDirectory() as tmp:
        conn = create_connection(os.path.join(tmp, "test.db"))
        assert conn is not None
        conn.close()


def test_load_raw_tables_creates_application_table(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    app_df = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3],
        "TARGET": [0, 1, 0],
        "AMT_INCOME_TOTAL": [100000.0, 200000.0, 150000.0],
        "AMT_CREDIT": [300000.0, 400000.0, 250000.0],
        "AMT_ANNUITY": [15000.0, 20000.0, 12000.0],
        "DAYS_BIRTH": [-15000, -12000, -18000],
        "DAYS_EMPLOYED": [-3000, -1000, -5000],
        "CODE_GENDER": ["M", "F", "M"],
        "NAME_EDUCATION_TYPE": ["Higher education", "Secondary", "Higher education"],
        "NAME_INCOME_TYPE": ["Working", "Commercial associate", "Working"],
    })
    bureau_df = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 2],
        "SK_ID_BUREAU": [100, 101, 102],
        "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 500.0, 0.0],
        "CREDIT_DAY_OVERDUE": [0, 30, 0],
    })

    app_df.to_csv(raw_dir / "application_train.csv", index=False)
    bureau_df.to_csv(raw_dir / "bureau.csv", index=False)

    db_path = str(tmp_path / "test.db")
    conn = create_connection(db_path)
    load_raw_tables(conn, str(raw_dir))

    result = conn.execute("SELECT COUNT(*) FROM application_train").fetchone()[0]
    assert result == 3

    result = conn.execute("SELECT COUNT(*) FROM bureau").fetchone()[0]
    assert result == 3
    conn.close()


def test_load_raw_tables_is_idempotent(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    app_df = pd.DataFrame({
        "SK_ID_CURR": [1],
        "TARGET": [0],
        "AMT_INCOME_TOTAL": [100000.0],
        "AMT_CREDIT": [300000.0],
        "AMT_ANNUITY": [15000.0],
        "DAYS_BIRTH": [-15000],
        "DAYS_EMPLOYED": [-3000],
        "CODE_GENDER": ["M"],
        "NAME_EDUCATION_TYPE": ["Higher education"],
        "NAME_INCOME_TYPE": ["Working"],
    })
    bureau_df = pd.DataFrame({
        "SK_ID_CURR": [1],
        "SK_ID_BUREAU": [100],
        "CREDIT_ACTIVE": ["Active"],
        "AMT_CREDIT_SUM_OVERDUE": [0.0],
        "CREDIT_DAY_OVERDUE": [0],
    })
    app_df.to_csv(raw_dir / "application_train.csv", index=False)
    bureau_df.to_csv(raw_dir / "bureau.csv", index=False)

    db_path = str(tmp_path / "test.db")
    conn = create_connection(db_path)
    load_raw_tables(conn, str(raw_dir))
    load_raw_tables(conn, str(raw_dir))  # second call — must not raise

    result = conn.execute("SELECT COUNT(*) FROM application_train").fetchone()[0]
    assert result == 1
    conn.close()
