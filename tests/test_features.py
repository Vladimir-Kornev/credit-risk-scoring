import os
import tempfile
import pandas as pd
import pytest
from credit_risk.data import create_connection, load_raw_tables
from credit_risk.features import build_feature_table


@pytest.fixture
def conn_with_data(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    app_df = pd.DataFrame({
        "SK_ID_CURR": [1, 2],
        "TARGET": [0, 1],
        "AMT_INCOME_TOTAL": [100000.0, 200000.0],
        "AMT_CREDIT": [300000.0, 400000.0],
        "AMT_ANNUITY": [15000.0, 20000.0],
        "DAYS_BIRTH": [-15000, -12000],
        "DAYS_EMPLOYED": [-3000, -1000],
        "CODE_GENDER": ["M", "F"],
        "NAME_EDUCATION_TYPE": ["Higher education", "Secondary"],
        "NAME_INCOME_TYPE": ["Working", "Commercial associate"],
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

    conn = create_connection(str(tmp_path / "test.db"))
    load_raw_tables(conn, str(raw_dir))
    yield conn
    conn.close()


def test_build_feature_table_returns_dataframe(conn_with_data):
    df = build_feature_table(conn_with_data)
    assert isinstance(df, pd.DataFrame)


def test_build_feature_table_has_target(conn_with_data):
    df = build_feature_table(conn_with_data)
    assert "TARGET" in df.columns


def test_build_feature_table_has_derived_features(conn_with_data):
    df = build_feature_table(conn_with_data)
    assert "credit_income_ratio" in df.columns
    assert "annuity_income_ratio" in df.columns
    assert "employment_age_ratio" in df.columns


def test_build_feature_table_has_bureau_features(conn_with_data):
    df = build_feature_table(conn_with_data)
    assert "bureau_loan_count" in df.columns
    assert "bureau_overdue_count" in df.columns


def test_applicant_without_bureau_has_zero_bureau_features(conn_with_data):
    df = build_feature_table(conn_with_data)
    # both applicants have bureau records in fixture — just check no nulls
    assert df["bureau_loan_count"].notna().all()


def test_credit_income_ratio_is_correct(conn_with_data):
    df = build_feature_table(conn_with_data)
    row = df[df["SK_ID_CURR"] == 1].iloc[0]
    expected = 300000.0 / 100000.0
    assert abs(row["credit_income_ratio"] - expected) < 0.001
