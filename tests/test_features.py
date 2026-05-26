import os
import tempfile
import pandas as pd
import pytest
from credit_risk.data import create_connection, load_raw_tables
from credit_risk.features import build_feature_table


UCI_COLUMNS = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    "DEFAULT",
]


def _basic_rows():
    # Two customers: customer 1 has 0 delays, customer 2 has 3 delays.
    return [
        {
            "ID": 1, "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 30,
            "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": 1000, "BILL_AMT2": 1100, "BILL_AMT3": 1200,
            "BILL_AMT4": 1300, "BILL_AMT5": 1400, "BILL_AMT6": 1500,
            "PAY_AMT1": 500, "PAY_AMT2": 500, "PAY_AMT3": 500,
            "PAY_AMT4": 500, "PAY_AMT5": 500, "PAY_AMT6": 500,
            "DEFAULT": 0,
        },
        {
            "ID": 2, "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 2, "AGE": 45,
            # 3 months with delays (>0), 3 without
            "PAY_0": 2, "PAY_2": 3, "PAY_3": 1, "PAY_4": 0, "PAY_5": -1, "PAY_6": 0,
            "BILL_AMT1": 5000, "BILL_AMT2": 5100, "BILL_AMT3": 5200,
            "BILL_AMT4": 5300, "BILL_AMT5": 5400, "BILL_AMT6": 5500,
            "PAY_AMT1": 100, "PAY_AMT2": 100, "PAY_AMT3": 100,
            "PAY_AMT4": 100, "PAY_AMT5": 100, "PAY_AMT6": 100,
            "DEFAULT": 1,
        },
    ]


@pytest.fixture
def conn_with_data(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    df = pd.DataFrame(_basic_rows(), columns=UCI_COLUMNS)
    df.to_csv(raw_dir / "default_credit_clients.csv", index=False)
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


def test_build_feature_table_has_pay_aggregates(conn_with_data):
    df = build_feature_table(conn_with_data)
    for col in ("pay_status_mean", "pay_status_max", "pay_delay_count"):
        assert col in df.columns


def test_build_feature_table_has_bill_aggregates(conn_with_data):
    df = build_feature_table(conn_with_data)
    for col in ("bill_mean", "bill_max"):
        assert col in df.columns


def test_build_feature_table_has_derived_ratios(conn_with_data):
    df = build_feature_table(conn_with_data)
    for col in ("utilization_ratio", "payment_to_bill_ratio"):
        assert col in df.columns


def test_pay_delay_count_is_correct(conn_with_data):
    df = build_feature_table(conn_with_data)
    row = df[df["ID"] == 2].iloc[0]
    assert int(row["pay_delay_count"]) == 3
