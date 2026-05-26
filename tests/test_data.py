import os
import tempfile
import pandas as pd
import pytest
from credit_risk.data import create_connection, load_raw_tables


UCI_COLUMNS = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    "DEFAULT",
]


def _make_fixture_df(n: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        row = {
            "ID": i + 1,
            "LIMIT_BAL": 50000 + i * 1000,
            "SEX": 1 + (i % 2),
            "EDUCATION": 1 + (i % 4),
            "MARRIAGE": 1 + (i % 3),
            "AGE": 25 + i,
            "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": 1000, "BILL_AMT2": 1100, "BILL_AMT3": 1200,
            "BILL_AMT4": 1300, "BILL_AMT5": 1400, "BILL_AMT6": 1500,
            "PAY_AMT1": 500, "PAY_AMT2": 500, "PAY_AMT3": 500,
            "PAY_AMT4": 500, "PAY_AMT5": 500, "PAY_AMT6": 500,
            "DEFAULT": i % 2,
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=UCI_COLUMNS)


def test_create_connection_returns_connection():
    with tempfile.TemporaryDirectory() as tmp:
        conn = create_connection(os.path.join(tmp, "test.db"))
        assert conn is not None
        conn.close()


def test_load_raw_tables_creates_credit_clients_table(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    df = _make_fixture_df(5)
    df.to_csv(raw_dir / "default_credit_clients.csv", index=False)

    db_path = str(tmp_path / "test.db")
    conn = create_connection(db_path)
    load_raw_tables(conn, str(raw_dir))

    result = conn.execute("SELECT COUNT(*) FROM credit_clients").fetchone()[0]
    assert result == 5
    conn.close()


def test_load_raw_tables_is_idempotent(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    df = _make_fixture_df(3)
    df.to_csv(raw_dir / "default_credit_clients.csv", index=False)

    db_path = str(tmp_path / "test.db")
    conn = create_connection(db_path)
    load_raw_tables(conn, str(raw_dir))
    load_raw_tables(conn, str(raw_dir))  # second call — must not raise

    result = conn.execute("SELECT COUNT(*) FROM credit_clients").fetchone()[0]
    assert result == 3
    conn.close()
