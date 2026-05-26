from pathlib import Path
import duckdb


def create_connection(db_path: str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(db_path)


def load_raw_tables(conn: duckdb.DuckDBPyConnection, raw_dir: str) -> None:
    raw = Path(raw_dir)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS application_train AS
        SELECT * FROM read_csv_auto('{raw / 'application_train.csv'}', header=true)
    """)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS bureau AS
        SELECT * FROM read_csv_auto('{raw / 'bureau.csv'}', header=true)
    """)
