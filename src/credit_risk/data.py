from pathlib import Path
import duckdb


def create_connection(db_path: str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(db_path)


def load_raw_tables(conn: duckdb.DuckDBPyConnection, raw_dir: str) -> None:
    """Load the UCI Default of Credit Card Clients CSV into DuckDB."""
    raw = Path(raw_dir)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS credit_clients AS
        SELECT * FROM read_csv_auto('{raw / 'default_credit_clients.csv'}', header=true)
    """)
