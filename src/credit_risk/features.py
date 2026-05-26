import pandas as pd
import duckdb


def build_feature_table(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    sql = """
    SELECT
        ID,
        "DEFAULT" AS TARGET,
        LIMIT_BAL,
        SEX,
        EDUCATION,
        MARRIAGE,
        AGE,

        -- Payment status aggregates across 6 months (higher = more delayed)
        (PAY_0 + PAY_2 + PAY_3 + PAY_4 + PAY_5 + PAY_6) / 6.0  AS pay_status_mean,
        GREATEST(PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6)      AS pay_status_max,
        (CASE WHEN PAY_0 > 0 THEN 1 ELSE 0 END +
         CASE WHEN PAY_2 > 0 THEN 1 ELSE 0 END +
         CASE WHEN PAY_3 > 0 THEN 1 ELSE 0 END +
         CASE WHEN PAY_4 > 0 THEN 1 ELSE 0 END +
         CASE WHEN PAY_5 > 0 THEN 1 ELSE 0 END +
         CASE WHEN PAY_6 > 0 THEN 1 ELSE 0 END)                 AS pay_delay_count,

        -- Bill aggregates
        (BILL_AMT1 + BILL_AMT2 + BILL_AMT3 + BILL_AMT4 + BILL_AMT5 + BILL_AMT6) / 6.0  AS bill_mean,
        GREATEST(BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6)      AS bill_max,

        -- Payment-amount aggregates
        (PAY_AMT1 + PAY_AMT2 + PAY_AMT3 + PAY_AMT4 + PAY_AMT5 + PAY_AMT6) / 6.0  AS pay_amt_mean,

        -- Derived ratios
        BILL_AMT1 / NULLIF(LIMIT_BAL, 0)                                       AS utilization_ratio,
        (PAY_AMT1 + PAY_AMT2 + PAY_AMT3 + PAY_AMT4 + PAY_AMT5 + PAY_AMT6) /
            NULLIF(BILL_AMT1 + BILL_AMT2 + BILL_AMT3 + BILL_AMT4 + BILL_AMT5 + BILL_AMT6, 0)
            AS payment_to_bill_ratio,

        -- Raw recent month features
        PAY_0,
        BILL_AMT1,
        PAY_AMT1
    FROM credit_clients
    """
    return conn.execute(sql).df()
