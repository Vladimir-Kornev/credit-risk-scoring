import pandas as pd
import duckdb


def build_feature_table(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    sql = """
    WITH bureau_agg AS (
        SELECT
            SK_ID_CURR,
            COUNT(*)                                                      AS bureau_loan_count,
            SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END)   AS bureau_active_loans,
            SUM(CASE WHEN CREDIT_ACTIVE = 'Closed' THEN 1 ELSE 0 END)   AS bureau_closed_loans,
            AVG(AMT_CREDIT_SUM_OVERDUE)                                   AS bureau_avg_overdue,
            SUM(CASE WHEN CREDIT_DAY_OVERDUE > 0 THEN 1 ELSE 0 END)     AS bureau_overdue_count
        FROM bureau
        GROUP BY SK_ID_CURR
    )
    SELECT
        a.SK_ID_CURR,
        a.TARGET,
        a.AMT_INCOME_TOTAL,
        a.AMT_CREDIT,
        a.AMT_ANNUITY,
        a.DAYS_BIRTH,
        a.DAYS_EMPLOYED,
        a.CODE_GENDER,
        a.NAME_EDUCATION_TYPE,
        a.NAME_INCOME_TYPE,

        -- derived features
        a.AMT_CREDIT    / NULLIF(a.AMT_INCOME_TOTAL, 0)              AS credit_income_ratio,
        a.AMT_ANNUITY   / NULLIF(a.AMT_INCOME_TOTAL, 0)              AS annuity_income_ratio,
        ABS(a.DAYS_EMPLOYED) / NULLIF(ABS(a.DAYS_BIRTH), 0)         AS employment_age_ratio,

        -- bureau aggregates (0 for applicants with no bureau history)
        COALESCE(b.bureau_loan_count,    0)  AS bureau_loan_count,
        COALESCE(b.bureau_active_loans,  0)  AS bureau_active_loans,
        COALESCE(b.bureau_closed_loans,  0)  AS bureau_closed_loans,
        COALESCE(b.bureau_avg_overdue,   0)  AS bureau_avg_overdue,
        COALESCE(b.bureau_overdue_count, 0)  AS bureau_overdue_count

    FROM application_train a
    LEFT JOIN bureau_agg b ON a.SK_ID_CURR = b.SK_ID_CURR
    """
    return conn.execute(sql).df()
