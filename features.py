import sqlite3

import pandas as pd


SNAPSHOT_DATE = "2026-03-31"
WINDOW_START = "2025-10-01"
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]


def build_feature_table(
    connection: sqlite3.Connection, subscriber_id: str | None = None
) -> pd.DataFrame:
    """Build subscriber feature rows and six-month recharge features from SQLite."""
    subscriber_filter = "WHERE s.subscriber_id = ?" if subscriber_id else ""
    parameters = [WINDOW_START, SNAPSHOT_DATE, WINDOW_START, SNAPSHOT_DATE,
                  SNAPSHOT_DATE, SNAPSHOT_DATE]
    if subscriber_id:
        parameters.append(subscriber_id)

    query = f"""
        SELECT
            s.*,
            COALESCE(SUM(CASE
                WHEN r.status = 'success'
                    AND DATE(r.recharge_date) >= ?
                    AND DATE(r.recharge_date) <= ?
                THEN 1 ELSE 0
            END), 0) AS n_success_6m,
            COALESCE(SUM(CASE
                WHEN r.status = 'failed'
                    AND DATE(r.recharge_date) >= ?
                    AND DATE(r.recharge_date) <= ?
                THEN 1 ELSE 0
            END), 0) AS n_failed_6m,
            CAST(
                julianday(?) - julianday(MAX(CASE
                    WHEN r.status = 'success'
                        AND r.recharge_date <= ?
                    THEN r.recharge_date
                END))
                AS INTEGER
            ) AS recency_days
        FROM subscribers AS s
        LEFT JOIN recharges AS r
            ON r.subscriber_id = s.subscriber_id
        {subscriber_filter}
        GROUP BY s.rowid
        ORDER BY s.rowid
    """
    return pd.read_sql_query(query, connection, params=parameters)
