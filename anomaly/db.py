import os

import numpy as np
import pandas as pd
import psycopg

PORT = int(os.environ.get("PGPORT", "15440"))
DSN = os.environ.get("DATABASE_URL", f"host=127.0.0.1 port={PORT} user=anomaly dbname=anomaly")


def connect():
    return psycopg.connect(DSN, autocommit=True)


def query_df(conn, sql, params=None):
    cur = conn.execute(sql, params)
    cols = [c.name for c in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def load_series(conn, name, df, description=""):
    if df.empty or not name.strip():
        raise ValueError("Нужны имя и хотя бы одно наблюдение")
    name = name.strip()
    df = df.copy()
    df["value"] = pd.to_numeric(df["value"])
    if np.isinf(df["value"]).any():
        raise ValueError("Бесконечные значения недопустимы")
    df["ts"] = pd.to_datetime(df["ts"])
    if df["ts"].isna().any() or df["ts"].dt.tz is not None:
        raise ValueError("Нужны даты без часового пояса")
    df["ts"] = df["ts"].dt.floor("us")
    if df["ts"].duplicated().any():
        raise ValueError("В данных есть повторяющиеся временные метки")
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = None
    df["value"] = df["value"].astype(object).where(df["value"].notna(), None)
    df["is_anomaly"] = df["is_anomaly"].astype(object).where(df["is_anomaly"].notna(), None)
    if not df["is_anomaly"].dropna().isin([0, 1]).all():
        raise ValueError("Метка должна быть 0, 1 или пустой")
    df["is_anomaly"] = [None if v is None else bool(v) for v in df["is_anomaly"]]

    with conn.transaction():
        if conn.execute("SELECT 1 FROM series WHERE name = %s", (name,)).fetchone():
            raise ValueError("Имя уже занято. Выберите другое имя ряда.")
        series_id = conn.execute(
            "INSERT INTO series (name, description) VALUES (%s, %s) RETURNING series_id",
            (name, description),
        ).fetchone()[0]
        with conn.cursor().copy(
            "COPY observation (series_id, ts, value, is_anomaly) FROM STDIN"
        ) as copy:
            for row in df[["ts", "value", "is_anomaly"]].itertuples(index=False):
                copy.write_row((series_id, row.ts.to_pydatetime(), row.value, row.is_anomaly))
    return series_id
