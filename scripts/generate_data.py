from pathlib import Path
import numpy as np
import pandas as pd

from anomaly.db import connect, load_series

N = 4000
N_ANOMALIES = 40
SEED = 42


def base_index():
    return pd.date_range("2026-01-01", periods=N, freq="h")


def add_point_anomalies(values, rng, n=N_ANOMALIES, lo=8.0, hi=16.0, start=100):
    labels = np.zeros(len(values), dtype=int)
    positions = []
    while len(positions) < n:
        p = int(rng.integers(start, len(values)))
        if all(abs(p - q) >= 10 for q in positions) and not np.isnan(values[p]):
            positions.append(p)
    for p in positions:
        values[p] += rng.uniform(lo, hi) * rng.choice([-1, 1])
        labels[p] = 1
    return values, labels


def make_series():
    rng = np.random.default_rng(SEED)
    t = np.arange(N)
    out = {}

    v = 50 + rng.normal(0, 2, N)
    out["s1_stationary"] = ("Стационарный ряд, шум σ=2", *add_point_anomalies(v, rng))

    v = 50 + 0.01 * t + rng.normal(0, 2, N)
    out["s2_trend"] = ("Линейный тренд +0,01/ч, шум σ=2", *add_point_anomalies(v, rng))

    v = 50 + 10 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, N)
    out["s3_seasonal"] = ("Суточная сезонность (амплитуда 10), шум σ=2", *add_point_anomalies(v, rng))

    v = 50 + rng.normal(0, 4, N)
    out["s4_noisy"] = ("Стационарный ряд, шум σ=4", *add_point_anomalies(v, rng))

    v = 50 + rng.normal(0, 2, N)
    out["s5_clean"] = ("Стационарный ряд без аномалий, шум σ=2", v, np.zeros(N, dtype=int))

    v = 50 + rng.normal(0, 2, N)
    v[2400:2440] = 50.0
    gaps = rng.choice(np.arange(50, N), size=int(0.03 * N), replace=False)
    gaps = gaps[(gaps < 2400) | (gaps >= 2440)]
    v[gaps] = np.nan
    v, labels = add_point_anomalies(v, rng)
    out["s6_gaps"] = ("Пропуски 3 % и участок постоянных показаний, шум σ=2", v, labels)

    frames = {}
    for name, (descr, values, labels) in out.items():
        df = pd.DataFrame({"ts": base_index(), "value": values, "is_anomaly": labels})
        frames[name] = (descr, df)
    return frames


def main():
    Path("data").mkdir(exist_ok=True)
    frames = make_series()
    with connect() as conn:
        for name, (descr, df) in frames.items():
            df.to_csv(f"data/{name}.csv", index=False)
            old = conn.execute("SELECT series_id FROM series WHERE name=%s", (name,)).fetchone()
            if old:
                rows = conn.execute("SELECT ts,value,is_anomaly FROM observation WHERE series_id=%s ORDER BY ts", old).fetchall()
                expected = [(t, None if pd.isna(v) else v, bool(a)) for t,v,a in df.itertuples(index=False)]
                if rows != expected:
                    raise ValueError(f"{name}: в БД другие данные, используйте отдельную базу")
                sid = old[0]
            else:
                sid = load_series(conn, name, df, descr)
            print(f"{name}: series_id={sid}, точек={len(df)}, аномалий={int(df.is_anomaly.sum())}, "
                  f"пропусков={int(df.value.isna().sum())}")


if __name__ == "__main__":
    main()
