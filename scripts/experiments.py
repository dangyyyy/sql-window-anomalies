from pathlib import Path
import statistics
import time
from itertools import product

import numpy as np
import pandas as pd

from anomaly.db import connect, load_series, query_df
from anomaly.methods import METHODS

GRID = {
    "ma":     [dict(w=w, threshold=d, alpha=0.3) for w, d in product([10, 20, 50, 100], [4, 5, 6, 7, 8, 10, 12])],
    "zscore": [dict(w=w, threshold=k, alpha=0.3) for w, k in product([10, 20, 50, 100], [2, 2.5, 3, 3.5, 4, 5])],
    "ewma":   [dict(w=0, threshold=h, alpha=a) for a, h in product([0.05, 0.1, 0.2, 0.3, 0.5], [4, 5, 6, 7, 8, 10, 12])],
}
SERIES = ["s1_stationary", "s2_trend", "s3_seasonal", "s4_noisy", "s6_gaps"]

Path("results").mkdir(exist_ok=True)
conn = connect()


def metrics(sid, method, p, t_from=None, t_to=None):
    params = (sid, method, p["w"], p["threshold"], p["alpha"], t_from, t_to)
    sql = "SELECT * FROM detection_metrics(%s,%s,%s,%s,%s,%s,%s)"
    return query_df(conn, sql, params).iloc[0].to_dict()


def params_str(method, p):
    if method == "ewma":
        return f"α={p['alpha']}, h={p['threshold']}"
    sym = "δ" if method == "ma" else "k"
    return f"w={p['w']}, {sym}={p['threshold']}"


ids = dict(conn.execute("SELECT name, series_id FROM series"))
mids = {}
for name in SERIES + ["s5_clean"]:
    sid = ids[name]
    n = conn.execute("SELECT count(*) FROM observation WHERE series_id=%s", (sid,)).fetchone()[0]
    mids[name] = conn.execute("SELECT ts FROM observation WHERE series_id=%s ORDER BY ts OFFSET %s LIMIT 1",
                              (sid, n // 2)).fetchone()[0]


def tune(name, method):
    sid, mid = ids[name], mids[name]
    best, best_m = None, None
    for p in GRID[method]:
        m = metrics(sid, method, p, None, mid)
        f1 = float(m["f1"]) if m["f1"] is not None else -1
        key = (f1, float(m["precision"] or 0))
        if best is None or key > best_m:
            best, best_m = p, key
    return best


rows, best_params = [], {}
for name in SERIES:
    for method in GRID:
        p = tune(name, method)
        best_params[(name, method)] = p
        m = metrics(ids[name], method, p, mids[name], None)
        rows.append({"Ряд": name, "Метод": METHODS[method], "Параметры": params_str(method, p), **m})
tuned = pd.DataFrame(rows)
tuned.to_csv("results/exp1_tuned.csv", index=False)
print("\n=== Эксперимент 1: параметры подобраны на 1-й половине, оценка на 2-й ===")
print(tuned.to_string(index=False))

rows = []
for name in SERIES[1:] + ["s5_clean"]:
    for method in GRID:
        p = best_params[("s1_stationary", method)]
        m = metrics(ids[name], method, p, mids[name], None)
        rows.append({"Ряд": name, "Метод": METHODS[method], "Параметры (с s1)": params_str(method, p), **m})
transfer = pd.DataFrame(rows)
transfer.to_csv("results/exp2_transfer.csv", index=False)
print("\n=== Эксперимент 2: параметры с s1_stationary без перенастройки (тестовая половина) ===")
print(transfer.to_string(index=False))

sid, mid = ids["s1_stationary"], mids["s1_stationary"]
sens = []
for k in [1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6]:
    sens.append({"param": "k", "value": k, **metrics(sid, "zscore", dict(w=20, threshold=k, alpha=0.3), mid)})
for w in [5, 10, 20, 50, 100, 200]:
    sens.append({"param": "w", "value": w, **metrics(sid, "zscore", dict(w=w, threshold=3, alpha=0.3), mid)})
for d in [3, 4, 5, 6, 7, 8, 10, 12, 15]:
    sens.append({"param": "delta", "value": d, **metrics(sid, "ma", dict(w=20, threshold=d, alpha=0.3), mid)})
for a in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
    sens.append({"param": "alpha", "value": a, **metrics(sid, "ewma", dict(w=0, threshold=7, alpha=a), mid)})
sens = pd.DataFrame(sens)
for c in ["precision", "recall", "f1"]:
    sens[c] = sens[c].astype(float)
sens.to_csv("results/exp3_sensitivity.csv", index=False)
print("\n=== Эксперимент 3: влияние параметров (s1, тестовая половина) ===")
print(sens.to_string(index=False))


conn.execute("BEGIN")
rng = np.random.default_rng(7)
sizes = [1_000, 10_000, 100_000]
perf_ids = {}
for n in sizes:
    v = 50 + rng.normal(0, 2, n)
    lab = np.zeros(n, dtype=int)
    pos = rng.choice(np.arange(100, n), size=n // 100, replace=False)
    v[pos] += rng.uniform(8, 16, len(pos)) * rng.choice([-1, 1], len(pos))
    lab[pos] = 1
    df = pd.DataFrame({"ts": pd.date_range("2020-01-01", periods=n, freq="min"), "value": v, "is_anomaly": lab})
    perf_ids[n] = load_series(conn, f"perf_{n}", df, "Служебный ряд для замера времени")
conn.execute("ANALYZE observation")

perf = []
calls = {
    "ma": "SELECT count(*) FILTER (WHERE is_anomaly) FROM detect_ma(%s, 20, 6)",
    "zscore": "SELECT count(*) FILTER (WHERE is_anomaly) FROM detect_zscore(%s, 20, 3)",
    "ewma": "SELECT count(*) FILTER (WHERE is_anomaly) FROM detect_ewma(%s, 0.2, 7)",
}
for n in sizes:
    sid = perf_ids[n]
    for method, sql in calls.items():
        conn.execute(sql, (sid,))
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            conn.execute(sql, (sid,)).fetchone()
            times.append((time.perf_counter() - t0) * 1000)
        perf.append({"n": n, "Метод": METHODS[method], "median_ms": round(statistics.median(times), 1),
                     "min_ms": round(min(times), 1), "max_ms": round(max(times), 1)})
perf = pd.DataFrame(perf)
perf.to_csv("results/exp4_perf.csv", index=False)
print("\n=== Эксперимент 4: время выполнения, мс (медиана из 5 запусков) ===")
print(perf.to_string(index=False))

plan = conn.execute("""EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF)
    SELECT o.ts, AVG(o.value) OVER w, STDDEV_SAMP(o.value) OVER w
    FROM observation o WHERE o.series_id = %s AND o.value IS NOT NULL
    WINDOW w AS (ORDER BY o.ts ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING)""",
                    (perf_ids[100_000],)).fetchall()
plan_txt = "\n".join(r[0] for r in plan)
print("\n=== План выполнения (100 000 строк) ===\n" + plan_txt)

conn.execute("ROLLBACK")
