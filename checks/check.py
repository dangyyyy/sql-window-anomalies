import csv
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from anomaly.db import connect, load_series

folder = Path(__file__).parent
names = ["demo", "net", "labeled", "short", "s5_clean", "s6_gaps"]
views = ["Около первого сигнала", "Только сигналы", "Весь ряд"]


def result(name, method, view, metrics, tables, chart):
    content = json.dumps([metrics, tables, chart], ensure_ascii=False)
    checksum = sha256(content.encode()).hexdigest()
    rows = len(json.loads(tables[0])["Время"])
    f1 = dict(metrics).get("F1", "—")
    return [name, method, view, str(rows), metrics[0][1], f1, checksum]


def main():
    with connect() as db:
        ids = dict(db.execute("SELECT name, series_id FROM series"))
        for name in names:
            key = "check_" + name
            if key not in ids:
                data = pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")
                ids[key] = load_series(db, key, data)

    app = AppTest.from_file("app.py", default_timeout=45).run()
    results = []
    for name in names:
        app.selectbox(key="selected_series").set_value(ids["check_" + name]).run()
        for method in ["ma", "zscore", "ewma"]:
            app.sidebar.radio[0].set_value(method).run()
            for view in views:
                app.main.radio[0].set_value(view).run()
                if app.exception:
                    raise RuntimeError((name, method, view, app.exception[0].message))
                metrics = [[m.label, m.value] for m in app.metric]
                tables = [t.value.to_json() for t in app.dataframe]
                chart = app.get("plotly_chart")[0].proto.spec
                results.append(result(name, method, view, metrics, tables, chart))

    with (folder / "before.csv").open(encoding="utf-8") as f:
        header = next(csv.reader(f))

    with (folder / "after.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(results)

    with (folder / "before.csv").open(encoding="utf-8") as f:
        expected = list(csv.reader(f))[1:]

    with (folder / "after.csv").open(encoding="utf-8") as f:
        actual = list(csv.reader(f))[1:]

    if actual != expected:
        raise SystemExit("Обнаружены изменения результатов")

    print(f"Все сценарии совпали: {len(results)}")


if __name__ == "__main__":
    main()
