from hashlib import sha256
import json
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from anomaly.csv_input import map_uploaded_series, read_uploaded_csv
from anomaly.db import connect, load_series, query_df
from anomaly.methods import DEFAULT_ALPHA, DEFAULT_THRESHOLDS, DEFAULT_WINDOW, METHODS

st.set_page_config(page_title="Аномалии во временных рядах", layout="wide")

if "conn" not in st.session_state or st.session_state.conn.closed:
    st.session_state.conn = connect()
conn = st.session_state.conn

st.sidebar.header("Данные")

with st.sidebar.expander("Загрузить свой ряд (CSV)"):
    up_name = st.text_input("Название ряда")
    up_file = st.file_uploader("CSV-файл", type="csv")
    if up_file is not None:
        content = up_file.getvalue()
        try:
            uploaded = read_uploaded_csv(content)
        except ValueError as error:
            st.error(str(error))
        else:
            columns = list(uploaded.columns)
            file_key = sha256(content).hexdigest()
            time_col = st.selectbox("Столбец времени", columns,
                                    index=columns.index("ts") if "ts" in columns else None,
                                    key=f"time_{file_key}")
            value_col = st.selectbox("Столбец значения", columns,
                                     index=columns.index("value") if "value" in columns else None,
                                     key=f"value_{file_key}")
            label_col = st.selectbox("Столбец разметки (необязательно)", [None] + columns,
                                     index=columns.index("is_anomaly") + 1 if "is_anomaly" in columns else 0,
                                     format_func=lambda column: "Без разметки" if column is None else column,
                                     key=f"label_{file_key}")
            formats = {"date": "Дата и время", "s": "Unix (секунды)", "ms": "Unix (миллисекунды)"}
            time_format = st.selectbox("Формат времени", list(formats), format_func=formats.get,
                                       key=f"format_{file_key}")
            dayfirst = st.checkbox("День перед месяцем в датах", key=f"day_{file_key}",
                                   disabled=time_format != "date")
            decimal = st.selectbox("Десятичный разделитель", [".", ","], key=f"decimal_{file_key}")
            if st.button("Загрузить", disabled=not (up_name.strip() and time_col and value_col)):
                try:
                    frame = map_uploaded_series(uploaded, time_col, value_col, label_col,
                                                dayfirst=dayfirst, decimal=decimal, time_format=time_format)
                    imported_id = load_series(conn, up_name, frame, f"{up_file.name} / {value_col}")
                except (ValueError, KeyError) as error:
                    st.error(str(error))
                else:
                    st.session_state["selected_series"] = imported_id
                    st.success(f"Загружено точек: {len(frame)}")

series = query_df(conn, """
    SELECT s.series_id, s.name, s.description,
           COUNT(*) AS points
    FROM series s JOIN observation o USING (series_id)
    GROUP BY s.series_id ORDER BY s.series_id
""")
if series.empty:
    st.info("В базе нет рядов. Запустите generate_data.py или загрузите CSV.")
    st.stop()

series = series.set_index("series_id")
series_id = st.sidebar.selectbox(
    "Временной ряд", list(series.index),
    format_func=lambda sid: f"{series.at[sid, 'name']} ({series.at[sid, 'points']} точек)",
    key="selected_series")
row = series.loc[series_id]
st.sidebar.caption(row.description or "")

st.sidebar.header("Метод")
method = st.sidebar.radio("Метод обнаружения", list(METHODS), format_func=METHODS.get)

w, alpha = DEFAULT_WINDOW, DEFAULT_ALPHA
if method in ("ma", "zscore"):
    minimum = 1 if method == "ma" else 2
    window_key = f"window_{method}"
    if window_key not in st.session_state:
        st.session_state[window_key] = max(minimum, st.session_state.get("last_window", DEFAULT_WINDOW))
    w = st.sidebar.number_input("Размер окна w", min_value=minimum, key=window_key)
    st.session_state["last_window"] = w
if method == "ewma":
    alpha = st.sidebar.slider("Коэффициент сглаживания α", 0.01, 1.0, DEFAULT_ALPHA, 0.01)
threshold_label = {
    "ma": "Порог δ (в единицах показателя)",
    "zscore": "Порог k (в стандартных отклонениях)",
    "ewma": "Порог h (в единицах показателя)",
}
threshold = st.sidebar.number_input(
    threshold_label[method], min_value=0.0, value=DEFAULT_THRESHOLDS[method],
    step=0.1, format="%.8g", key=f"threshold_{method}")

save = st.sidebar.button("Сохранить результат в БД")

st.title("Аномалии во временном ряду")
st.write(f"**Ряд:** {row['name']}  ·  **Метод:** {METHODS[method]}")

sql = "SELECT * FROM detect(%s, %s, %s, %s, %s)"
metrics_sql = "SELECT * FROM detection_metrics(%s, %s, %s, %s, %s)"
params = (series_id, method, w, threshold, alpha)
t0 = time.perf_counter()
res = query_df(conn, sql, params)
elapsed_ms = (time.perf_counter() - t0) * 1000

flagged = res[res.is_anomaly.eq(True)]

has_truth = res.true_anomaly.notna().any()
evaluated_with_truth = (res.true_anomaly.notna() & res.is_anomaly.notna()).any()
c = st.columns(4)
c[0].metric("Отмечено точек", len(flagged))

if evaluated_with_truth:
    m = query_df(conn, metrics_sql, params).iloc[0]
    c[1].metric("TP (верно найдено)", int(m.tp))
    c[2].metric("FP (ложные тревоги)", int(m.fp))
    c[3].metric("FN (пропущено)", int(m.fn))
    c = st.columns(4)
    for column, label, value in zip(c, ("Precision", "Recall", "F1"), (m.precision, m.recall, m.f1)):
        column.metric(label, "—" if value is None or pd.isna(value) else f"{float(value):.3f}".replace(".", ","))
elif has_truth:
    st.info("У текущего метода нет точек, для которых одновременно известны метка и решение.")
else:
    st.info("Эталонных меток в ряду нет. Показаны сигналы. Для расчёта Precision, Recall и F1 нужна разметка.")
st.caption(f"Получение данных: {elapsed_ms:.0f} мс. "
           f"Не оценено точек (прогрев, пропуски): {int(res.is_anomaly.isna().sum())}.")

fig = go.Figure()
fig.add_trace(go.Scatter(x=res.ts, y=res.value, mode="lines", name="Значение",
                         line=dict(color="#4C78A8", width=1)))
fig.add_trace(go.Scatter(x=res.ts, y=res.baseline, mode="lines", name="Ожидаемый уровень",
                         line=dict(color="#F58518", width=1, dash="dot")))
true_pts = res[res.true_anomaly.eq(True)]
if len(true_pts):
    fig.add_trace(go.Scatter(x=true_pts.ts, y=true_pts.value, mode="markers",
                             name="Эталонная аномалия",
                             marker=dict(size=12, color="rgba(0,0,0,0)",
                                         line=dict(color="#54A24B", width=2))))
fig.add_trace(go.Scatter(x=flagged.ts, y=flagged.value, mode="markers", name="Найдено методом",
                         marker=dict(size=6, color="#E45756")))
fig.update_layout(height=390, margin=dict(l=10, r=10, t=30, b=10),
                  legend=dict(orientation="h", y=1.08), separators=", ",
                  xaxis=dict(hoverformat="%d.%m.%Y %H:%M:%S", tickformatstops=[
                      dict(dtickrange=[None, 86_400_000], value="%d.%m %H:%M"),
                      dict(dtickrange=[86_400_000, None], value="%d.%m.%Y"),
                  ]))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Промежуточные расчёты SQL")
if method == "zscore":
    baseline_label, score_label = "Среднее окна", "z-score"
    st.caption("z-score = (значение − среднее окна) / стандартное отклонение. "
               f"Сигнал при |z| > {threshold:g}. При нулевом разбросе проверяется изменение значения.")
elif method == "ma":
    baseline_label, score_label = "Среднее окна", "Отклонение"
    st.caption(f"Сигнал, если |значение − среднее окна| > {threshold:g}. "
               "Рамка содержит предыдущие непустые измерения.")
else:
    baseline_label, score_label = "Предыдущий EWMA", "Отклонение"
    st.caption(f"Сигнал, если |значение − предыдущий EWMA| > {threshold:g}. "
               f"После проверки состояние обновляется с весом α = {alpha:g}.")

view = st.radio("Строки для просмотра",
                ["Около первого сигнала", "Весь ряд", "Только сигналы"], horizontal=True)
if view == "Около первого сигнала":
    if flagged.empty:
        assessed = res.index[res.is_anomaly.notna()]
        first = assessed[0] if len(assessed) else 0
        st.caption("Сигналов нет. Показано начало оценённого участка." if len(assessed)
                   else "Пока нет оценённых измерений. Показано начало ряда.")
        sample = res.iloc[first:first + 10]
    else:
        first = flagged.index[0]
        sample = res.iloc[max(0, first - 3):first + 4]
elif view == "Только сигналы":
    sample = flagged
else:
    sample = res


def calculation_table(rows):
    labels = {True: "Да", False: "Нет"}
    table = pd.DataFrame({
        "Время": rows.ts,
        "Значение": rows.value,
        baseline_label: rows.baseline,
        score_label: rows.score,
        "Аномалия": rows.is_anomaly.map(labels).fillna("Нет оценки"),
    })
    if has_truth:
        table["По разметке"] = rows.true_anomaly.map(labels).fillna("—")
    return table


number_columns = {name: st.column_config.NumberColumn(format="%.4f")
                  for name in ("Значение", baseline_label, score_label)}
st.dataframe(calculation_table(sample), use_container_width=True, hide_index=True,
             column_config=number_columns)

signatures = {
    "ma": "detect_ma(integer,integer,double precision)",
    "zscore": "detect_zscore(integer,integer,double precision)",
    "ewma": "detect_ewma(integer,double precision,double precision,integer)",
}
definition = conn.execute(
    "SELECT prosrc FROM pg_proc WHERE oid = to_regprocedure(%s)", (signatures[method],)
).fetchone()[0]
with st.expander("SQL-код выбранного метода"):
    if method == "ewma":
        st.caption(f"Параметры p_series = {series_id}, p_alpha = {alpha:g}, p_h = {threshold:g}, p_warmup = 20.")
    else:
        threshold_name = "p_delta" if method == "ma" else "p_k"
        st.caption(f"Параметры p_series = {series_id}, p_w = {w}, {threshold_name} = {threshold:g}.")
    st.code(definition.strip(), language="sql")

st.subheader("Обнаруженные аномалии")
st.caption("Интерфейс рассчитывает показатели по всему выбранному ряду.")
st.dataframe(calculation_table(flagged), use_container_width=True, hide_index=True,
             height=250, column_config=number_columns)
download_columns = ["ts", "value", "baseline", "score", "is_anomaly"]
st.download_button(
    "Скачать все решения (CSV)", res[download_columns].to_csv(index=False),
    file_name="predictions.csv", mime="text/csv")
st.subheader("Выполненные запросы")
st.code(f"SELECT * FROM detect({series_id}, '{method}', {w}, {threshold}, {alpha});\n"
        f"SELECT * FROM detection_metrics({series_id}, '{method}', {w}, {threshold}, {alpha});",
        language="sql")

if save:
    p = {"w": w, "threshold": threshold} if method != "ewma" else {"alpha": alpha, "threshold": threshold}
    with conn.transaction():
        run_id = conn.execute(
            "INSERT INTO detection_run (series_id, method, params, duration_ms) "
            "VALUES (%s, %s, %s, %s) RETURNING run_id",
            (series_id, method, json.dumps(p), round(elapsed_ms, 1))).fetchone()[0]
        conn.execute(
            "INSERT INTO detection_result (run_id, ts, baseline, score, is_anomaly) "
            "SELECT %s, ts, baseline, score, is_anomaly FROM detect(%s, %s, %s, %s, %s)",
            (run_id, *params))
    st.success(f"Результат сохранён: run_id = {run_id}")

st.subheader("Сравнение методов на этом ряду")
st.caption("Для сравнения можно задать отдельные параметры. Разметка используется при оценке качества.")
cc = st.columns(5)
cw = cc[0].number_input("w", min_value=2, value=DEFAULT_WINDOW)
cd = cc[1].number_input("δ (MA)", min_value=0.0, value=DEFAULT_THRESHOLDS["ma"], format="%.8g")
ck = cc[2].number_input("k (z-score)", min_value=0.0, value=DEFAULT_THRESHOLDS["zscore"], format="%.8g")
ca = cc[3].number_input("α (EWMA)", min_value=0.01, max_value=1.0, value=DEFAULT_ALPHA)
ch = cc[4].number_input("h (EWMA)", min_value=0.0, value=DEFAULT_THRESHOLDS["ewma"], format="%.8g")
records = []
for cmp_method, cmp_threshold in (("ma", cd), ("zscore", ck), ("ewma", ch)):
    cmp_params = (series_id, cmp_method, cw, cmp_threshold, ca)
    counts = query_df(
        conn,
        """SELECT COUNT(*) FILTER (WHERE is_anomaly) AS signals,
                  COUNT(*) FILTER (WHERE is_anomaly IS NOT NULL) AS assessed,
                  COUNT(*) FILTER (WHERE is_anomaly IS NOT NULL AND true_anomaly IS NOT NULL) AS comparable
           FROM detect(%s, %s, %s, %s, %s)""", cmp_params).iloc[0]
    record = {"Метод": METHODS[cmp_method], "Сигналы": counts.signals, "Оценено": counts.assessed}
    if counts.comparable:
        record.update(query_df(conn, metrics_sql, cmp_params).iloc[0])
    elif has_truth:
        record.update(tp=None, fp=None, fn=None, tn=None, precision=None, recall=None, f1=None)
    records.append(record)
st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
