import csv
from io import StringIO

import pandas as pd


def read_uploaded_csv(content):
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("cp1251")
        except UnicodeDecodeError as error:
            raise ValueError("Сохрани CSV в UTF-8 или Windows-1251.") from error

    delimiters = [",", ";", "\t"]
    try:
        guess = csv.Sniffer().sniff(text[:4096], delimiters="".join(delimiters)).delimiter
    except csv.Error:
        pass
    else:
        delimiters.remove(guess)
        delimiters.insert(0, guess)

    parse_error = None
    for delimiter in delimiters:
        reader = csv.reader(StringIO(text, newline=""), delimiter=delimiter, strict=True)
        try:
            header = next((row for row in reader if row), [])
        except csv.Error:
            continue
        if len(header) < 2:
            continue
        try:
            rows = []
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"В строке {reader.line_num} число полей отличается от заголовка.")
                rows.append(row)
        except csv.Error:
            parse_error = parse_error or ValueError(f"Проверь кавычки в строке {reader.line_num}.")
            continue
        except ValueError as error:
            parse_error = parse_error or error
            continue
        if not rows:
            raise ValueError("В CSV есть заголовок, но нет измерений.")
        columns = [name.strip() or f"Столбец {i}" for i, name in enumerate(header, start=1)]
        if len(set(columns)) != len(columns):
            raise ValueError("В CSV есть столбцы с одинаковыми названиями.")
        return pd.DataFrame(rows, columns=columns)

    if parse_error is not None:
        raise parse_error
    raise ValueError("Нужен CSV с заголовком и хотя бы двумя колонками. Разделитель — запятая, точка с запятой или табуляция.")


def map_uploaded_series(frame, time_column, value_column, label_column=None, *, dayfirst=False, decimal=".", time_format="date"):
    mapping = [time_column, value_column]
    if label_column is not None:
        mapping.append(label_column)
    if len(set(mapping)) != len(mapping):
        raise ValueError("Выбери разные столбцы для времени, значения и разметки.")

    timestamps = frame[time_column].str.strip()
    if time_format == "date":
        times = pd.to_datetime(timestamps, format="mixed", dayfirst=dayfirst, errors="coerce", utc=True)
    else:
        times = pd.to_datetime(pd.to_numeric(timestamps, errors="coerce"),
                               unit=time_format, errors="coerce", utc=True)
    if dayfirst and time_format == "date":
        iso = timestamps.str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])")
        times.loc[iso] = pd.to_datetime(timestamps.loc[iso], format="ISO8601", errors="coerce", utc=True)
    if times.isna().any():
        first = timestamps[times.isna()].iloc[0]
        raise ValueError(f"В столбце времени пустая или неверная дата: {first!r}.")
    times = times.dt.tz_convert(None)

    values = frame[value_column].str.strip()
    if decimal == ",":
        values = values.str.replace(",", ".", regex=False)
    values = values.mask(values.str.lower().isin(["", "na", "nan", "null"]))
    try:
        numeric = pd.to_numeric(values)
    except ValueError as error:
        raise ValueError("В выбранном столбце есть нечисловое значение. Проверь десятичный разделитель.") from error
    if numeric.isna().all():
        raise ValueError("В столбце значений нет измерений.")

    output = pd.DataFrame({"ts": times, "value": numeric})
    if label_column is not None:
        labels = frame[label_column].str.strip().str.lower()
        labels = labels.replace({"true": "1", "false": "0", "na": "", "nan": "", "null": ""})
        if not labels.isin(["", "0", "1", "0.0", "1.0"]).all():
            raise ValueError("Метки должны быть 0/1, true/false или пустыми.")
        output["is_anomaly"] = pd.to_numeric(labels.mask(labels.eq("")))
    return output
