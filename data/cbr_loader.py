"""
Загрузка кривой бескупонной доходности ЦБ РФ (G-кривая).

Источник : https://www.cbr.ru/hd_base/zcyc_params/zcyc/
Метод    : POST-запрос с датой → парсинг HTML-таблицы (pandas.read_html)

Страница ЦБ отдаёт ОДНУ дату за запрос — ту, которая указана в UniDbQuery.To.
Дата должна быть рабочим днём (в выходные/праздники G-кривая не вычисляется).

Стратегия: запрашиваем последний рабочий день каждой недели (пятницу или
ближайший к ней рабочий день). Для периода 2021-2026 это ~260 точек.
Этого достаточно для VaR и анализа чувствительности портфеля.

Формат результата (zcyc_params.csv):
  date | y_0.25 | y_0.50 | y_0.75 | y_1.00 | y_2.00 | y_3.00 |
  y_5.00 | y_7.00 | y_10.00 | y_15.00 | y_20.00 | y_30.00
  (доходность в % годовых для каждого срока погашения)
"""

import io
import time
import requests
import pandas as pd
from pathlib import Path


_ZCYC_URL = "https://www.cbr.ru/hd_base/zcyc_params/zcyc/"

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9",
}

# Стандартные сроки погашения на странице ЦБ РФ (лет)
_MATURITIES = [0.25, 0.50, 0.75, 1.00, 2.00, 3.00, 5.00, 7.00, 10.00, 15.00, 20.00, 30.00]


def _fetch_curve_for_date(session: requests.Session, date: pd.Timestamp) -> dict | None:
    """
    Запрашивает G-кривую для одной конкретной даты.

    Args:
        session: HTTP-сессия с куки DDoS-Guard
        date:    дата для запроса (должна быть рабочим днём)

    Returns:
        словарь {maturity_str: yield_value} или None если данных нет
    """
    date_str = date.strftime("%d.%m.%Y")
    payload = {"UniDbQuery.Posted": "True", "UniDbQuery.To": date_str}

    try:
        response = session.post(_ZCYC_URL, data=payload, headers=_HEADERS, timeout=20)
        response.raise_for_status()

        tables = pd.read_html(io.StringIO(response.text), decimal=",", thousands=" ")
        if not tables:
            return None

        row = tables[0].iloc[0]
        result: dict = {"date": date}

        has_data = False
        for mat in _MATURITIES:
            col_name = f"{mat:.2f}"
            # Колонки могут быть float или string в зависимости от pandas версии
            val = row.get(col_name, row.get(float(mat), None))
            if val is not None and str(val) not in ("—", "nan", ""):
                result[f"y_{col_name}"] = float(val)
                has_data = True
            else:
                result[f"y_{col_name}"] = None

        return result if has_data else None

    except Exception as exc:
        print(f"    [!] Ошибка для {date_str}: {exc}")
        return None


def _get_weekly_dates(start: str, end: str) -> list[pd.Timestamp]:
    """
    Генерирует список дат для запроса: последний рабочий день каждой недели.

    Использует pandas business day calendar (понедельник-пятница).
    Российские праздники не учитываются специально — если дата окажется
    праздником, ЦБ вернёт пустой результат, и мы её пропустим.

    Args:
        start: дата начала 'YYYY-MM-DD'
        end:   дата конца  'YYYY-MM-DD'

    Returns:
        список pandas Timestamp (пятницы или ближайшие рабочие дни)
    """
    # W-FRI = Week ending on Friday (последняя пятница каждой недели)
    dates = pd.date_range(start=start, end=end, freq="W-FRI")
    # Сдвигаем выходные дни на предыдущий рабочий день (для holidays)
    bday = pd.offsets.BusinessDay(1)
    business_dates = []
    for d in dates:
        # Если пятница — OK. Если выходной (маловероятно для W-FRI) — откат на чт/ср
        if d.dayofweek < 5:
            business_dates.append(d)
        else:
            business_dates.append(d - bday)
    return business_dates


def load_yield_curve(start: str, end: str, output_dir: Path) -> pd.DataFrame:
    """
    Скачивает G-кривую ЦБ РФ: еженедельные снимки за указанный период.

    Делает по одному POST-запросу на каждый конец недели.
    Для 2021-2026 это ~260 запросов ≈ 4-5 минут.

    Args:
        start:      дата начала 'YYYY-MM-DD'
        end:        дата конца  'YYYY-MM-DD'
        output_dir: папка для сохранения zcyc_params.csv

    Returns:
        DataFrame с кривой доходности: колонки y_0.25 ... y_30.00 (% годовых)

    Raises:
        RuntimeError: если не получено ни одной точки данных
    """
    weekly_dates = _get_weekly_dates(start, end)
    total = len(weekly_dates)
    print(f"  CBR G-кривая: {total} еженедельных запросов...")

    records: list[dict] = []
    session = requests.Session()

    # Один GET для инициализации сессии и получения куки
    try:
        session.get(_ZCYC_URL, headers=_HEADERS, timeout=15)
    except Exception:
        pass

    for i, date in enumerate(weekly_dates, 1):
        if i % 20 == 0:
            print(f"    Прогресс: {i}/{total} ({i*100//total}%)")

        row = _fetch_curve_for_date(session, date)
        if row is not None:
            records.append(row)

        time.sleep(0.9)  # ~1 запрос/сек — комфортная нагрузка на сервер ЦБ

    session.close()

    if not records:
        raise RuntimeError("Не получено ни одной точки G-кривой от ЦБ РФ")

    result = pd.DataFrame(records)
    result = result.sort_values("date").reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "zcyc_params.csv"
    result.to_csv(path, index=False)
    print(f"  Сохранено: {path}  ({len(result)} точек)")

    return result
