"""
Загрузка метаданных ОФЗ: описание бумаги и расписание купонных выплат.

Источник: MOEX ISS REST API
  Описание : GET /iss/securities/{ticker}.json?iss.only=description
  Купоны   : GET /iss/securities/{ticker}/bondization.json?iss.only=coupons

Для каждого тикера сохраняем два CSV:
  {ticker}_info.csv    — параметры выпуска (ISIN, номинал, дата погашения, купон)
  {ticker}_coupons.csv — расписание всех купонных выплат
"""

import time
import requests
import pandas as pd
from pathlib import Path


_ISS_BASE = "https://iss.moex.com/iss"


def _fetch_bond_description(session: requests.Session, ticker: str) -> pd.DataFrame:
    """
    Получает описание облигации из MOEX ISS.

    Возвращает таблицу вида:
        parameter | value
        -----------------------
        ISIN      | RU000A101N52
        MATDATE   | 2041-09-15
        FACEVALUE | 1000.0
        COUPONVALUE    | 64.50
        COUPONPERCENT  | 12.90
        COUPONFREQUENCY| 2
        ...

    Args:
        session: переиспользуемая HTTP-сессия
        ticker:  MOEX-тикер ОФЗ (например, 'SU26238RMFS4')

    Returns:
        DataFrame с колонками ['parameter', 'value']
    """
    url = f"{_ISS_BASE}/securities/{ticker}.json"
    params = {"iss.meta": "off", "iss.only": "description"}

    response = session.get(url, params=params, timeout=30)
    response.raise_for_status()

    data    = response.json()
    columns = data["description"]["columns"]
    rows    = data["description"]["data"]

    df = pd.DataFrame(rows, columns=columns)

    # Оставляем только нужные строки: имя параметра и его значение
    df = df[["name", "value"]].rename(columns={"name": "parameter"})
    return df


def _fetch_bond_coupons(session: requests.Session, ticker: str) -> pd.DataFrame:
    """
    Получает расписание купонных выплат из MOEX ISS bondization endpoint.

    Возвращает таблицу с датами и суммами всех купонов за весь срок обращения.

    Поля результата:
        coupondate  — дата выплаты купона
        value       — сумма купона в рублях за одну облигацию (номинал 1000 руб.)
        valueprc    — ставка купона в % годовых
        facevalue   — номинал на дату выплаты
        accruedint  — НКД на дату выплаты

    Args:
        session: переиспользуемая HTTP-сессия
        ticker:  MOEX-тикер ОФЗ

    Returns:
        DataFrame с расписанием купонов (отсортирован по дате)
    """
    url = f"{_ISS_BASE}/securities/{ticker}/bondization.json"
    params = {
        "iss.meta": "off",
        "iss.only": "coupons",
        "limit":    1000,
    }

    response = session.get(url, params=params, timeout=30)
    response.raise_for_status()

    data    = response.json()
    columns = data["coupons"]["columns"]
    rows    = data["coupons"]["data"]

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=columns)
    df["coupondate"] = pd.to_datetime(df["coupondate"], errors="coerce")

    # Отбираем информативные колонки, остальные содержат дублирующие мета-поля
    keep = ["coupondate", "startdate", "recorddate", "value", "valueprc",
            "facevalue", "accruedint"]
    df = df[[c for c in keep if c in df.columns]]
    df = df.sort_values("coupondate").reset_index(drop=True)

    return df


def load_all_bonds_info(
    tickers:    list[str],
    output_dir: Path,
) -> dict[str, dict]:
    """
    Скачивает описание и расписание купонов для каждого ОФЗ из списка.

    Для каждого тикера сохраняет:
      - {output_dir}/{ticker}_info.csv    — параметры выпуска
      - {output_dir}/{ticker}_coupons.csv — расписание купонов

    Args:
        tickers:    список MOEX-тикеров ОФЗ
        output_dir: папка для сохранения CSV-файлов

    Returns:
        словарь {тикер: {"info": DataFrame, "coupons": DataFrame}}
        Ключи присутствуют только при успешной загрузке соответствующих данных.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    with requests.Session() as session:
        for ticker in tickers:
            print(f"  Метаданные ОФЗ: {ticker}...")
            bond: dict = {}

            # --- описание ---
            try:
                info_df = _fetch_bond_description(session, ticker)
                path    = output_dir / f"{ticker}_info.csv"
                info_df.to_csv(path, index=False)
                bond["info"] = info_df
                print(f"    Сохранено: {path}  ({len(info_df)} параметров)")
            except Exception as exc:
                print(f"    [!] Не удалось загрузить описание {ticker}: {exc}")
            time.sleep(0.3)

            # --- купоны ---
            try:
                coupons_df = _fetch_bond_coupons(session, ticker)
                path       = output_dir / f"{ticker}_coupons.csv"
                coupons_df.to_csv(path, index=False)
                bond["coupons"] = coupons_df
                print(f"    Сохранено: {path}  ({len(coupons_df)} купонов)")
            except Exception as exc:
                print(f"    [!] Не удалось загрузить купоны {ticker}: {exc}")
            time.sleep(0.3)

            if bond:
                results[ticker] = bond

    return results
