"""
Этап 2: Подготовка данных и формирование риск-факторов.

Входные данные:  data/raw/
Выходные данные: data/processed/

Шаги:
  [1] Загрузка и очистка сырых CSV
  [2] Построение торгового календаря МосБиржи
  [3] Выравнивание всех рядов на единый календарь
  [4] Вычисление риск-факторов
  [5] Проверка качества и сохранение результатов

Запуск:
    python processor.py
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path

import config

# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------

DATA_PROCESSED = config.PROJECT_ROOT / "data" / "processed"


# ===========================================================================
# [1] Загрузка и очистка сырых CSV
# ===========================================================================

def _load_ohlcv(path: Path, name: str) -> pd.DataFrame:
    """
    Читает CSV с колонкой TRADEDATE и OHLCV-данными.
    Возвращает DataFrame с одной колонкой CLOSE под именем name.
    """
    df = pd.read_csv(path)
    initial_len = len(df)

    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
    df = df.rename(columns={"TRADEDATE": "date"})
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df["CLOSE"] = pd.to_numeric(df["CLOSE"], errors="coerce")
    # Нулевая цена физически невозможна — заменяем на NaN (MOEX хранит 0 для
    # дней без торгов; напр., USD/RUB после остановки биржевых торгов в июне 2024)
    df["CLOSE"] = df["CLOSE"].replace(0.0, np.nan)

    removed = initial_len - len(df)
    missing = int(df["CLOSE"].isna().sum())
    log.info(f"  {name}: строк {initial_len} → {len(df)}, удалено дублей {removed}, пропусков CLOSE {missing}")

    return df[["CLOSE"]].rename(columns={"CLOSE": name})


def load_stocks() -> pd.DataFrame:
    """Цены закрытия 10 акций."""
    log.info("Загрузка акций...")
    frames = [_load_ohlcv(config.DIR_STOCKS / f"{t}.csv", t) for t in config.STOCK_TICKERS]
    df = pd.concat(frames, axis=1, sort=True)
    log.info(f"  Итого: {df.shape[1]} бумаг, {df.shape[0]} дней")
    return df


def load_bonds() -> pd.DataFrame:
    """Цены закрытия 5 ОФЗ."""
    log.info("Загрузка облигаций...")
    frames = [_load_ohlcv(config.DIR_BONDS / f"{t}.csv", t) for t in config.OFZ_TICKERS]
    df = pd.concat(frames, axis=1, sort=True)
    log.info(f"  Итого: {df.shape[1]} бумаг, {df.shape[0]} дней")
    return df


def load_yield_curve() -> pd.DataFrame:
    """
    G-кривая ЦБ РФ: NSS-доходности по срокам (в % годовых).
    Публикуется примерно раз в неделю — значительно реже рыночных данных.
    """
    log.info("Загрузка G-кривой...")
    path = config.DIR_YIELD_CURVE / "zcyc_params.csv"
    df = pd.read_csv(path)
    initial_len = len(df)

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.apply(pd.to_numeric, errors="coerce")

    removed = initial_len - len(df)
    log.info(f"  G-кривая: строк {initial_len} → {len(df)}, удалено дублей {removed}, сроков {df.shape[1]}")
    return df


def load_fx() -> pd.DataFrame:
    """Курсы USD/RUB и EUR/RUB."""
    log.info("Загрузка курсов валют...")
    frames = [_load_ohlcv(config.DIR_FX / f"{p}.csv", p) for p in ["USDRUB", "EURRUB"]]
    df = pd.concat(frames, axis=1, sort=True)
    log.info(f"  Итого: {df.shape[1]} пары, {df.shape[0]} дней")
    return df


def load_indices() -> pd.DataFrame:
    """Значения IMOEX и RTSI."""
    log.info("Загрузка индексов...")
    frames = [_load_ohlcv(config.DIR_INDICES / f"{t}.csv", t) for t in ["IMOEX", "RTSI"]]
    df = pd.concat(frames, axis=1, sort=True)
    log.info(f"  Итого: {df.shape[1]} индекса, {df.shape[0]} дней")
    return df


def load_brent() -> pd.DataFrame:
    """Цена нефти Brent (ICE Futures)."""
    log.info("Загрузка Brent...")
    df = _load_ohlcv(config.DIR_COMMODITIES / "BRENT.csv", "BRENT")
    log.info(f"  Brent: {df.shape[0]} дней")
    return df


# ===========================================================================
# [2] Торговый календарь МосБиржи
# ===========================================================================

def build_trading_calendar(*dfs: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Определяет торговые дни МосБиржи по реально наблюдаемым датам.

    Берём объединение индексов всех MOEX-инструментов (акции, облигации,
    индексы, FX). G-кривую и Brent намеренно не включаем: они имеют
    другие торговые сессии и только засорили бы календарь лишними датами.
    """
    all_dates: set = set()
    for df in dfs:
        all_dates.update(df.dropna(how="all").index.tolist())
    calendar = pd.DatetimeIndex(sorted(all_dates))
    log.info(f"Торговый календарь: {len(calendar)} дней — {calendar.min().date()} → {calendar.max().date()}")
    return calendar


# ===========================================================================
# [3] Выравнивание на торговый календарь
# ===========================================================================

def align_to_calendar(df: pd.DataFrame, calendar: pd.DatetimeIndex, label: str) -> pd.DataFrame:
    """
    Переиндексирует df на торговый календарь и заполняет пропуски методом
    forward fill (перенос последнего известного значения вперёд).

    Почему ffill, а не bfill или интерполяция:
    - bfill «смотрит в будущее» — недопустимо в риск-расчётах, это data leakage;
    - интерполяция тоже требует знания будущего значения;
    - ffill корректен: в закрытый день рынок не двигался,
      разумно считать цену/ставку равной последнему закрытию.
    """
    aligned = df.reindex(calendar)
    n_filled = int(aligned.isna().sum().sum())
    aligned = aligned.ffill()
    n_still_na = int(aligned.isna().sum().sum())
    log.info(f"  {label}: заполнено ffill={n_filled}, осталось пропусков={n_still_na}")
    return aligned


# ===========================================================================
# [4] Риск-факторы
# ===========================================================================

def log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Логарифмические доходности: r_t = ln(P_t / P_{t-1}).
    Используются для акций, валют, индексов и Brent — все цены строго > 0.
    """
    return np.log(df / df.shift(1)).dropna(how="all")


def yield_first_diff(df: pd.DataFrame) -> pd.DataFrame:
    """
    Первые разности процентных ставок: Δy_t = y_t - y_{t-1} (в п.п.).

    Для ставок используем абсолютные изменения, а не логарифмы, потому что:
    - ставка может быть близка к нулю или отрицательной → ln(y) не определён;
    - в процентном риске стандартная мера — DV01, которая линейна по Δy;
    - изменение в базисных пунктах напрямую интерпретируемо (0.01 = 1 б.п.).
    """
    return df.diff().dropna(how="all")


# ===========================================================================
# [5] Проверка качества
# ===========================================================================

def quality_report(df: pd.DataFrame, label: str, n_removed: int = 0, n_filled: int = 0) -> None:
    """Выводит краткую статистику по датафрейму."""
    log.info(
        f"  [{label:28s}] строк={len(df):4d}, пропусков={int(df.isna().sum().sum()):3d}, "
        f"удалено={n_removed}, ffill={n_filled}, "
        f"с {df.index.min().date()} по {df.index.max().date()}"
    )


# ===========================================================================
# Главная функция
# ===========================================================================

def run() -> pd.DataFrame:
    log.info("=" * 65)
    log.info("Этап 2: Подготовка данных и формирование риск-факторов")
    log.info("=" * 65)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ [1]
    log.info("\n[1/5] Загрузка сырых данных")
    stocks_raw  = load_stocks()
    bonds_raw   = load_bonds()
    zcyc_raw    = load_yield_curve()
    fx_raw      = load_fx()
    indices_raw = load_indices()
    brent_raw   = load_brent()

    # ------------------------------------------------------------------ [2]
    log.info("\n[2/5] Построение торгового календаря МосБиржи")
    # Используем только MOEX-инструменты — они торгуются по одному расписанию
    calendar = build_trading_calendar(stocks_raw, bonds_raw, fx_raw, indices_raw)

    # ------------------------------------------------------------------ [3]
    log.info("\n[3/5] Выравнивание временных рядов")
    stocks  = align_to_calendar(stocks_raw,  calendar, "Акции")
    bonds   = align_to_calendar(bonds_raw,   calendar, "ОФЗ")
    zcyc    = align_to_calendar(zcyc_raw,    calendar, "G-кривая")
    fx      = align_to_calendar(fx_raw,      calendar, "Валюты")
    indices = align_to_calendar(indices_raw, calendar, "Индексы")
    brent   = align_to_calendar(brent_raw,   calendar, "Brent")

    # ------------------------------------------------------------------ [4]
    log.info("\n[4/5] Вычисление риск-факторов")

    stocks_ret   = log_returns(stocks)
    fx_ret       = log_returns(fx)
    indices_ret  = log_returns(indices)
    brent_ret    = log_returns(brent)
    zcyc_changes = yield_first_diff(zcyc)

    log.info(f"  Акции (лог. доходности):    {stocks_ret.shape[0]} × {stocks_ret.shape[1]}")
    log.info(f"  Валюты (лог. доходности):   {fx_ret.shape[0]} × {fx_ret.shape[1]}")
    log.info(f"  Индексы (лог. доходности):  {indices_ret.shape[0]} × {indices_ret.shape[1]}")
    log.info(f"  Brent (лог. доходности):    {brent_ret.shape[0]} × {brent_ret.shape[1]}")
    log.info(f"  G-кривая (Δ ставок):        {zcyc_changes.shape[0]} × {zcyc_changes.shape[1]}")

    # ------------------------------------------------------------------ [5]
    log.info("\n[5/5] Проверка качества и сохранение")

    quality_report(stocks_ret,   "stocks_returns")
    quality_report(bonds,        "bonds_prices")
    quality_report(zcyc,         "yield_curve_processed")
    quality_report(zcyc_changes, "yield_changes")
    quality_report(fx_ret,       "fx_returns")
    quality_report(indices_ret,  "indices_returns")
    quality_report(brent_ret,    "brent_returns")

    # Сохранение отдельных файлов
    stocks_ret.to_csv(DATA_PROCESSED / "stocks_returns.csv")
    bonds.to_csv(DATA_PROCESSED / "bonds_prices.csv")
    zcyc.to_csv(DATA_PROCESSED / "yield_curve_processed.csv")
    zcyc_changes.to_csv(DATA_PROCESSED / "yield_changes.csv")
    fx_ret.to_csv(DATA_PROCESSED / "fx_returns.csv")
    indices_ret.to_csv(DATA_PROCESSED / "indices_returns.csv")
    brent_ret.to_csv(DATA_PROCESSED / "brent_returns.csv")

    # all_risk_factors: все риск-факторы объединены по датам
    # Состав: акции (10) + валюты (2) + индексы (2) + Brent (1) + G-кривая (12) = 27
    all_rf = pd.concat(
        [stocks_ret, fx_ret, indices_ret, brent_ret, zcyc_changes],
        axis=1,
    ).dropna(how="all")
    all_rf.to_csv(DATA_PROCESSED / "all_risk_factors.csv")

    # ------------------------------------------------------------------
    # Итоговый отчёт
    # ------------------------------------------------------------------
    log.info("\n" + "=" * 65)
    log.info("ИТОГОВЫЙ ОТЧЁТ")
    log.info("=" * 65)

    output_files = [
        "stocks_returns.csv",
        "bonds_prices.csv",
        "yield_curve_processed.csv",
        "yield_changes.csv",
        "fx_returns.csv",
        "indices_returns.csv",
        "brent_returns.csv",
        "all_risk_factors.csv",
    ]

    for fname in output_files:
        path = DATA_PROCESSED / fname
        size_kb = path.stat().st_size / 1024
        tmp = pd.read_csv(path, index_col=0)
        log.info(f"  {fname:<35s}  строк={len(tmp):4d}  размер={size_kb:6.1f} KB")

    n_rf = all_rf.shape[1]
    log.info(f"\nВсего риск-факторов в all_risk_factors.csv: {n_rf}")
    log.info("Столбцы:")
    for col in all_rf.columns:
        log.info(f"  {col}")

    log.info("\nЭтап 2 завершён.")
    return all_rf


if __name__ == "__main__":
    run()
