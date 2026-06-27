"""
Загрузка исторических котировок с Московской биржи через MOEX ISS API.

Источник : https://iss.moex.com/
Библиотека: apimoex — тонкая обёртка над MOEX ISS REST API.
            Автоматически обходит пагинацию (ISS отдаёт max 100 строк за запрос).

Покрытие:
  - акции (секция TQBR)
  - ОФЗ   (секция TQOB)
  - индексы IMOEX, RTSI (секция SNDX)
  - FX: USD/RUB, EUR/RUB (секция CETS)
  - Brent (Yahoo Finance, тикер BZ=F)
"""

import time
import requests
import pandas as pd
import apimoex
from pathlib import Path


# ---------------------------------------------------------------------------
# Внутренняя функция — единая точка обращения к MOEX ISS history
# ---------------------------------------------------------------------------

def _fetch_moex_history(
    session:  requests.Session,
    security: str,
    start:    str,
    end:      str,
    board:    str,
    market:   str,
    engine:   str,
    columns:  tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """
    Загружает исторические данные для одного инструмента с MOEX ISS.

    apimoex.get_board_history сам обходит пагинацию (cursor-based).
    При ошибке возвращает пустой DataFrame (не бросает исключение),
    чтобы один сбойный тикер не останавливал загрузку остальных.

    Args:
        session:  переиспользуемая HTTP-сессия
        security: MOEX-тикер инструмента (например, 'SBER', 'SU26238RMFS4')
        start:    дата начала 'YYYY-MM-DD'
        end:      дата конца  'YYYY-MM-DD'
        board:    торговая секция ('TQBR', 'TQOB', 'SNDX', 'CETS')
        market:   рынок ('shares', 'bonds', 'index', 'selt')
        engine:   торговый движок ('stock', 'currency')
        columns:  перечень запрашиваемых колонок (None = брать дефолтные apimoex)

    Returns:
        DataFrame с историческими данными или пустой DataFrame при сбое
    """
    try:
        kwargs: dict = dict(
            session=session,
            security=security,
            start=start,
            end=end,
            board=board,
            market=market,
            engine=engine,
        )
        if columns is not None:
            kwargs["columns"] = columns

        rows = apimoex.get_board_history(**kwargs)
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        if "TRADEDATE" in df.columns:
            df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
        return df

    except Exception as exc:
        print(f"    [!] Ошибка при загрузке {security}: {exc}")
        return pd.DataFrame()


def _save(df: pd.DataFrame, path: Path) -> None:
    """Сохраняет DataFrame в CSV и печатает отчёт."""
    df.to_csv(path, index=False)
    print(f"    Сохранено: {path}  ({len(df)} строк)")


# ---------------------------------------------------------------------------
# Акции
# ---------------------------------------------------------------------------

def load_stock_prices(
    tickers:    list[str],
    start:      str,
    end:        str,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """
    Скачивает дневные котировки акций с MOEX (секция TQBR, T+2).

    Колонки в CSV: TRADEDATE, OPEN, HIGH, LOW, CLOSE, VOLUME, VALUE.
    CLOSE — цена закрытия в рублях.
    VALUE  — объём торгов в рублях.

    Args:
        tickers:    список MOEX-тикеров (например, ['SBER', 'GAZP'])
        start:      дата начала 'YYYY-MM-DD'
        end:        дата конца  'YYYY-MM-DD'
        output_dir: папка для сохранения CSV-файлов

    Returns:
        словарь {тикер: DataFrame}
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    cols = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "VALUE")

    with requests.Session() as session:
        for ticker in tickers:
            print(f"  Акции: {ticker}...")
            df = _fetch_moex_history(
                session, ticker, start, end,
                board="TQBR", market="shares", engine="stock",
                columns=cols,
            )
            if df.empty:
                print(f"    Нет данных для {ticker}")
                continue
            _save(df, output_dir / f"{ticker}.csv")
            results[ticker] = df
            time.sleep(0.3)

    return results


# ---------------------------------------------------------------------------
# ОФЗ
# ---------------------------------------------------------------------------

def load_bond_prices(
    tickers:    list[str],
    start:      str,
    end:        str,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """
    Скачивает дневные котировки ОФЗ с MOEX (секция TQOB, T+1).

    CLOSE      — чистая цена в % от номинала (например, 95.50 = 955 руб.)
    YIELDCLOSE — доходность к погашению в % годовых на дату закрытия

    Args:
        tickers:    список MOEX-тикеров ОФЗ (например, ['SU26238RMFS4'])
        start:      дата начала 'YYYY-MM-DD'
        end:        дата конца  'YYYY-MM-DD'
        output_dir: папка для сохранения CSV-файлов

    Returns:
        словарь {тикер: DataFrame}
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    cols = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "YIELDCLOSE", "VOLUME", "VALUE")

    with requests.Session() as session:
        for ticker in tickers:
            print(f"  ОФЗ: {ticker}...")
            df = _fetch_moex_history(
                session, ticker, start, end,
                board="TQOB", market="bonds", engine="stock",
                columns=cols,
            )
            if df.empty:
                print(f"    Нет данных для {ticker}")
                continue
            _save(df, output_dir / f"{ticker}.csv")
            results[ticker] = df
            time.sleep(0.3)

    return results


# ---------------------------------------------------------------------------
# Индексы
# ---------------------------------------------------------------------------

def load_indices(
    tickers:    dict[str, dict[str, str]],
    start:      str,
    end:        str,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """
    Скачивает исторические значения биржевых индексов с MOEX (секция SNDX).

    Args:
        tickers:    словарь {имя: {engine, market, board}} — из config.INDEX_TICKERS
        start:      дата начала 'YYYY-MM-DD'
        end:        дата конца  'YYYY-MM-DD'
        output_dir: папка для сохранения CSV-файлов

    Returns:
        словарь {имя: DataFrame}
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    cols = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VALUE")

    with requests.Session() as session:
        for name, params in tickers.items():
            print(f"  Индекс: {name}...")
            df = _fetch_moex_history(
                session, name, start, end,
                board=params["board"],
                market=params["market"],
                engine=params["engine"],
                columns=cols,
            )
            if df.empty:
                print(f"    Нет данных для {name}")
                continue
            _save(df, output_dir / f"{name}.csv")
            results[name] = df
            time.sleep(0.3)

    return results


# ---------------------------------------------------------------------------
# Валютные пары
# ---------------------------------------------------------------------------

def load_fx(
    tickers:    dict[str, str],
    start:      str,
    end:        str,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """
    Скачивает исторические курсы USD/RUB и EUR/RUB с MOEX (секция CETS).

    Инструменты TOM (расчёты на следующий торговый день) — наиболее ликвидные.
    CLOSE — курс закрытия.

    Args:
        tickers:    словарь {имя: moex_тикер} — из config.FX_TICKERS
        start:      дата начала 'YYYY-MM-DD'
        end:        дата конца  'YYYY-MM-DD'
        output_dir: папка для сохранения CSV-файлов

    Returns:
        словарь {имя: DataFrame}
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    cols = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "VALUE")

    with requests.Session() as session:
        for name, moex_ticker in tickers.items():
            print(f"  FX: {name}  ({moex_ticker})...")
            df = _fetch_moex_history(
                session, moex_ticker, start, end,
                board="CETS", market="selt", engine="currency",
                columns=cols,
            )
            if df.empty:
                print(f"    Нет данных для {name}")
                continue
            _save(df, output_dir / f"{name}.csv")
            results[name] = df
            time.sleep(0.3)

    return results


# ---------------------------------------------------------------------------
# Нефть Brent
# ---------------------------------------------------------------------------

def load_brent(start: str, end: str, output_dir: Path) -> pd.DataFrame:
    """
    Скачивает исторические цены на нефть Brent через Yahoo Finance.

    Тикер BZ=F — фьючерс ICE Brent Crude Oil (ближайший контракт).
    Данные скорректированы на сплиты (auto_adjust=True).
    Сохраняется в {output_dir}/BRENT.csv.

    Args:
        start:      дата начала 'YYYY-MM-DD'
        end:        дата конца  'YYYY-MM-DD'
        output_dir: папка для сохранения CSV-файла

    Returns:
        DataFrame с колонками TRADEDATE, OPEN, HIGH, LOW, CLOSE, VOLUME
    """
    import yfinance as yf

    output_dir.mkdir(parents=True, exist_ok=True)
    print("  Brent (Yahoo Finance)...")

    raw = yf.download("BZ=F", start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        print("    [!] Yahoo Finance не вернул данных по Brent")
        return pd.DataFrame()

    df = raw.reset_index()

    # yfinance ≥ 0.2.x возвращает MultiIndex-колонки при некоторых настройках
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df = df.rename(columns={
        "Date":   "TRADEDATE",
        "Open":   "OPEN",
        "High":   "HIGH",
        "Low":    "LOW",
        "Close":  "CLOSE",
        "Volume": "VOLUME",
    })
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])

    keep = [c for c in ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME") if c in df.columns]
    df = df[keep]

    _save(df, output_dir / "BRENT.csv")
    return df
