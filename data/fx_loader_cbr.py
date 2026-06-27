"""
Загрузка официальных курсов USD/RUB и EUR/RUB из API ЦБ РФ.

После 11 июня 2024 года MOEX прекратила биржевые торги долларом и евро
(из-за санкций против НКЦ). ЦБ РФ устанавливает официальные курсы
на основе межбанковских OTC-операций — данные публикуются ежедневно.

API: https://www.cbr.ru/scripts/XML_dynamic.asp
Параметры:
  date_req1=DD.MM.YYYY  — начало периода
  date_req2=DD.MM.YYYY  — конец периода
  VAL_NM_RQ=R01235      — USD
  VAL_NM_RQ=R01239      — EUR

Ответ: XML c тегами <Record Date="DD.MM.YYYY"><Value>73,8757</Value></Record>
Десятичный разделитель — запятая (конвертируем в точку).

Стратегия патчинга:
  - Берём существующие MOEX-файлы (правильный торговый календарь + корректные
    данные до 11.06.2024).
  - Для строк с CLOSE == 0 (с 13.06.2024) заменяем значение курсом ЦБ РФ
    на ближайший предыдущий рабочий день (если дата совпадает — используем её).
  - OPEN, HIGH, LOW устанавливаем равными CLOSE (ЦБ публикует один курс в день).
"""

import xml.etree.ElementTree as ET
import requests
import pandas as pd
import numpy as np
from pathlib import Path

CBR_URL   = "https://www.cbr.ru/scripts/XML_dynamic.asp"
_HEADERS  = {"User-Agent": "Mozilla/5.0 (compatible; market-risk-project/1.0)"}
_CBR_CODES = {
    "USDRUB": "R01235",
    "EURRUB": "R01239",
}


def _fetch_cbr_xml(val_nm_rq: str, start: str, end: str) -> pd.Series:
    """
    Скачивает исторические курсы с ЦБ РФ в формате XML.

    Args:
        val_nm_rq: код валюты ('R01235' = USD, 'R01239' = EUR)
        start:     'YYYY-MM-DD'
        end:       'YYYY-MM-DD'

    Returns:
        pd.Series с DatetimeIndex и значениями курсов (float).
    """
    d1 = pd.Timestamp(start).strftime("%d/%m/%Y")
    d2 = pd.Timestamp(end).strftime("%d/%m/%Y")

    params = {
        "date_req1": d1,
        "date_req2": d2,
        "VAL_NM_RQ": val_nm_rq,
    }
    resp = requests.get(CBR_URL, params=params, headers=_HEADERS, timeout=30)
    resp.raise_for_status()

    # ЦБ РФ отдаёт XML в Windows-1251
    content = resp.content.decode("windows-1251", errors="replace")
    root    = ET.fromstring(content)

    records = {}
    for rec in root.findall("Record"):
        date_str  = rec.get("Date")           # 'DD.MM.YYYY'
        value_tag = rec.find("Value")
        if value_tag is None or value_tag.text is None:
            continue
        value_str = value_tag.text.replace(",", ".")  # '73,8757' → '73.8757'
        nominal   = rec.find("Nominal")
        nom_val   = 1
        if nominal is not None and nominal.text:
            nom_val = int(nominal.text)

        date = pd.to_datetime(date_str, dayfirst=True)
        records[date] = float(value_str) / nom_val  # нормируем на единицу

    series = pd.Series(records, dtype=float).sort_index()
    return series


def patch_fx_files(
    fx_dir:   Path,
    start:    str = "2021-01-01",
    end:      str = "2026-01-01",
) -> dict[str, dict]:
    """
    Патчит USDRUB.csv и EURRUB.csv: заменяет нулевые строки курсами ЦБ РФ.

    Возвращает словарь с метриками качества для отчёта.
    """
    stats = {}

    for name, cbr_code in _CBR_CODES.items():
        csv_path = fx_dir / f"{name}.csv"
        print(f"\n[{name}] Загрузка данных ЦБ РФ (код {cbr_code})...")

        # ── Загрузка CBR ──────────────────────────────────────────────────
        cbr = _fetch_cbr_xml(cbr_code, start, end)
        print(f"  ЦБ РФ: {len(cbr)} точек, "
              f"{cbr.index.min().date()} – {cbr.index.max().date()}")
        print(f"  Нулей в CBR: {(cbr == 0).sum()}")

        # ── Загрузка исходного файла ──────────────────────────────────────
        df = pd.read_csv(csv_path, parse_dates=["TRADEDATE"], index_col="TRADEDATE")
        n_zeros_before = int((df["CLOSE"] == 0).sum())
        print(f"  MOEX файл: {len(df)} строк, нулей CLOSE={n_zeros_before}")

        if n_zeros_before == 0:
            print(f"  [{name}] Нулей нет — патч не нужен.")
            stats[name] = {"patched": 0, "zeros_after": 0}
            continue

        # ── Патч: заменяем CLOSE=0 на курс ЦБ РФ ─────────────────────────
        zero_mask = df["CLOSE"] == 0
        zero_dates = df.index[zero_mask]

        n_patched = 0
        for d in zero_dates:
            # Ищем курс ЦБ РФ для этой даты или ближайший предыдущий
            candidates = cbr[cbr.index <= d]
            if candidates.empty:
                print(f"  [!] ЦБ РФ: нет данных на {d.date()} и ранее — пропускаем")
                continue
            rate = candidates.iloc[-1]
            if rate <= 0:
                print(f"  [!] ЦБ РФ: нулевой курс на {d.date()} — пропускаем")
                continue
            df.loc[d, "CLOSE"] = rate
            df.loc[d, "OPEN"]  = rate
            df.loc[d, "HIGH"]  = rate
            df.loc[d, "LOW"]   = rate
            n_patched += 1

        n_zeros_after = int((df["CLOSE"] == 0).sum())
        print(f"  Заменено строк: {n_patched}, нулей осталось: {n_zeros_after}")

        # Проверки качества
        assert n_zeros_after == 0, f"ОШИБКА: остались нулевые значения в {name}!"
        max_const = _max_const_run(df["CLOSE"])
        assert max_const <= 5, f"ПРЕДУПРЕЖДЕНИЕ: длинный постоянный участок {max_const} в {name}"

        # ── Сохранение ────────────────────────────────────────────────────
        df.to_csv(csv_path)
        print(f"  Сохранено: {csv_path}")
        print(f"  Диапазон курса: {df['CLOSE'].min():.4f} – {df['CLOSE'].max():.4f}")

        stats[name] = {
            "patched":     n_patched,
            "zeros_after": n_zeros_after,
            "n_total":     len(df),
            "cbr_points":  len(cbr),
            "min_rate":    float(df["CLOSE"].min()),
            "max_rate":    float(df["CLOSE"].max()),
        }

    return stats


def _max_const_run(series: pd.Series) -> int:
    """Максимальный участок одинаковых значений подряд (исключая NaN)."""
    s = series.dropna()
    if len(s) < 2:
        return 0
    diff = s.diff().iloc[1:]
    max_run = cur = 0
    for v in diff:
        if v == 0.0:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
    return max_run


def validate_patched(fx_dir: Path) -> None:
    """Финальная проверка качества пропатченных файлов."""
    print("\n" + "="*55)
    print("Финальная валидация FX данных")
    print("="*55)
    for name in ["USDRUB", "EURRUB"]:
        df = pd.read_csv(fx_dir / f"{name}.csv",
                         parse_dates=["TRADEDATE"], index_col="TRADEDATE")
        col      = df["CLOSE"]
        n_zeros  = int((col == 0).sum())
        n_nans   = int(col.isna().sum())
        max_const = _max_const_run(col)

        ok = n_zeros == 0 and n_nans == 0 and max_const <= 3
        icon = "✅" if ok else "❌"
        print(f"{icon} {name}: строк={len(df)}, нулей={n_zeros}, "
              f"NaN={n_nans}, max_const={max_const}, "
              f"курс {col.min():.2f}–{col.max():.2f}")

        # Показываем конец 2024 — 2025
        print(f"   Выборка 2024-06 – 2024-07:")
        sample = df.loc["2024-06":"2024-07", "CLOSE"]
        print(f"   {sample.values[:8]}")
        print(f"   Выборка 2025-12:")
        sample2 = df.loc["2025-12", "CLOSE"]
        print(f"   {sample2.values[-5:]}")


if __name__ == "__main__":
    import sys
    fx_dir = Path(__file__).parent.parent / "data" / "raw" / "fx"
    print("Патч FX данных: замена нулей курсами ЦБ РФ")
    stats = patch_fx_files(fx_dir)
    validate_patched(fx_dir)
    print("\nГотово.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
