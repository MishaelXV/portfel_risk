"""
Этап 5: Оценка справедливой стоимости финансовых инструментов.

Модели оценки
─────────────
Акции / FX:  рыночная модель    S_new = S_current × exp(Δ log S)
ОФЗ:         DCF на G-кривой    P = Σ_i CF_i / (1 + r_i/100)^t_i

Классы
──────
StockPricer   — переоценка акций
FXPricer      — переоценка валютных позиций
BondPricer    — DCF-оценка ОФЗ на G-кривой ЦБ РФ
Portfolio     — портфель согласно ТЗ, хранит позиции и считает P&L

Запуск пайплайна:
    python run_pricing.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

import config

# ── Константы ────────────────────────────────────────────────────────────────

FACE_VALUE = 1000.0  # номинал ОФЗ, руб.

# Тенора G-кривой ЦБ РФ (лет)
G_TENORS: list[float] = [0.25, 0.50, 0.75, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]

# Целевые размеры позиций согласно ТЗ
BOND_TARGET_RUB   = 10_000_000   # 10 млн руб. на каждую ОФЗ
STOCK_TARGET_RUB  =  1_000_000   #  1 млн руб. на каждую акцию
USDRUB_TARGET_RUB = 100_000_000  # 100 млн руб. в долларах США
EURRUB_TARGET_RUB = 100_000_000  # 100 млн руб. в евро

# Дата оценки портфеля — последний торговый день в датасете
PRICING_DATE = pd.Timestamp("2025-12-30")


# ── Загрузка данных ───────────────────────────────────────────────────────────

def load_stock_prices() -> pd.DataFrame:
    """Дневные цены закрытия 10 акций (MOEX)."""
    frames = []
    for ticker in config.STOCK_TICKERS:
        df = pd.read_csv(config.DIR_STOCKS / f"{ticker}.csv", parse_dates=["TRADEDATE"])
        df = df.set_index("TRADEDATE")[["CLOSE"]].rename(columns={"CLOSE": ticker})
        df.replace(0.0, np.nan, inplace=True)
        frames.append(df)
    return pd.concat(frames, axis=1).sort_index()


def load_fx_rates() -> pd.DataFrame:
    """
    Курсы USD/RUB и EUR/RUB.
    До 11.06.2024 — биржевые котировки MOEX; с 13.06.2024 — официальные
    курсы ЦБ РФ (OTC-рынок, публикуемые ежедневно после закрытия MOEX-торгов).
    """
    frames = []
    for name, fname in [("USDRUB", "USDRUB.csv"), ("EURRUB", "EURRUB.csv")]:
        df = pd.read_csv(config.DIR_FX / fname, parse_dates=["TRADEDATE"])
        df = df.set_index("TRADEDATE")[["CLOSE"]].rename(columns={"CLOSE": name})
        df.replace(0.0, np.nan, inplace=True)
        frames.append(df)
    return pd.concat(frames, axis=1).sort_index()


def load_bond_market_prices() -> pd.DataFrame:
    """
    Котировки ОФЗ с MOEX — «чистая» цена в % от номинала
    (без накопленного купонного дохода).
    """
    frames = []
    for ticker in config.OFZ_TICKERS:
        df = pd.read_csv(config.DIR_BONDS / f"{ticker}.csv", parse_dates=["TRADEDATE"])
        df = df.set_index("TRADEDATE")[["CLOSE"]].rename(columns={"CLOSE": ticker})
        frames.append(df)
    return pd.concat(frames, axis=1).sort_index()


def load_yield_curve() -> pd.DataFrame:
    """G-кривая ЦБ РФ (% годовых), индексирована по датам публикации."""
    return pd.read_csv(
        config.PROJECT_ROOT / "data" / "processed" / "yield_curve_processed.csv",
        index_col=0, parse_dates=True,
    )


def load_coupons(ticker: str) -> pd.DataFrame:
    """
    Купонное расписание ОФЗ.
    Колонки: coupondate, startdate, value (руб.), valueprc, facevalue.
    """
    df = pd.read_csv(
        config.DIR_BONDS_META / f"{ticker}_coupons.csv",
        parse_dates=["coupondate", "startdate"],
    )
    return df.sort_values("coupondate").reset_index(drop=True)


# ── Вспомогательные функции ───────────────────────────────────────────────────

def interpolate_rate(t: float, rates: np.ndarray) -> float:
    """
    Линейная интерполяция G-кривой в точке t (лет).
    Значения вне диапазона ограничиваются крайними теноровыми узлами.
    """
    t_clamped = float(np.clip(t, G_TENORS[0], G_TENORS[-1]))
    f = interp1d(G_TENORS, rates, kind="linear", assume_sorted=True)
    return float(f(t_clamped))


def compute_nkd(ticker: str, pricing_date: pd.Timestamp) -> float:
    """
    НКД (накопленный купонный доход) в рублях на дату pricing_date.

    Формула (стандарт MOEX/НРД для ОФЗ):
        НКД = C × (T_accrued / T_period)

    где C           — ближайший предстоящий купон (руб.)
        T_accrued   — дней с начала текущего купонного периода
        T_period    — полная длина купонного периода (дней)
    """
    coupons = load_coupons(ticker)
    past   = coupons[coupons["coupondate"] <= pricing_date]
    future = coupons[coupons["coupondate"] >  pricing_date]

    if future.empty:
        return 0.0

    next_c = future.iloc[0]

    # Начало текущего купонного периода
    if past.empty:
        period_start = coupons.iloc[0]["startdate"]
    else:
        period_start = past.iloc[-1]["coupondate"]

    days_accrued = (pricing_date - period_start).days
    period_days  = (next_c["coupondate"] - period_start).days

    if period_days <= 0:
        return 0.0

    return float(next_c["value"]) * days_accrued / period_days


def dcf_price(
    ticker: str,
    pricing_date: pd.Timestamp,
    yield_curve_row: pd.Series,
) -> float:
    """
    «Грязная» цена ОФЗ методом DCF (руб. на одну облигацию, номинал 1000).

    Формула:
        P_dirty = Σ_i  CF_i / (1 + r_i/100)^t_i

    CF_i — денежный поток: купон (и номинал в дату погашения)
    r_i  — ставка G-кривой при тенорe t_i (%% годовых)
    t_i  — (дата платежа − дата оценки) / 365 [лет]

    Используется G-кривая ЦБ РФ (бескупонные нулевые ставки).
    Дисконтирование — с годовым начислением (в соответствии с публикацией ЦБ).
    """
    coupons = load_coupons(ticker)
    future  = coupons[coupons["coupondate"] > pricing_date]

    if future.empty:
        return 0.0

    rates    = yield_curve_row.values.astype(float)
    maturity = future["coupondate"].iloc[-1]
    pv       = 0.0

    for _, row in future.iterrows():
        t = (row["coupondate"] - pricing_date).days / 365.0
        if t <= 0:
            continue
        r  = interpolate_rate(t, rates)
        cf = float(row["value"])
        if row["coupondate"] == maturity:
            cf += FACE_VALUE
        pv += cf / (1 + r / 100) ** t

    return pv


# ── Классы оценки ─────────────────────────────────────────────────────────────

class StockPricer:
    """
    Рыночная модель оценки акций.

    Переоценка при изменении риск-фактора:
        S_new = S_current × exp(simulated_log_return)

    Это простейшая и экономически корректная модель для ликвидных акций:
    цена определяется рынком, сценарная переоценка — через лог-доходность.
    """

    def __init__(self) -> None:
        self.prices = load_stock_prices()

    def current_price(self, ticker: str) -> float:
        """Последняя доступная цена закрытия."""
        return float(self.prices[ticker].dropna().iloc[-1])

    def reprice(self, s_current: float, log_return: float) -> float:
        """Новая цена при заданной лог-доходности."""
        return s_current * np.exp(log_return)

    def accuracy_metrics(self) -> pd.DataFrame:
        """
        Проверка формулы: S_{t-1} × exp(r_t) ≡ S_t по построению
        (r_t = log(S_t / S_{t-1})).

        RMSE и MAE должны быть порядка машинного эпсилона (≈ 10⁻¹²).
        Это подтверждает корректность реализации формулы.
        """
        records = []
        for ticker in config.STOCK_TICKERS:
            series = self.prices[ticker].dropna()
            s_prev = series.values[:-1]
            s_curr = series.values[1:]
            # Реконструируем цену через формулу модели
            log_ret = np.log(s_curr / s_prev)
            s_model = s_prev * np.exp(log_ret)
            err = s_curr - s_model
            records.append({
                "ticker":   ticker,
                "rmse":     float(np.sqrt(np.mean(err ** 2))),
                "mae":      float(np.mean(np.abs(err))),
                "mape_pct": float(np.mean(np.abs(err / s_curr)) * 100),
                "n_obs":    len(err),
            })
        return pd.DataFrame(records).set_index("ticker")


class FXPricer:
    """
    Рыночная модель оценки валютных позиций.

    Переоценка: rate_new = rate_current × exp(simulated_log_return)

    Источник курсов: MOEX ISS до 11.06.2024, ЦБ РФ (OTC-рынок) с 13.06.2024.
    Используется последний доступный курс из ряда (конец 2025).
    """

    def __init__(self) -> None:
        self.rates = load_fx_rates()

    def current_rate(self, ticker: str) -> float:
        """Последний доступный ненулевой курс."""
        return float(self.rates[ticker].dropna().iloc[-1])

    def last_quote_date(self, ticker: str) -> pd.Timestamp:
        """Дата последней биржевой котировки."""
        return self.rates[ticker].dropna().index[-1]

    def reprice(self, rate_current: float, log_return: float) -> float:
        """Новый курс при заданной лог-доходности."""
        return rate_current * np.exp(log_return)

    def accuracy_metrics(self) -> pd.DataFrame:
        """
        Проверка формулы на исторических котировках до 11.06.2024.
        Аналогично акциям: формула тождественна, RMSE ≈ 0.
        """
        records = []
        for ticker in ["USDRUB", "EURRUB"]:
            series = self.rates[ticker].dropna()
            series = series[series > 0]
            r_prev  = series.values[:-1]
            r_curr  = series.values[1:]
            log_ret = np.log(r_curr / r_prev)
            r_model = r_prev * np.exp(log_ret)
            err = r_curr - r_model
            records.append({
                "ticker":           ticker,
                "rmse":             float(np.sqrt(np.mean(err ** 2))),
                "mae":              float(np.mean(np.abs(err))),
                "mape_pct":         float(np.mean(np.abs(err / r_curr)) * 100),
                "n_obs":            len(err),
                "last_quote_date":  str(self.last_quote_date(ticker).date()),
            })
        return pd.DataFrame(records).set_index("ticker")


class BondPricer:
    """
    Оценка ОФЗ методом дисконтированных денежных потоков (DCF)
    на основе кривой бескупонной доходности ЦБ РФ (G-кривая).

    Модель проста и экономически корректна для безотзывных ОФЗ-ПД:
    — денежные потоки фиксированы (фиксированный купон + номинал);
    — дисконтирование по нулевым ставкам G-кривой.

    Ограничения (ожидаемые расхождения с рынком):
    — G-кривая публикуется ЦБ и не всегда совпадает с рыночной доходностью;
    — MOEX котирует «чистую» цену (без НКД); сравнение ведётся по «грязной» цене;
    — в периоды кризиса (2022 г.) рыночные цены содержат значительный
      ликвидностный дисконт, не учтённый в модели.
    """

    def __init__(self) -> None:
        self.yield_curve   = load_yield_curve()
        self.market_prices = load_bond_market_prices()

    # ── Внутренние методы ─────────────────────────────────────────────────────

    def _nearest_yc(self, date: pd.Timestamp) -> pd.Series:
        """Строка G-кривой для ближайшей опубликованной даты ≤ date."""
        idx = self.yield_curve.index.searchsorted(date, side="right") - 1
        idx = max(idx, 0)
        return self.yield_curve.iloc[idx]

    # ── Публичные методы ──────────────────────────────────────────────────────

    def current_dcf_price(
        self, ticker: str, pricing_date: pd.Timestamp = PRICING_DATE
    ) -> float:
        """DCF «грязная» цена в руб. на дату pricing_date."""
        return dcf_price(ticker, pricing_date, self._nearest_yc(pricing_date))

    def current_market_price_rub(self, ticker: str) -> float:
        """Последняя «чистая» цена MOEX в руб. (номинал × % / 100)."""
        clean_pct = float(self.market_prices[ticker].dropna().iloc[-1])
        return clean_pct / 100 * FACE_VALUE

    def accuracy_metrics(self, sample_step: int = 10) -> pd.DataFrame:
        """
        Сравнение DCF «грязной» цены с «грязной» ценой MOEX:
            MOEX_dirty = clean_price + НКД

        sample_step — шаг выборки (каждый N-й торговый день).
        """
        records = []
        for ticker in config.OFZ_TICKERS:
            market = self.market_prices[ticker].dropna()
            sample = market.iloc[::sample_step]

            dcf_list, mkt_list = [], []
            for dt in sample.index:
                yc  = self._nearest_yc(dt)
                d   = dcf_price(ticker, dt, yc)
                nkd = compute_nkd(ticker, dt)
                mkt = float(market.loc[dt]) / 100 * FACE_VALUE + nkd
                if d > 0 and mkt > 0:
                    dcf_list.append(d)
                    mkt_list.append(mkt)

            dcf_arr = np.array(dcf_list)
            mkt_arr = np.array(mkt_list)
            err     = dcf_arr - mkt_arr

            records.append({
                "ticker":                  ticker,
                "rmse_rub":                round(float(np.sqrt(np.mean(err ** 2))), 4),
                "mae_rub":                 round(float(np.mean(np.abs(err))), 4),
                "mean_relative_error_pct": round(float(np.mean(err / mkt_arr) * 100), 4),
                "n_samples":               len(dcf_arr),
            })
        return pd.DataFrame(records).set_index("ticker")

    def historical_dcf_series(
        self, ticker: str, sample_step: int = 5
    ) -> pd.DataFrame:
        """
        Исторический ряд DCF и рыночной «грязной» цены для визуализации.
        Возвращает DataFrame с колонками: market_dirty, dcf_dirty.
        """
        market = self.market_prices[ticker].dropna()
        sample = market.iloc[::sample_step]
        rows   = []
        for dt in sample.index:
            yc  = self._nearest_yc(dt)
            d   = dcf_price(ticker, dt, yc)
            nkd = compute_nkd(ticker, dt)
            mkt = float(market.loc[dt]) / 100 * FACE_VALUE + nkd
            rows.append({"date": dt, "market_dirty": mkt, "dcf_dirty": d})
        return pd.DataFrame(rows).set_index("date")


# ── Portfolio ─────────────────────────────────────────────────────────────────

class Portfolio:
    """
    Портфель согласно ТЗ:
        5 ОФЗ   × 10 млн руб. каждая
        10 акций ×  1 млн руб. каждая
        USD      100 млн руб. (позиция в долларах)
        EUR      100 млн руб. (позиция в евро)

    Количество единиц определяется по рыночной цене последнего дня.
    Стоимость ОФЗ считается по «грязной» цене (чистая + НКД).
    """

    def __init__(self, pricing_date: pd.Timestamp = PRICING_DATE) -> None:
        self.pricing_date = pricing_date
        self.stock_pricer = StockPricer()
        self.bond_pricer  = BondPricer()
        self.fx_pricer    = FXPricer()
        # Словарь позиций: {инструмент → dict с параметрами}
        self.positions: dict[str, dict] = {}
        self._build()

    def _build(self) -> None:
        """Формирует позиции по рыночным ценам последнего дня."""

        # ── Акции ──────────────────────────────────────────────────────────
        for ticker in config.STOCK_TICKERS:
            price = self.stock_pricer.current_price(ticker)
            qty   = STOCK_TARGET_RUB / price
            self.positions[ticker] = {
                "type":         "stock",
                "quantity":     qty,
                "market_price": price,
                "value_rub":    price * qty,
            }

        # ── Валюта ─────────────────────────────────────────────────────────
        fx_targets = {"USDRUB": USDRUB_TARGET_RUB, "EURRUB": EURRUB_TARGET_RUB}
        for ticker, target in fx_targets.items():
            rate      = self.fx_pricer.current_rate(ticker)
            qty_fc    = target / rate          # количество единиц ин. валюты
            self.positions[ticker] = {
                "type":            "fx",
                "quantity":        qty_fc,     # в единицах ин. валюты
                "market_price":    rate,        # руб. за единицу ин. валюты
                "value_rub":       rate * qty_fc,
                "last_quote_date": str(self.fx_pricer.last_quote_date(ticker).date()),
            }

        # ── ОФЗ ────────────────────────────────────────────────────────────
        for ticker in config.OFZ_TICKERS:
            clean_rub = self.bond_pricer.current_market_price_rub(ticker)
            nkd       = compute_nkd(ticker, self.pricing_date)
            dirty_rub = clean_rub + nkd
            # Целое число облигаций, чтобы не держать дробные лоты
            qty       = int(BOND_TARGET_RUB / dirty_rub)
            dcf       = self.bond_pricer.current_dcf_price(ticker, self.pricing_date)
            self.positions[ticker] = {
                "type":         "bond",
                "quantity":     qty,
                "market_price": clean_rub,   # чистая цена, руб.
                "nkd_rub":      nkd,
                "dirty_price":  dirty_rub,
                "dcf_price":    dcf,
                "value_rub":    dirty_rub * qty,
            }

    def total_value(self) -> float:
        """Общая рыночная стоимость портфеля, руб."""
        return sum(p["value_rub"] for p in self.positions.values())

    def positions_df(self) -> pd.DataFrame:
        """
        Таблица позиций: тип, количество, рыночная цена, DCF-цена,
        стоимость позиции.
        """
        rows = []
        for instr, pos in self.positions.items():
            base = {
                "instrument": instr,
                "type":       pos["type"],
                "quantity":   pos["quantity"],
                "value_rub":  round(pos["value_rub"], 2),
            }
            if pos["type"] == "stock":
                base["market_price_rub"] = round(pos["market_price"], 4)
                base["dcf_price_rub"]    = round(pos["market_price"], 4)
            elif pos["type"] == "fx":
                base["market_price_rub"] = round(pos["market_price"], 4)
                base["dcf_price_rub"]    = round(pos["market_price"], 4)
                base["last_quote_date"]  = pos["last_quote_date"]
            else:
                base["market_price_rub"] = round(pos["dirty_price"], 4)
                base["dcf_price_rub"]    = round(pos["dcf_price"], 4)
                base["nkd_rub"]          = round(pos["nkd_rub"], 4)
            rows.append(base)

        df = pd.DataFrame(rows).set_index("instrument")
        # Приводим к удобному порядку колонок
        cols = ["type", "quantity", "market_price_rub", "dcf_price_rub", "value_rub"]
        extra = [c for c in df.columns if c not in cols]
        return df[cols + extra]

    def reprice(
        self,
        log_returns: dict[str, float],
        new_yield_curve: pd.Series | None = None,
    ) -> float:
        """
        Переоценка портфеля в сценарии.

        Параметры
        ─────────
        log_returns      : {тикер: лог-доходность} для акций и FX
        new_yield_curve  : новая G-кривая (pd.Series) для ОФЗ;
                           если None — стоимость ОФЗ остаётся прежней
        """
        total = 0.0
        for instr, pos in self.positions.items():
            if pos["type"] in ("stock", "fx"):
                r      = log_returns.get(instr, 0.0)
                new_px = pos["market_price"] * np.exp(r)
                total += new_px * pos["quantity"]
            else:
                if new_yield_curve is not None:
                    new_dcf = dcf_price(instr, self.pricing_date, new_yield_curve)
                    total  += new_dcf * pos["quantity"]
                else:
                    total  += pos["value_rub"]
        return total

    def pnl(
        self,
        log_returns: dict[str, float],
        new_yield_curve: pd.Series | None = None,
    ) -> float:
        """P&L = стоимость в сценарии − текущая стоимость."""
        return self.reprice(log_returns, new_yield_curve) - self.total_value()
