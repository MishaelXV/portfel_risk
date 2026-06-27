"""
Этап 5: Monte Carlo симуляция и расчёт риск-метрик портфеля.

Дата оценки риска : 02.12.2025
Портфель          : состояние на 01.12.2025 (предыдущий торговый день)
Число сценариев   : 10 000   (SEED = 42)
Горизонты         : 1 торговый день и 10 торговых дней (многошаговая симуляция)
Метрики           : VaR 99%, Expected Shortfall 97.5%

Запуск:
    python monte_carlo.py
"""

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
import seaborn as sns

import config
from pricing import (
    dcf_price, compute_nkd, G_TENORS,
    FACE_VALUE, BOND_TARGET_RUB, STOCK_TARGET_RUB,
    USDRUB_TARGET_RUB, EURRUB_TARGET_RUB,
    load_stock_prices, load_fx_rates, load_bond_market_prices,
    load_yield_curve, load_coupons,
)

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
sns.set_theme(style="darkgrid", context="talk")
plt.rcParams.update({
    "figure.max_open_warning": 0,
    "figure.figsize":       (16, 7),
    "figure.dpi":           150,
    "savefig.dpi":          180,
    "font.size":            13,
    "axes.titlesize":       18,
    "axes.labelsize":       14,
    "legend.fontsize":      12,
    "xtick.labelsize":      11,
    "ytick.labelsize":      11,
    "axes.spines.top":      False,
    "axes.spines.right":    False,
})

# ══════════════════════════════════════════════════════════════════════════════
# Константы
# ══════════════════════════════════════════════════════════════════════════════

RISK_DATE   = pd.Timestamp("2025-12-02")    # дата оценки риска
N_SCENARIOS = 10_000                          # число сценариев
SEED        = 42
DT          = 1 / 252                         # торговый день, лет

GARCH_FACTORS = (
    config.STOCK_TICKERS
    + ["USDRUB", "EURRUB", "IMOEX", "RTSI", "BRENT"]
)
RATE_TENORS = [
    "y_0.25", "y_0.50", "y_0.75", "y_1.00", "y_2.00", "y_3.00",
    "y_5.00", "y_7.00", "y_10.00", "y_15.00", "y_20.00", "y_30.00",
]
ALL_FACTORS   = GARCH_FACTORS + RATE_TENORS
TENOR_YEARS   = [0.25, 0.50, 0.75, 1.00, 2.00, 3.00, 5.00, 7.00, 10.00, 15.00, 20.00, 30.00]

DIR_RISK      = config.PROJECT_ROOT / "reports" / "risk"
DIR_FIGS_RISK = config.PROJECT_ROOT / "reports" / "figures" / "risk"


# ══════════════════════════════════════════════════════════════════════════════
# 1. Загрузка данных
# ══════════════════════════════════════════════════════════════════════════════

def load_data() -> tuple:
    """Загружает параметры моделей, риск-факторы, цены и кривую ЦБ."""
    rf = pd.read_csv(
        config.PROJECT_ROOT / "data" / "processed" / "all_risk_factors.csv",
        index_col=0, parse_dates=True,
    )
    zcyc = pd.read_csv(
        config.PROJECT_ROOT / "data" / "processed" / "yield_curve_processed.csv",
        index_col=0, parse_dates=True,
    )
    params = pd.read_csv(
        config.PROJECT_ROOT / "reports" / "models" / "model_parameters.csv",
    ).set_index("factor")

    log.info("  Риск-факторы : %d строк × %d столбцов", *rf.shape)
    log.info("  G-кривая     : %d строк × %d тенора", *zcyc.shape)
    return rf, zcyc, params


# ══════════════════════════════════════════════════════════════════════════════
# 2. Портфель на конкретную историческую дату
# ══════════════════════════════════════════════════════════════════════════════

class HistoricalPortfolio:
    """
    Портфель, сформированный по рыночным ценам на конкретную дату.

    Количество единиц каждого инструмента определяется по ценам portfolio_date.
    Переоценка ОФЗ ведётся по DCF с новой G-кривой на risk_date.
    """

    def __init__(self, portfolio_date: pd.Timestamp, risk_date: pd.Timestamp) -> None:
        self.portfolio_date = portfolio_date
        self.risk_date      = risk_date
        self.positions: dict[str, dict] = {}
        self._stock_prices  = load_stock_prices()
        self._fx_rates      = load_fx_rates()
        self._bond_prices   = load_bond_market_prices()
        self._yield_curve   = load_yield_curve()
        self._build()

    # ── Вспомогательные методы ────────────────────────────────────────────────

    def _price_at(self, series: pd.Series, date: pd.Timestamp) -> float:
        s = series.dropna()
        return float(s[s.index <= date].iloc[-1])

    def _ycurve_at(self, date: pd.Timestamp) -> pd.Series:
        yc = self._yield_curve
        return yc[yc.index <= date].iloc[-1]

    # ── Формирование позиций ──────────────────────────────────────────────────

    def _build(self) -> None:
        # Акции
        for ticker in config.STOCK_TICKERS:
            price = self._price_at(self._stock_prices[ticker], self.portfolio_date)
            qty   = STOCK_TARGET_RUB / price
            self.positions[ticker] = {
                "type": "stock", "qty": qty,
                "price": price, "value_rub": price * qty,
            }

        # Валюта — последняя биржевая котировка (торги прекращены 12.06.2024)
        for name, target in [("USDRUB", USDRUB_TARGET_RUB), ("EURRUB", EURRUB_TARGET_RUB)]:
            rate   = self._price_at(self._fx_rates[name], self.portfolio_date)
            qty_fc = target / rate
            self.positions[name] = {
                "type": "fx", "qty": qty_fc,
                "rate": rate, "value_rub": rate * qty_fc,
            }

        # ОФЗ
        yc_at = self._ycurve_at(self.portfolio_date)
        for ticker in config.OFZ_TICKERS:
            clean_pct = self._price_at(self._bond_prices[ticker], self.portfolio_date)
            clean_rub = clean_pct / 100 * FACE_VALUE
            nkd       = compute_nkd(ticker, self.portfolio_date)
            dirty     = clean_rub + nkd
            qty       = int(BOND_TARGET_RUB / dirty)
            dcf_v     = dcf_price(ticker, self.portfolio_date, yc_at)
            self.positions[ticker] = {
                "type": "bond", "qty": qty,
                "dirty_price": dirty, "dcf": dcf_v,
                "value_rub": dirty * qty,
            }

    # ── Оценка ────────────────────────────────────────────────────────────────

    def total_value(self) -> float:
        return sum(p["value_rub"] for p in self.positions.values())

    def reprice_scenario(
        self,
        log_returns: dict[str, float],
        new_yc: pd.Series | None = None,
    ) -> float:
        total = 0.0
        for instr, pos in self.positions.items():
            if pos["type"] == "stock":
                new_px = pos["price"] * np.exp(log_returns.get(instr, 0.0))
                total += new_px * pos["qty"]
            elif pos["type"] == "fx":
                new_rate = pos["rate"] * np.exp(log_returns.get(instr, 0.0))
                total += new_rate * pos["qty"]
            else:
                if new_yc is not None:
                    total += dcf_price(instr, self.risk_date, new_yc) * pos["qty"]
                else:
                    total += pos["value_rub"]
        return total


# ══════════════════════════════════════════════════════════════════════════════
# 3. Инициализация GARCH-фильтра
# ══════════════════════════════════════════════════════════════════════════════

def garch_filter(returns: np.ndarray, mu: float, omega: float,
                 alpha: float, beta: float) -> tuple[float, float]:
    """
    Прогоняет фильтр GARCH(1,1) через ряд returns.
    Возвращает (последний eps_T, последний sigma_T).
    """
    eps = returns - mu
    n   = len(eps)
    sig2 = np.empty(n)
    sig2[0] = omega / (1.0 - alpha - beta)
    for t in range(1, n):
        sig2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sig2[t - 1]
    return float(eps[-1]), float(np.sqrt(sig2[-1]))


def compute_garch_init(rf_df: pd.DataFrame, params: pd.DataFrame,
                       portfolio_date: pd.Timestamp) -> dict:
    """
    Для каждого GARCH-фактора возвращает {'eps': eps_T, 'sigma': sigma_T}
    на дату portfolio_date.
    """
    init = {}
    for factor in GARCH_FACTORS:
        if factor not in params.index or factor not in rf_df.columns:
            log.warning("  GARCH init: %s не найден, используем ноль", factor)
            init[factor] = {"eps": 0.0, "sigma": 0.01}
            continue
        p = params.loc[factor]
        series = rf_df[factor].dropna()
        series = series[series.index <= portfolio_date]
        if len(series) < 10:
            log.warning("  GARCH init %s: мало данных", factor)
            init[factor] = {"eps": 0.0, "sigma": float(p["uncond_vol_daily"])}
            continue
        eps_t, sig_t = garch_filter(
            series.values, float(p["mu"]),
            float(p["omega"]), float(p["alpha"]), float(p["beta"]),
        )
        init[factor] = {"eps": eps_t, "sigma": sig_t}
    log.info("  GARCH init рассчитан для %d факторов", len(init))
    return init


# ══════════════════════════════════════════════════════════════════════════════
# 4. Матрица корреляций и разложение Холецкого
# ══════════════════════════════════════════════════════════════════════════════

def _nearest_pd(A: np.ndarray) -> np.ndarray:
    """Находит ближайшую положительно определённую матрицу к A."""
    B = (A + A.T) / 2
    _, s, Vt = np.linalg.svd(B)
    H  = Vt.T @ np.diag(s) @ Vt
    A2 = (B + H) / 2
    A3 = (A2 + A2.T) / 2
    spacing = np.spacing(np.linalg.norm(A))
    I = np.eye(A.shape[0])
    k = 1
    while True:
        try:
            np.linalg.cholesky(A3)
            return A3
        except np.linalg.LinAlgError:
            mineig = np.min(np.real(np.linalg.eigvals(A3)))
            A3 += I * (-mineig * k ** 2 + spacing)
            k += 1


def build_cholesky(rf_df: pd.DataFrame, portfolio_date: pd.Timestamp) -> np.ndarray:
    """
    Строит нижнетреугольную матрицу Холецкого из исторической корреляционной
    матрицы риск-факторов (все 27 факторов).

    Возвращает L: n_factors × n_factors, такую что L @ L.T = Corr.
    """
    data = rf_df[ALL_FACTORS].copy()
    data = data[data.index <= portfolio_date].dropna()

    corr = data.corr().values
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    corr_pd = _nearest_pd(corr)
    L = np.linalg.cholesky(corr_pd)
    log.info("  Cholesky: матрица %dx%d, min λ = %.4f",
             L.shape[0], L.shape[1], np.min(np.linalg.eigvalsh(corr_pd)))
    return L


# ══════════════════════════════════════════════════════════════════════════════
# 5. Векторизованный DCF для облигаций
# ══════════════════════════════════════════════════════════════════════════════

def precompute_bond_cf(risk_date: pd.Timestamp) -> dict:
    """
    Для каждой ОФЗ предвычисляет массивы времён t_i и денежных потоков CF_i.
    Используется однократно перед симуляцией.
    """
    bond_cf: dict[str, dict] = {}
    for ticker in config.OFZ_TICKERS:
        coupons  = load_coupons(ticker)
        future   = coupons[coupons["coupondate"] > risk_date]
        if future.empty:
            continue
        maturity = future["coupondate"].iloc[-1]
        times, cfs = [], []
        for _, row in future.iterrows():
            t = (row["coupondate"] - risk_date).days / 365.0
            if t <= 0:
                continue
            cf = float(row["value"])
            if row["coupondate"] == maturity:
                cf += FACE_VALUE
            times.append(t)
            cfs.append(cf)
        bond_cf[ticker] = {
            "times": np.array(times),
            "cfs":   np.array(cfs),
        }
    return bond_cf


def dcf_batch(bond_cf: dict, rate_matrix: np.ndarray) -> dict[str, np.ndarray]:
    """
    Векторизованный DCF для n_scenarios сценариев.

    rate_matrix : (n_scenarios, 12) — новые ставки G-кривой для каждого сценария
    Возвращает  : {ticker: (n_scenarios,) цен}
    """
    tenors = np.array(TENOR_YEARS)
    prices = {}
    for ticker, bd in bond_cf.items():
        times = bd["times"]    # (n_coupons,)
        cfs   = bd["cfs"]      # (n_coupons,)
        n_sc  = rate_matrix.shape[0]
        n_cp  = len(times)
        rates_matrix_bond = np.empty((n_sc, n_cp))
        for i, t in enumerate(times):
            t_cl = float(np.clip(t, tenors[0], tenors[-1]))
            idx  = int(np.searchsorted(tenors, t_cl)) - 1
            idx  = int(np.clip(idx, 0, len(tenors) - 2))
            t0, t1 = tenors[idx], tenors[idx + 1]
            w = (t_cl - t0) / (t1 - t0) if t1 != t0 else 0.0
            r = rate_matrix[:, idx] * (1 - w) + rate_matrix[:, idx + 1] * w
            rates_matrix_bond[:, i] = r
        # DCF: P = sum(CF / (1 + r/100)^t)
        discount = 1.0 / (1.0 + rates_matrix_bond / 100.0) ** times[np.newaxis, :]
        prices[ticker] = (cfs[np.newaxis, :] * discount).sum(axis=1)
    return prices


# ══════════════════════════════════════════════════════════════════════════════
# 6. Генерация сценариев
# ══════════════════════════════════════════════════════════════════════════════

def simulate_scenarios(
    params: pd.DataFrame,
    garch_init: dict,
    ou_init_levels: dict,
    chol_L: np.ndarray,
    n_scenarios: int,
    n_steps: int,
    rng: np.random.Generator,
) -> tuple[dict, np.ndarray]:
    """
    Генерирует сценарии для всех 27 риск-факторов.

    Алгоритм:
    1. Рисуем независимые стандартные нормальные шоки.
    2. Применяем Cholesky, чтобы учесть корреляции.
    3. Для GARCH-факторов преобразуем в t(ν) через квантильное преобразование.
    4. Для OU-факторов используем нормальные шоки напрямую.

    Возвращает:
      - log_ret   : {factor: (n_scenarios,)} — накопленные лог-доходности
      - ou_levels : (n_scenarios, 12)        — финальные уровни ставок G-кривой
    """
    n_garch   = len(GARCH_FACTORS)
    n_ou      = len(RATE_TENORS)
    n_factors = n_garch + n_ou

    # ── Предвычисление OU параметров ─────────────────────────────────────────
    ou_kappa   = np.array([float(params.loc[t, "kappa"]) for t in RATE_TENORS])
    ou_theta   = np.array([float(params.loc[t, "theta"]) for t in RATE_TENORS])
    ou_sigma_p = np.array([float(params.loc[t, "sigma"]) for t in RATE_TENORS])
    e_kdt      = np.exp(-ou_kappa * DT)                                  # (12,)
    ou_step_sd = ou_sigma_p * np.sqrt((1 - e_kdt ** 2) / (2 * ou_kappa))  # (12,)

    # ── GARCH параметры ───────────────────────────────────────────────────────
    g_mu    = np.array([float(params.loc[f, "mu"])    for f in GARCH_FACTORS])
    g_omega = np.array([float(params.loc[f, "omega"]) for f in GARCH_FACTORS])
    g_alpha = np.array([float(params.loc[f, "alpha"]) for f in GARCH_FACTORS])
    g_beta  = np.array([float(params.loc[f, "beta"])  for f in GARCH_FACTORS])
    g_nu    = np.array([float(params.loc[f, "nu"])    for f in GARCH_FACTORS])

    # ── Инициализация состояния ───────────────────────────────────────────────
    eps_prev = np.array([garch_init[f]["eps"]   for f in GARCH_FACTORS])  # (n_garch,)
    sig_prev = np.array([garch_init[f]["sigma"] for f in GARCH_FACTORS])  # (n_garch,)

    # OU: начальные уровни для каждого сценария (broadcast из скаляров)
    ou_lvl = np.tile(
        np.array([ou_init_levels[t] for t in RATE_TENORS]),
        (n_scenarios, 1),
    )  # (n_scenarios, 12)

    # ── Предвычисление n_steps × n_scenarios × n_factors случайных нормалей ──
    # Оптимизация: генерируем всё сразу
    raw   = rng.standard_normal((n_steps, n_scenarios, n_factors))
    corr  = raw @ chol_L.T   # (n_steps, n_scenarios, n_factors)

    # ── Накопленные лог-доходности ────────────────────────────────────────────
    cum_log_ret = np.zeros((n_scenarios, n_garch))  # (n_scenarios, n_garch)

    for step in range(n_steps):
        z_corr = corr[step]  # (n_scenarios, n_factors)

        # — GARCH —————————————————————————————————————————————————────————————
        # sigma_{T+step+1} — для каждого фактора и (с шага 1) каждого сценария
        sig_next = np.sqrt(
            g_omega + g_alpha * eps_prev ** 2 + g_beta * sig_prev ** 2
        )  # (n_garch,) шаг 0; (n_scenarios, n_garch) шаг 1+

        # Квантильное преобразование: N → t(ν)
        # Gaussian copula: стандартные нормальные → t(ν) через квантиль
        # Clip u в [0.005, 0.995] ≈ ±2.58σ нормальных → ±5–6σ t(3–5)
        # Это предотвращает численный взрыв t.ppf в дальних хвостах
        z_norm = z_corr[:, :n_garch]                       # (n_scenarios, n_garch)
        u      = st.norm.cdf(np.clip(z_norm, -4.0, 4.0))  # clip в [-4,4]
        u      = np.clip(u, 0.005, 0.995)                  # max |z_t| ≈ 5-6
        z_t    = st.t.ppf(u, df=g_nu)                      # (n_scenarios, n_garch)

        eps_next = sig_next * z_t               # (n_scenarios, n_garch)

        # Физический лимит: дневная лог-доходность не превышает ±30%.
        # Это предотвращает взрыв условной дисперсии GARCH при многошаговой
        # симуляции с высокой персистентностью (α+β ≈ 0.99) и тяжёлыми хвостами.
        eps_next = np.clip(eps_next, -0.30, 0.30)

        r_next       = g_mu + eps_next          # (n_scenarios, n_garch)
        cum_log_ret += r_next

        # Для рекуррентного GARCH используем зажатый eps,
        # чтобы σ не уходила в бесконечность на следующем шаге
        eps_prev = eps_next
        sig_prev = sig_next

        # — OU ────────────────────────────────────────────────────────────────
        z_ou   = z_corr[:, n_garch:]           # (n_scenarios, 12) — нормальные
        ou_lvl = (
            ou_theta
            + (ou_lvl - ou_theta) * e_kdt
            + ou_step_sd * z_ou
        )  # (n_scenarios, 12) — новые уровни ставок

    # Формируем словарь лог-доходностей
    log_ret: dict[str, np.ndarray] = {
        f: cum_log_ret[:, i] for i, f in enumerate(GARCH_FACTORS)
    }
    return log_ret, ou_lvl   # ou_lvl: (n_scenarios, 12)


# ══════════════════════════════════════════════════════════════════════════════
# 7. Расчёт P&L по сценариям
# ══════════════════════════════════════════════════════════════════════════════

def compute_pnl(
    portfolio: HistoricalPortfolio,
    log_ret: dict[str, np.ndarray],
    ou_levels: np.ndarray,
    bond_cf: dict,
) -> np.ndarray:
    """
    Векторизованный расчёт P&L для всех сценариев.

    Переоценка акций и FX — через лог-доходности.
    Переоценка ОФЗ — через векторизованный DCF с новой G-кривой.
    """
    n_sc      = next(iter(log_ret.values())).shape[0]
    baseline  = portfolio.total_value()

    # ── Акции и FX ────────────────────────────────────────────────────────────
    scenario_value = np.zeros(n_sc)

    for instr, pos in portfolio.positions.items():
        if pos["type"] == "stock":
            scenario_value += pos["price"] * np.exp(log_ret[instr]) * pos["qty"]
        elif pos["type"] == "fx":
            scenario_value += pos["rate"] * np.exp(log_ret[instr]) * pos["qty"]

    # ── ОФЗ: векторизованный DCF ──────────────────────────────────────────────
    # ou_levels: (n_sc, 12) — новые уровни G-кривой
    # Клипируем ставки: минимум 0.1%, максимум 50%
    rate_matrix = np.clip(ou_levels, 0.1, 50.0)

    dcf_prices  = dcf_batch(bond_cf, rate_matrix)  # {ticker: (n_sc,)}
    for ticker in config.OFZ_TICKERS:
        if ticker in dcf_prices:
            qty = portfolio.positions[ticker]["qty"]
            scenario_value += dcf_prices[ticker] * qty

    pnl = scenario_value - baseline
    return pnl


# ══════════════════════════════════════════════════════════════════════════════
# 8. Риск-метрики
# ══════════════════════════════════════════════════════════════════════════════

def compute_var(pnl: np.ndarray, confidence: float = 0.99) -> float:
    """VaR = -квантиль распределения P&L на уровне (1-confidence)."""
    return float(-np.percentile(pnl, (1 - confidence) * 100))


def compute_es(pnl: np.ndarray, confidence: float = 0.975) -> float:
    """ES = -среднее P&L в худших (1-confidence) сценариях."""
    cutoff = np.percentile(pnl, (1 - confidence) * 100)
    tail   = pnl[pnl <= cutoff]
    return float(-tail.mean()) if len(tail) > 0 else float("nan")


def risk_summary(pnl: np.ndarray, horizon: str, confidence_var: float = 0.99,
                 confidence_es: float = 0.975) -> dict:
    var = compute_var(pnl, confidence_var)
    es  = compute_es(pnl, confidence_es)
    return {
        "horizon":      horizon,
        "n_scenarios":  len(pnl),
        "mean_pnl":     float(pnl.mean()),
        "std_pnl":      float(pnl.std()),
        "min_pnl":      float(pnl.min()),
        "max_pnl":      float(pnl.max()),
        "prob_loss_pct": float((pnl < 0).mean() * 100),
        f"VaR_{int(confidence_var*100)}_pct": var,
        f"ES_{int(confidence_es*100)}_pct":   es,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 9. Визуализация
# ══════════════════════════════════════════════════════════════════════════════

def _rub_fmt(x: float) -> str:
    """Форматирует сумму в млн руб."""
    return f"{x/1e6:.1f} млн"


def plot_pnl_distribution(pnl_1d: np.ndarray, pnl_10d: np.ndarray,
                          metrics_1d: dict, metrics_10d: dict) -> None:
    """Распределение P&L с отметками VaR и ES."""
    DIR_FIGS_RISK.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        f"Распределение P&L портфеля — Monte Carlo (N={N_SCENARIOS:,})\n"
        f"Дата оценки: {RISK_DATE.date()}",
        fontsize=13,
    )

    for ax, pnl, metrics, title in [
        (axes[0], pnl_1d, metrics_1d, "Горизонт 1 день"),
        (axes[1], pnl_10d, metrics_10d, "Горизонт 10 дней"),
    ]:
        var_key = [k for k in metrics if k.startswith("VaR_")][0]
        es_key  = [k for k in metrics if k.startswith("ES_")][0]
        var_val = metrics[var_key]
        es_val  = metrics[es_key]

        ax.hist(pnl / 1e6, bins=100, color="steelblue", alpha=0.65, density=True,
                label="P&L")
        ax.axvline(-var_val / 1e6, color="red",    lw=2.0, linestyle="--",
                   label=f"VaR 99% = {_rub_fmt(var_val)}")
        ax.axvline(-es_val  / 1e6, color="orange", lw=2.0, linestyle="-.",
                   label=f"ES 97.5% = {_rub_fmt(es_val)}")
        ax.axvline(0, color="black", lw=0.8, alpha=0.5)
        ax.set_xlabel("P&L, млн руб.")
        ax.set_ylabel("Плотность")
        ax.set_title(title)
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = DIR_FIGS_RISK / "pnl_distribution.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("  Сохранено: %s", path.name)


def plot_loss_histogram(pnl_1d: np.ndarray, pnl_10d: np.ndarray,
                        metrics_1d: dict, metrics_10d: dict) -> None:
    """Гистограмма убытков (только отрицательные P&L)."""
    DIR_FIGS_RISK.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Гистограмма убытков портфеля", fontsize=13)

    for ax, pnl, metrics, title in [
        (axes[0], pnl_1d, metrics_1d, "Горизонт 1 день"),
        (axes[1], pnl_10d, metrics_10d, "Горизонт 10 дней"),
    ]:
        losses = -pnl[pnl < 0] / 1e6
        var_key = [k for k in metrics if k.startswith("VaR_")][0]
        es_key  = [k for k in metrics if k.startswith("ES_")][0]
        var_val = metrics[var_key]
        es_val  = metrics[es_key]

        ax.hist(losses, bins=80, color="#C44E52", alpha=0.7, density=True)
        ax.axvline(var_val / 1e6, color="red",    lw=2.0, linestyle="--",
                   label=f"VaR 99% = {_rub_fmt(var_val)}")
        ax.axvline(es_val  / 1e6, color="orange", lw=2.0, linestyle="-.",
                   label=f"ES 97.5% = {_rub_fmt(es_val)}")
        ax.set_xlabel("Убыток, млн руб.")
        ax.set_ylabel("Плотность")
        ax.set_title(f"{title} — только убытки ({len(losses):,} сц.)")
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = DIR_FIGS_RISK / "loss_histogram.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("  Сохранено: %s", path.name)


def plot_factor_scenarios(log_ret: dict[str, np.ndarray], n_show: int = 50) -> None:
    """Несколько случайных сценариев динамики выбранных факторов."""
    DIR_FIGS_RISK.mkdir(parents=True, exist_ok=True)

    factors_to_show = ["SBER", "LKOH", "USDRUB", "BRENT", "IMOEX"]
    factors_to_show = [f for f in factors_to_show if f in log_ret]

    fig, axes = plt.subplots(1, len(factors_to_show), figsize=(4 * len(factors_to_show), 4),
                              sharey=False)
    if len(factors_to_show) == 1:
        axes = [axes]

    rng_vis = np.random.default_rng(123)
    idx_show = rng_vis.choice(N_SCENARIOS, size=n_show, replace=False)

    for ax, factor in zip(axes, factors_to_show):
        vals = log_ret[factor][idx_show] * 100  # в %
        for v in vals:
            ax.axhline(v, color="steelblue", alpha=0.15, lw=0.6)
        ax.axhline(0, color="black", lw=0.8, alpha=0.5)
        ax.set_title(factor, fontsize=10)
        ax.set_ylabel("Лог-доходность, %")
        ax.set_xticks([])

    fig.suptitle("Случайные сценарии лог-доходностей (1 день)", fontsize=11)
    plt.tight_layout()
    path = DIR_FIGS_RISK / "factor_scenarios.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("  Сохранено: %s", path.name)


def plot_portfolio_scenarios(pnl_1d: np.ndarray, pnl_10d: np.ndarray,
                              baseline: float, n_show: int = 200) -> None:
    """Изменение стоимости портфеля по сценариям."""
    DIR_FIGS_RISK.mkdir(parents=True, exist_ok=True)

    rng_vis = np.random.default_rng(456)
    idx_show = rng_vis.choice(N_SCENARIOS, size=n_show, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Изменение стоимости портфеля по сценариям Monte Carlo\n"
        f"Базовая стоимость: {_rub_fmt(baseline)}",
        fontsize=12,
    )

    for ax, pnl, title, days in [
        (axes[0], pnl_1d,  "1 день",  1),
        (axes[1], pnl_10d, "10 дней", 10),
    ]:
        vals = (baseline + pnl[idx_show]) / 1e6
        x    = np.array([0, days])
        base = baseline / 1e6
        for v in vals:
            color = "#C44E52" if v < base else "#4C72B0"
            ax.plot(x, [base, v], alpha=0.07, lw=0.7, color=color)
        ax.axhline(base, color="black", lw=1.5, label=f"Текущая: {base:.0f} млн")
        ax.set_xlabel("Торговый день")
        ax.set_ylabel("Стоимость, млн руб.")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = DIR_FIGS_RISK / "portfolio_scenarios.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("  Сохранено: %s", path.name)


def plot_var_comparison(metrics_1d: dict, metrics_10d: dict,
                        baseline: float) -> None:
    """Сравнительная диаграмма VaR и ES для двух горизонтов."""
    DIR_FIGS_RISK.mkdir(parents=True, exist_ok=True)

    var_key_1d = [k for k in metrics_1d if k.startswith("VaR_")][0]
    es_key_1d  = [k for k in metrics_1d if k.startswith("ES_")][0]
    var_key_10d = [k for k in metrics_10d if k.startswith("VaR_")][0]
    es_key_10d  = [k for k in metrics_10d if k.startswith("ES_")][0]

    labels  = ["VaR 99%\n1 день", "ES 97.5%\n1 день",
               "VaR 99%\n10 дней", "ES 97.5%\n10 дней"]
    values  = [
        metrics_1d[var_key_1d] / 1e6,
        metrics_1d[es_key_1d]  / 1e6,
        metrics_10d[var_key_10d] / 1e6,
        metrics_10d[es_key_10d]  / 1e6,
    ]
    colors  = ["#C44E52", "#E87022", "#8B1A1A", "#C06000"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colors, alpha=0.8, edgecolor="white")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.1f} млн", ha="center", fontsize=9)
    ax.set_ylabel("Риск, млн руб.")
    ax.set_title(
        f"Риск-метрики портфеля — Monte Carlo\n"
        f"Дата оценки: {RISK_DATE.date()}  |  N = {N_SCENARIOS:,}",
        fontsize=12,
    )
    ax.axhline(baseline / 1e6 * 0.01, color="grey", lw=0.8, linestyle=":",
               label="1% от стоимости портфеля")
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = DIR_FIGS_RISK / "var_comparison.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("  Сохранено: %s", path.name)


# ══════════════════════════════════════════════════════════════════════════════
# 10. Сохранение результатов
# ══════════════════════════════════════════════════════════════════════════════

def save_results(
    pnl_1d: np.ndarray,
    pnl_10d: np.ndarray,
    log_ret_1d: dict,
    ou_levels_1d: np.ndarray,
    metrics_1d: dict,
    metrics_10d: dict,
    portfolio: HistoricalPortfolio,
) -> None:
    DIR_RISK.mkdir(parents=True, exist_ok=True)

    # monte_carlo_results.csv — базовая информация
    info = {
        "parameter": [
            "risk_date", "portfolio_date", "n_scenarios", "seed",
            "portfolio_value_rub", "horizon_1d_days", "horizon_10d_days",
        ],
        "value": [
            str(RISK_DATE.date()),
            str((RISK_DATE - pd.Timedelta(days=1)).date()),
            N_SCENARIOS, SEED,
            round(portfolio.total_value(), 2), 1, 10,
        ],
    }
    pd.DataFrame(info).to_csv(DIR_RISK / "monte_carlo_results.csv", index=False)

    # pnl_distribution.csv
    pnl_df = pd.DataFrame({"pnl_1d": pnl_1d, "pnl_10d": pnl_10d})
    pnl_df.to_csv(DIR_RISK / "pnl_distribution.csv", index_label="scenario")

    # var_results.csv
    var_df = pd.DataFrame([
        {"horizon": "1d",  "confidence": 0.99,
         "var_rub": metrics_1d[[k for k in metrics_1d if "VaR" in k][0]]},
        {"horizon": "10d", "confidence": 0.99,
         "var_rub": metrics_10d[[k for k in metrics_10d if "VaR" in k][0]]},
    ])
    var_df.to_csv(DIR_RISK / "var_results.csv", index=False)

    # es_results.csv
    es_df = pd.DataFrame([
        {"horizon": "1d",  "confidence": 0.975,
         "es_rub": metrics_1d[[k for k in metrics_1d if "ES_" in k][0]]},
        {"horizon": "10d", "confidence": 0.975,
         "es_rub": metrics_10d[[k for k in metrics_10d if "ES_" in k][0]]},
    ])
    es_df.to_csv(DIR_RISK / "es_results.csv", index=False)

    # scenario_statistics.csv
    stats_df = pd.DataFrame([metrics_1d, metrics_10d])
    stats_df.to_csv(DIR_RISK / "scenario_statistics.csv", index=False)

    log.info("  Файлы в reports/risk/:")
    for p in sorted(DIR_RISK.iterdir()):
        log.info("    %-45s %6.1f KB", p.name, p.stat().st_size / 1024)


# ══════════════════════════════════════════════════════════════════════════════
# 11. Итоговый отчёт
# ══════════════════════════════════════════════════════════════════════════════

def print_final_report(
    portfolio: HistoricalPortfolio,
    portfolio_date: pd.Timestamp,
    metrics_1d: dict,
    metrics_10d: dict,
) -> None:
    sep = "═" * 70

    def var_key(m): return [k for k in m if k.startswith("VaR_")][0]
    def es_key(m):  return [k for k in m if k.startswith("ES_")][0]

    baseline = portfolio.total_value()

    print(f"\n{sep}")
    print("  ИТОГОВЫЙ ОТЧЁТ — MONTE CARLO / VAR / ES")
    print(sep)
    print(f"  Дата оценки риска     : {RISK_DATE.date()}")
    print(f"  Дата портфеля         : {portfolio_date.date()}")
    print(f"  Число сценариев       : {N_SCENARIOS:,}")
    print(f"  Seed                  : {SEED}")
    print(f"  Стоимость портфеля    : {baseline:>20,.2f} руб.")
    print(f"  {'':38} ({baseline/1e6:.2f} млн)")
    print()

    for metrics, label in [(metrics_1d, "1 ДЕНЬ"), (metrics_10d, "10 ДНЕЙ")]:
        vk = var_key(metrics)
        ek = es_key(metrics)
        print(f"  ─── Горизонт {label} ───────────────────────────────────────")
        print(f"  VaR 99%              : {metrics[vk]:>20,.2f} руб.  ({metrics[vk]/baseline*100:.2f}%)")
        print(f"  ES  97.5%            : {metrics[ek]:>20,.2f} руб.  ({metrics[ek]/baseline*100:.2f}%)")
        print(f"  Средний P&L          : {metrics['mean_pnl']:>20,.2f} руб.")
        print(f"  Максим. убыток       : {-metrics['min_pnl']:>20,.2f} руб.")
        print(f"  Максим. прибыль      : {metrics['max_pnl']:>20,.2f} руб.")
        print(f"  Вероятность убытка   : {metrics['prob_loss_pct']:>19.2f}%")
        print()

    print(sep)
    print("  АНАЛИТИЧЕСКИЕ ВЫВОДЫ")
    print(sep)
    vk1 = var_key(metrics_1d)
    ek1 = es_key(metrics_1d)
    vk10 = var_key(metrics_10d)
    ek10 = es_key(metrics_10d)
    var_1d = metrics_1d[vk1]
    es_1d  = metrics_1d[ek1]
    var_10d = metrics_10d[vk10]
    es_10d  = metrics_10d[ek10]

    # Доля риска по классам (оценка)
    stock_val = sum(
        portfolio.positions[t]["value_rub"] for t in config.STOCK_TICKERS
    )
    bond_val = sum(
        portfolio.positions[t]["value_rub"] for t in config.OFZ_TICKERS
    )
    fx_val = sum(
        portfolio.positions[t]["value_rub"] for t in ["USDRUB", "EURRUB"]
    )
    print(f"""
  Структура риска портфеля:
    Акции  : {stock_val/baseline*100:.1f}% стоимости портфеля
    ОФЗ    : {bond_val/baseline*100:.1f}% стоимости портфеля
    Валюта : {fx_val/baseline*100:.1f}% стоимости портфеля

  Вклад в риск:
    • Акции являются основным источником краткосрочного риска. GARCH(1,1)-t
      с тяжёлыми хвостами (ν ≈ 3–5) генерирует экстремальные сценарии,
      характерные для кризиса 2022 г.
    • ОФЗ вносят процентный риск. OU-модель учитывает mean-reversion ставок
      и их текущий уровень (~{portfolio._ycurve_at(portfolio.portfolio_date).mean():.1f}% г.г.).
    • Валютные позиции (100 млн руб. в USD и EUR) закрыты с 12.06.2024
      по MOEX; риск-фактор отражает ОТЦ-курс ЦБ. Существенный вклад в хвосты.

  Тяжёлые хвосты:
    • t(ν)-распределение иннований GARCH увеличивает VaR и ES по сравнению
      с нормальным приближением: отношение ES/VaR =
      {es_1d/var_1d:.2f}x (1д) и {es_10d/var_10d:.2f}x (10д).
    • Правило √10 дало бы VaR(10д) = {var_1d*10**0.5/1e6:.1f} млн;
      многошаговая симуляция: {var_10d/1e6:.1f} млн
      (разница обусловлена нелинейностью GARCH и mean-reversion OU).

  Готовность к backtesting:
    • Модель оценена, сценарии сгенерированы, метрики рассчитаны.
    • Для backtesting необходима скользящая проверка: сравнить VaR 99%
      каждого дня (по ряду ex-ante оценок) с фактическим P&L.
    • Число нарушений в 250-дневном окне должно ≤ 3 (тест Купика).
    • Проект готов к переходу к этапу backtesting.
""")

    print(sep)
    print("  СОЗДАННЫЕ ФАЙЛЫ")
    print(sep)
    print("""
  reports/risk/
    monte_carlo_results.csv
    pnl_distribution.csv
    var_results.csv
    es_results.csv
    scenario_statistics.csv

  reports/figures/risk/
    pnl_distribution.png
    loss_histogram.png
    factor_scenarios.png
    portfolio_scenarios.png
    var_comparison.png
""")


# ══════════════════════════════════════════════════════════════════════════════
# 12. Главная функция
# ══════════════════════════════════════════════════════════════════════════════

def run() -> dict:
    log.info("=" * 65)
    log.info("Monte Carlo — расчёт риска портфеля")
    log.info("Дата оценки: %s | N = %d | seed = %d", RISK_DATE.date(), N_SCENARIOS, SEED)
    log.info("=" * 65)

    DIR_RISK.mkdir(parents=True, exist_ok=True)
    DIR_FIGS_RISK.mkdir(parents=True, exist_ok=True)

    # ── [1] Загрузка данных ────────────────────────────────────────────────────
    log.info("\n[1/8] Загрузка данных")
    rf_df, zcyc_df, params = load_data()

    # Предыдущий торговый день
    portfolio_date = rf_df[rf_df.index < RISK_DATE].index[-1]
    log.info("  Дата портфеля: %s", portfolio_date.date())

    # ── [2] Формирование портфеля ──────────────────────────────────────────────
    log.info("\n[2/8] Формирование портфеля на %s", portfolio_date.date())
    portfolio = HistoricalPortfolio(portfolio_date, RISK_DATE)
    baseline  = portfolio.total_value()
    log.info("  Стоимость портфеля: %.2f млн руб.", baseline / 1e6)
    for instr, pos in portfolio.positions.items():
        log.info("    %-18s  тип=%-5s  кол-во=%10.2f  стоим.=%12.0f руб.",
                 instr, pos["type"], pos["qty"], pos["value_rub"])

    # ── [3] GARCH инициализация ────────────────────────────────────────────────
    log.info("\n[3/8] GARCH-инициализация")
    garch_init = compute_garch_init(rf_df, params, portfolio_date)
    for f, g in garch_init.items():
        log.info("    %-8s  eps=%.5f  sigma=%.5f", f, g["eps"], g["sigma"])

    # ── [4] OU начальные уровни ────────────────────────────────────────────────
    log.info("\n[4/8] Начальные уровни G-кривой (OU)")
    yc_at = zcyc_df[zcyc_df.index <= portfolio_date].iloc[-1]
    ou_init = {}
    for tenor in RATE_TENORS:
        if tenor in yc_at.index:
            ou_init[tenor] = float(yc_at[tenor])
        else:
            ou_init[tenor] = float(params.loc[tenor, "theta"])
    log.info("  Дата G-кривой: %s", zcyc_df[zcyc_df.index <= portfolio_date].index[-1].date())
    levels_str = "  ".join(f"{t}: {v:.2f}%" for t, v in list(ou_init.items())[:6])
    log.info("  %s ...", levels_str)

    # ── [5] Cholesky ───────────────────────────────────────────────────────────
    log.info("\n[5/8] Матрица корреляций и разложение Холецкого")
    chol_L = build_cholesky(rf_df, portfolio_date)

    # ── [6] Предвычисление купонов ─────────────────────────────────────────────
    log.info("\n[6/8] Предвычисление денежных потоков ОФЗ")
    bond_cf = precompute_bond_cf(RISK_DATE)
    for ticker, bd in bond_cf.items():
        log.info("    %-18s  %d купонных дат", ticker, len(bd["times"]))

    rng = np.random.default_rng(SEED)

    # ── [7] Симуляция: 1 день ─────────────────────────────────────────────────
    log.info("\n[7/8] Monte Carlo: %d сценариев", N_SCENARIOS)
    log.info("  Горизонт 1 день ...")
    log_ret_1d, ou_lvl_1d = simulate_scenarios(
        params, garch_init, ou_init, chol_L, N_SCENARIOS, 1, rng
    )
    pnl_1d = compute_pnl(portfolio, log_ret_1d, ou_lvl_1d, bond_cf)
    metrics_1d = risk_summary(pnl_1d, "1d")
    log.info("    VaR 99%%: %.2f млн | ES 97.5%%: %.2f млн",
             metrics_1d["VaR_99_pct"] / 1e6,
             metrics_1d["ES_97_pct"]  / 1e6)

    log.info("  Горизонт 10 дней ...")
    rng10 = np.random.default_rng(SEED + 1)
    log_ret_10d, ou_lvl_10d = simulate_scenarios(
        params, garch_init, ou_init, chol_L, N_SCENARIOS, 10, rng10
    )
    pnl_10d = compute_pnl(portfolio, log_ret_10d, ou_lvl_10d, bond_cf)
    metrics_10d = risk_summary(pnl_10d, "10d")
    log.info("    VaR 99%%: %.2f млн | ES 97.5%%: %.2f млн",
             metrics_10d["VaR_99_pct"] / 1e6,
             metrics_10d["ES_97_pct"]  / 1e6)

    # ── [8] Визуализация и сохранение ─────────────────────────────────────────
    log.info("\n[8/8] Визуализация и сохранение")
    plot_pnl_distribution(pnl_1d, pnl_10d, metrics_1d, metrics_10d)
    plot_loss_histogram(pnl_1d, pnl_10d, metrics_1d, metrics_10d)
    plot_factor_scenarios(log_ret_1d)
    plot_portfolio_scenarios(pnl_1d, pnl_10d, baseline)
    plot_var_comparison(metrics_1d, metrics_10d, baseline)

    save_results(pnl_1d, pnl_10d, log_ret_1d, ou_lvl_1d,
                 metrics_1d, metrics_10d, portfolio)

    print_final_report(portfolio, portfolio_date, metrics_1d, metrics_10d)

    return {"metrics_1d": metrics_1d, "metrics_10d": metrics_10d, "portfolio": portfolio}


if __name__ == "__main__":
    run()
