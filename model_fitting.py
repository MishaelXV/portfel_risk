"""
Этап 4: Выбор и оценка стохастических моделей динамики риск-факторов.

Стохастические модели
─────────────────────
GARCH(1,1) с t-инновациями — для акций, индексов, валют и нефти Brent
    r_t = μ + ε_t
    ε_t = σ_t · z_t,   z_t ~ t(ν)
    σ_t² = ω + α·ε_{t-1}² + β·σ_{t-1}²

    Обоснование:
    • Все ряды показали тяжёлые хвосты (excess kurtosis 2–1200) — кризис 2022 г.
    • Нормальное распределение отвергнуто всеми тремя тестами (Jarque-Bera, S-W, A-D).
    • t(ν)-инновации вместо N(0,1) гибко подстраивают «толщину» хвостов через ν.
    • GBM (постоянная σ) и Random Walk не учитывают кластеризацию волатильности.
    • GARCH(1,1) — минимальная модель для захвата ARCH-эффекта.

Ornstein-Uhlenbeck (Vasicek) — для процентных ставок
    dr = κ(θ − r)dt + σ·dW_t

    Обоснование:
    • Процентные ставки возвращаются к долгосрочному равновесному уровню (mean-reversion).
    • ADF/KPSS подтвердили стационарность рядов ставок.
    • OU — простейшая модель с mean-reversion; Vasicek — её применение к ставкам.
    • Подгонка по точным датам публикации ЦБ РФ (не ffill-дням).

Оценка: метод максимального правдоподобия (MLE) через scipy.optimize.

Выходные данные:
    reports/models/      — таблицы параметров, LL, AIC, BIC, диагностики
    reports/figures/models/ — графики

Запуск:
    python model_fitting.py
"""

import logging
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
import seaborn as sns
from scipy.optimize import minimize
from scipy.special import gammaln
from statsmodels.stats.diagnostic import acorr_ljungbox

import config

# ── Логирование ──────────────────────────────────────────────────────────────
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

# ── Пути ─────────────────────────────────────────────────────────────────────
MODELS_DIR = config.PROJECT_ROOT / "reports" / "models"
FIGS_DIR   = config.PROJECT_ROOT / "reports" / "figures" / "models"

# ── Группы риск-факторов ─────────────────────────────────────────────────────
GARCH_GROUPS = {
    "stocks":  ["SBER", "GAZP", "LKOH", "NVTK", "MGNT",
                "PLZL", "ROSN", "GMKN", "TATN", "PHOR"],
    "fx":      ["USDRUB", "EURRUB"],
    "indices": ["IMOEX", "RTSI"],
    "brent":   ["BRENT"],
}

RATE_TENORS = [
    "y_0.25", "y_0.50", "y_0.75", "y_1.00", "y_2.00", "y_3.00",
    "y_5.00", "y_7.00", "y_10.00", "y_15.00", "y_20.00", "y_30.00",
]


# ══════════════════════════════════════════════════════════════════════════════
# GARCH(1,1) с t-инновациями: MLE
# ══════════════════════════════════════════════════════════════════════════════

def _garch11_t_nll(params: np.ndarray, r: np.ndarray) -> float:
    """
    Отрицательное лог-правдоподобие GARCH(1,1) с t-инновациями.

    Параметры: [mu, omega, alpha, beta, nu]

    Лог-правдоподобие одного наблюдения (t-распределение, масштабированное σ_t):
        ll_t = ln Γ((ν+1)/2) - ln Γ(ν/2) - ½ ln[π(ν−2)]
               − ½ ln σ_t² − (ν+1)/2 · ln[1 + ε_t² / ((ν−2)·σ_t²)]
    """
    mu, omega, alpha, beta, nu = params

    # Ограничения на параметры (возвращаем большое число при нарушении)
    if omega <= 0 or alpha < 0 or beta < 0 or nu <= 2.0 or alpha + beta >= 1.0:
        return 1e10

    eps = r - mu
    n   = len(eps)

    # Начальная условная дисперсия = безусловная дисперсия модели
    uncond_var = omega / (1.0 - alpha - beta)
    sigma2 = np.empty(n)
    sigma2[0] = uncond_var
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]

    lc = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = (lc
              - 0.5 * np.log(sigma2)
              - (nu + 1) / 2 * np.log(1.0 + eps ** 2 / ((nu - 2) * sigma2)))

    # Пропускаем первое наблюдение (σ²_0 — безусловная дисперсия, не модельная)
    total = np.sum(ll[1:])
    return -float(total) if np.isfinite(total) else 1e10


def _compute_garch_series(r: np.ndarray, mu: float, omega: float,
                           alpha: float, beta: float) -> tuple:
    """Вычисляет ε_t, σ²_t, σ_t, z_t для оценённых параметров."""
    eps    = r - mu
    n      = len(eps)
    sigma2 = np.empty(n)
    sigma2[0] = omega / (1.0 - alpha - beta)
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
    sigma = np.sqrt(sigma2)
    z_std = eps / sigma
    return eps, sigma2, sigma, z_std


def fit_garch11_t(name: str, series: pd.Series) -> dict:
    """
    Оценивает GARCH(1,1) с t-инновациями методом MLE.

    Использует несколько стартовых точек для надёжности сходимости.
    Возвращает словарь с параметрами, информационными критериями и остатками.
    """
    r   = series.dropna().values.astype(float)
    n   = len(r)
    v0  = float(np.var(r, ddof=1))

    bounds = [
        (None, None),     # mu  — без ограничений
        (1e-10, None),    # omega > 0
        (1e-6, 0.45),     # alpha ∈ (0, 0.45)
        (1e-6, 0.999),    # beta  ∈ (0, 0.999)
        (2.05, 50.0),     # nu > 2
    ]
    constr = {"type": "ineq", "fun": lambda p: 0.9999 - p[2] - p[3]}

    best_nll, best_x, best_ok = np.inf, None, False

    # Сетка стартовых значений
    for alpha0 in [0.05, 0.10, 0.15]:
        for beta0 in [0.80, 0.85, 0.90]:
            for nu0 in [4.0, 7.0, 15.0]:
                x0 = [float(np.mean(r)), v0 * 0.05, alpha0, beta0, nu0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = minimize(
                        _garch11_t_nll, x0, args=(r,),
                        method="SLSQP",
                        bounds=bounds,
                        constraints=constr,
                        options={"maxiter": 2000, "ftol": 1e-10},
                    )
                if res.fun < best_nll:
                    best_nll, best_x, best_ok = res.fun, res.x, res.success

    mu, omega, alpha, beta, nu = best_x
    eps, sigma2, sigma, z_std = _compute_garch_series(r, mu, omega, alpha, beta)

    k      = 5
    loglik = -best_nll
    aic    = -2 * loglik + 2 * k
    bic    = -2 * loglik + k * np.log(n)

    uncond_var = omega / (1.0 - alpha - beta)

    return {
        "name":              name,
        "model":             "GARCH(1,1)-t",
        "group":             next((g for g, t in GARCH_GROUPS.items() if name in t), "other"),
        # Параметры
        "mu":                mu,
        "omega":             omega,
        "alpha":             alpha,
        "beta":              beta,
        "nu":                nu,
        "persistence":       alpha + beta,
        "uncond_vol_daily":  float(np.sqrt(uncond_var)),
        "uncond_vol_annual": float(np.sqrt(uncond_var * 252)),
        # Качество подгонки
        "loglik":            loglik,
        "aic":               aic,
        "bic":               bic,
        "n_obs":             n,
        "n_params":          k,
        "converged":         best_ok,
        # Ряды для диагностики и графиков
        "index":             series.dropna().index,
        "returns":           r,
        "sigma":             sigma,
        "sigma2":            sigma2,
        "eps":               eps,
        "z_std":             z_std,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Ornstein-Uhlenbeck (Vasicek): MLE по уровням ставок
# ══════════════════════════════════════════════════════════════════════════════

def _ou_nll(params: np.ndarray, r: np.ndarray, dt: np.ndarray) -> float:
    """
    Отрицательное лог-правдоподобие OU-процесса с переменным шагом времени.

    Точное условное распределение (переходное) OU-процесса:
        r_t | r_{t-1} ~ N(μ_t, V_t)
        μ_t = θ + (r_{t-1} − θ) · e^{−κ·Δt_i}
        V_t = σ² · (1 − e^{−2κ·Δt_i}) / (2κ)

    params = [kappa, theta, sigma]
    dt     = интервалы времени между наблюдениями (в годах)
    """
    kappa, theta, sigma = params
    if kappa <= 0 or sigma <= 0:
        return 1e10

    e_kdt = np.exp(-kappa * dt)
    var_t = sigma ** 2 * (1.0 - e_kdt ** 2) / (2.0 * kappa)
    if np.any(var_t <= 0):
        return 1e10

    mu_t  = theta + (r[:-1] - theta) * e_kdt
    innov = r[1:] - mu_t
    ll    = -0.5 * np.log(2 * np.pi * var_t) - innov ** 2 / (2.0 * var_t)

    total = np.sum(ll)
    return -float(total) if np.isfinite(total) else 1e10


def fit_ou(name: str, levels: pd.Series) -> dict | None:
    """
    Оценивает параметры OU-процесса методом MLE.

    Использует только даты реальных публикаций G-кривой ЦБ РФ
    (отфильтровывает дни forward-fill, где значение не изменилось).
    Временные интервалы dt_i вычисляются точно между публикациями.

    Возвращает словарь с параметрами и диагностикой, или None при ошибке.
    """
    s = levels.dropna()

    # Оставляем только «реальные» наблюдения: ставка изменилась относительно предыдущего дня
    changed = s != s.shift(1)
    s = s[changed | (s.index == s.index[0])]

    r = s.values.astype(float)
    n = len(r)

    if n < 20:
        log.warning(f"  {name}: только {n} наблюдений после фильтрации — пропускаем")
        return None

    # Точные интервалы времени между последовательными публикациями (в годах)
    dt = np.diff(s.index.map(pd.Timestamp.toordinal).values) / 365.0

    # Начальные значения из метода моментов
    theta0  = float(np.mean(r))
    sigma0  = float(np.std(np.diff(r)) / np.sqrt(float(np.mean(dt))))
    kappa0  = 1.0

    bounds = [(1e-4, 300.0), (None, None), (1e-6, None)]

    best_nll, best_x, best_ok = np.inf, None, False
    for kappa_init in [0.05, 0.5, 2.0, 10.0, 50.0, 100.0]:
        x0 = [kappa_init, theta0, max(sigma0, 0.01)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                _ou_nll, x0, args=(r, dt),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 2000, "ftol": 1e-10},
            )
        if res.fun < best_nll:
            best_nll, best_x, best_ok = res.fun, res.x, res.success

    kappa, theta, sigma = best_x

    # Стандартизированные остатки
    e_kdt = np.exp(-kappa * dt)
    var_t = sigma ** 2 * (1.0 - e_kdt ** 2) / (2.0 * kappa)
    mu_t  = theta + (r[:-1] - theta) * e_kdt
    innov = r[1:] - mu_t
    z_std = innov / np.sqrt(var_t)

    halflife_years = np.log(2) / kappa
    halflife_days  = halflife_years * 252

    k      = 3
    loglik = -best_nll
    aic    = -2 * loglik + 2 * k
    bic    = -2 * loglik + k * np.log(n - 1)

    return {
        "name":           name,
        "model":          "Ornstein-Uhlenbeck",
        "group":          "rates",
        # Параметры
        "kappa":          kappa,
        "theta":          theta,     # равновесный уровень (% г.г.)
        "sigma":          sigma,     # диффузионная σ (% в год^{0.5} · год^{−0.5} = % г.г. / √год)
        "sigma_eq":       sigma / np.sqrt(2 * kappa),  # стационарное std
        "halflife_years": halflife_years,
        "halflife_days":  halflife_days,
        # Качество подгонки
        "loglik":         loglik,
        "aic":            aic,
        "bic":            bic,
        "n_obs":          n - 1,
        "n_params":       k,
        "converged":      best_ok,
        # Ряды для диагностики и графиков
        "levels_index":   s.index,
        "levels":         r,
        "mu_t":           mu_t,
        "var_t":          var_t,
        "innov":          innov,
        "z_std":          z_std,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Диагностика моделей
# ══════════════════════════════════════════════════════════════════════════════

def diagnose(fit: dict) -> dict:
    """
    Стандартная диагностика по стандартизированным остаткам z_t:
      • базовая статистика z_t
      • Ljung-Box тест на автокорреляцию z_t (лаги 10 и 20)
      • Ljung-Box тест на автокорреляцию z_t² (только для GARCH — проверка ARCH-эффекта)
      • Тест Жарка-Бера на нормальность z_t
    """
    z       = fit["z_std"]
    z_clean = z[np.isfinite(z)]
    model   = fit["model"]

    diag = {
        "name":   fit["name"],
        "model":  model,
        "z_mean": float(np.mean(z_clean)),
        "z_std":  float(np.std(z_clean, ddof=1)),
        "z_skew": float(st.skew(z_clean)),
        "z_kurt": float(st.kurtosis(z_clean)),   # excess kurtosis
    }

    # Ljung-Box на z_t: проверка автокорреляции остатков
    try:
        lb_z = acorr_ljungbox(z_clean, lags=[10, 20], return_df=True)
        diag["lb_z_p10"]  = float(lb_z["lb_pvalue"].iloc[0])
        diag["lb_z_p20"]  = float(lb_z["lb_pvalue"].iloc[1])
        diag["lb_z_ok"]   = bool(diag["lb_z_p10"] > 0.05)
    except Exception:
        diag.update({"lb_z_p10": np.nan, "lb_z_p20": np.nan, "lb_z_ok": np.nan})

    # Ljung-Box на z_t²: проверка остаточной условной гетероскедастичности
    if "GARCH" in model:
        try:
            lb_z2 = acorr_ljungbox(z_clean ** 2, lags=[10, 20], return_df=True)
            diag["lb_z2_p10"]    = float(lb_z2["lb_pvalue"].iloc[0])
            diag["lb_z2_p20"]    = float(lb_z2["lb_pvalue"].iloc[1])
            diag["arch_removed"] = bool(diag["lb_z2_p10"] > 0.05)
        except Exception:
            diag.update({"lb_z2_p10": np.nan, "lb_z2_p20": np.nan, "arch_removed": np.nan})

    # Тест Жарка-Бера на нормальность z_t
    try:
        jb_stat, jb_pval = st.jarque_bera(z_clean)
        diag["jb_stat"]  = float(jb_stat)
        diag["jb_pval"]  = float(jb_pval)
        diag["jb_normal"] = bool(jb_pval > 0.05)
    except Exception:
        diag.update({"jb_stat": np.nan, "jb_pval": np.nan, "jb_normal": np.nan})

    return diag


# ══════════════════════════════════════════════════════════════════════════════
# Визуализация: GARCH
# ══════════════════════════════════════════════════════════════════════════════

def plot_garch_group(fits: list, group_name: str) -> None:
    """
    Для каждого фактора показывает:
      • Ряд доходностей r_t с условной полосой ±2σ_t (оранжевая)
      • Стандартизированные остатки z_t с горизонталями ±3
    """
    n     = len(fits)
    ncols = 2
    nrows = n

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.8 * nrows), squeeze=False)

    for i, fit in enumerate(fits):
        idx   = fit["index"]
        ret   = fit["returns"]
        sigma = fit["sigma"]
        z     = fit["z_std"]

        # Доходности с полосой волатильности
        ax = axes[i, 0]
        ax.plot(idx, ret, alpha=0.5, lw=0.6, color="steelblue")
        ax.fill_between(idx, -2 * sigma, 2 * sigma,
                        alpha=0.25, color="orange", label="±2σ_t")
        ax.axhline(0, lw=0.5, color="black")
        ax.set_title(f"{fit['name']}: доходности + условная σ", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_tick_params(rotation=25)
        ax.legend(fontsize=6)

        # Стандартизированные остатки
        ax = axes[i, 1]
        ax.plot(idx, z, alpha=0.5, lw=0.6, color="purple")
        ax.axhline(0, lw=0.5, color="black")
        ax.axhline(3,  lw=0.8, color="red", linestyle="--", alpha=0.6)
        ax.axhline(-3, lw=0.8, color="red", linestyle="--", alpha=0.6)
        ax.set_title(f"{fit['name']}: стандарт. остатки z_t", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_tick_params(rotation=25)

    fig.suptitle(f"GARCH(1,1)-t — {group_name}", fontsize=12)
    plt.tight_layout()
    path = FIGS_DIR / f"garch_{group_name}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Сохранено: {path.name}")


def plot_garch_diagnostics(fits: list, group_name: str) -> None:
    """
    Для каждого фактора строит QQ-plot против t(ν) и гистограмму z_t.
    """
    n     = len(fits)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows * 2, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False)

    for i, fit in enumerate(fits):
        z_clean = fit["z_std"][np.isfinite(fit["z_std"])]
        nu      = fit["nu"]
        row     = (i // ncols) * 2
        col     = i % ncols

        # QQ-plot против t(ν)
        ax = axes[row, col]
        st.probplot(z_clean, dist="t", sparams=(nu,), plot=ax)
        ax.get_lines()[0].set(markersize=2, alpha=0.4)
        ax.get_lines()[1].set(color="red", lw=1.2)
        ax.set_title(f"{fit['name']}  QQ (t, ν={nu:.1f})", fontsize=9)
        ax.set_xlabel("Теор. квантили", fontsize=7)
        ax.set_ylabel("Выборочные квантили", fontsize=7)
        ax.tick_params(labelsize=7)

        # Гистограмма + t(ν) + N(0,1)
        ax = axes[row + 1, col]
        xg = np.linspace(np.percentile(z_clean, 0.5), np.percentile(z_clean, 99.5), 300)
        ax.hist(z_clean, bins=60, density=True, alpha=0.45, color="steelblue")
        ax.plot(xg, st.t.pdf(xg, df=nu), "r-",  lw=1.4, label=f"t({nu:.1f})")
        ax.plot(xg, st.norm.pdf(xg),      "g--", lw=1.0, label="N(0,1)")
        ax.set_title(f"{fit['name']}  распределение z_t", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)

    # Скрыть лишние ячейки
    total = nrows * 2 * ncols
    used  = n * 2
    for j in range(used // 2 * ncols + (used % ncols), nrows * ncols):
        pass  # частичное заполнение обрабатывается автоматически

    fig.suptitle(f"Диагностика GARCH(1,1)-t — {group_name}", fontsize=12)
    plt.tight_layout()
    path = FIGS_DIR / f"garch_diag_{group_name}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Сохранено: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Визуализация: OU
# ══════════════════════════════════════════════════════════════════════════════

def plot_ou_levels(fits: list) -> None:
    """
    Для каждого тенора G-кривой: фактический уровень ставки,
    равновесный уровень θ и коридор ±2·σ_eq.
    """
    n     = len(fits)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for i, fit in enumerate(fits):
        ax      = axes_flat[i]
        idx     = fit["levels_index"]
        levels  = fit["levels"]
        theta   = fit["theta"]
        sigma_eq = fit["sigma_eq"]

        ax.plot(idx, levels, alpha=0.7, lw=0.9, color="steelblue", label="r_t")
        ax.axhline(theta, color="red", lw=1.3, linestyle="--",
                   label=f"θ={theta:.2f}%")
        ax.fill_between(idx,
                        theta - 2 * sigma_eq,
                        theta + 2 * sigma_eq,
                        alpha=0.12, color="red", label="±2σ_eq")
        ax.set_title(fit["name"], fontsize=9)
        ax.set_ylabel("% г.г.", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_tick_params(rotation=25)
        ax.legend(fontsize=6)

    for j in range(len(fits), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Ornstein-Uhlenbeck (Vasicek): уровни G-кривой + θ ± 2σ_eq", fontsize=12)
    plt.tight_layout()
    path = FIGS_DIR / "ou_levels.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Сохранено: {path.name}")


def plot_ou_diagnostics(fits: list) -> None:
    """
    QQ-plot против N(0,1) и гистограмма стандартизированных остатков OU.
    """
    n     = len(fits)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows * 2, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False)

    for i, fit in enumerate(fits):
        z_clean = fit["z_std"][np.isfinite(fit["z_std"])]
        row     = (i // ncols) * 2
        col     = i % ncols

        # QQ-plot против N(0,1)
        ax = axes[row, col]
        st.probplot(z_clean, dist="norm", plot=ax)
        ax.get_lines()[0].set(markersize=2, alpha=0.4)
        ax.get_lines()[1].set(color="red", lw=1.2)
        ax.set_title(f"{fit['name']}  QQ (N(0,1))", fontsize=9)
        ax.set_xlabel("Теор. квантили", fontsize=7)
        ax.set_ylabel("Выборочные квантили", fontsize=7)
        ax.tick_params(labelsize=7)

        # Гистограмма + N(0,1)
        ax = axes[row + 1, col]
        xg = np.linspace(np.percentile(z_clean, 0.5), np.percentile(z_clean, 99.5), 300)
        ax.hist(z_clean, bins=50, density=True, alpha=0.45, color="steelblue")
        ax.plot(xg, st.norm.pdf(xg), "r-", lw=1.4, label="N(0,1)")
        ax.set_title(f"{fit['name']}  распределение z_t", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)

    fig.suptitle("Диагностика OU (Vasicek): стандартизированные остатки", fontsize=12)
    plt.tight_layout()
    path = FIGS_DIR / "ou_diagnostics.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Сохранено: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Сохранение таблиц результатов
# ══════════════════════════════════════════════════════════════════════════════

def save_results(garch_fits: dict, ou_fits: dict, diagnostics: list) -> None:
    """Сохраняет пять CSV-таблиц в reports/models/."""

    # ── model_selection.csv ──
    model_reasons = {
        "stocks":  "Тяжёлые хвосты (excess kurtosis 22–1207), кластеризация волатильности; "
                   "t-инновации лучше N(0,1); GARCH(1,1) — минимальная модель с ARCH-эффектом",
        "indices": "Аналогично акциям: высокий эксцесс, ARCH-эффекты в индексных доходностях",
        "fx":      "Резкий скачок USD/RUB в 2022 г. (+70% за дни), выраженная кластеризация; t-хвосты",
        "brent":   "Умеренные хвосты (kurtosis 2.6), но волатильность нефти хорошо известна ARCH-кластерами",
        "rates":   "Ставки возвращаются к равновесию (mean-reversion); "
                   "OU — непрерывный аналог AR(1) для уровней; Vasicek — стандарт для процентных ставок",
    }
    rows = []
    for fit in list(garch_fits.values()) + list(ou_fits.values()):
        rows.append({
            "factor": fit["name"],
            "group":  fit["group"],
            "model":  fit["model"],
            "reason": model_reasons.get(fit["group"], ""),
        })
    pd.DataFrame(rows).set_index("factor").to_csv(MODELS_DIR / "model_selection.csv", encoding="utf-8-sig")

    # ── model_parameters.csv ──
    param_rows = []
    for fit in garch_fits.values():
        param_rows.append({
            "factor":            fit["name"],
            "model":             fit["model"],
            "mu":                fit["mu"],
            "omega":             fit["omega"],
            "alpha":             fit["alpha"],
            "beta":              fit["beta"],
            "nu":                fit["nu"],
            "persistence":       fit["persistence"],
            "uncond_vol_daily":  fit["uncond_vol_daily"],
            "uncond_vol_annual": fit["uncond_vol_annual"],
            "converged":         fit["converged"],
        })
    for fit in ou_fits.values():
        param_rows.append({
            "factor":           fit["name"],
            "model":            fit["model"],
            "kappa":            fit["kappa"],
            "theta":            fit["theta"],
            "sigma":            fit["sigma"],
            "sigma_eq":         fit["sigma_eq"],
            "halflife_years":   fit["halflife_years"],
            "halflife_days":    fit["halflife_days"],
            "converged":        fit["converged"],
        })
    pd.DataFrame(param_rows).set_index("factor").to_csv(MODELS_DIR / "model_parameters.csv")

    # ── loglikelihood.csv ──
    ll_rows = []
    for fit in list(garch_fits.values()) + list(ou_fits.values()):
        ll_rows.append({
            "factor":   fit["name"],
            "model":    fit["model"],
            "loglik":   fit["loglik"],
            "n_obs":    fit["n_obs"],
            "n_params": fit["n_params"],
        })
    pd.DataFrame(ll_rows).set_index("factor").to_csv(MODELS_DIR / "loglikelihood.csv")

    # ── aic_bic.csv ──
    ab_rows = []
    for fit in list(garch_fits.values()) + list(ou_fits.values()):
        ab_rows.append({
            "factor": fit["name"],
            "model":  fit["model"],
            "aic":    fit["aic"],
            "bic":    fit["bic"],
        })
    pd.DataFrame(ab_rows).set_index("factor").to_csv(MODELS_DIR / "aic_bic.csv")

    # ── model_diagnostics.csv ──
    pd.DataFrame(diagnostics).set_index("name").to_csv(MODELS_DIR / "model_diagnostics.csv")

    log.info("  Файлы в reports/models/:")
    for p in sorted(MODELS_DIR.iterdir()):
        log.info(f"    {p.name:<40s}  {p.stat().st_size / 1024:6.1f} KB")


# ══════════════════════════════════════════════════════════════════════════════
# Итоговая сводная таблица
# ══════════════════════════════════════════════════════════════════════════════

def _print_summary(garch_fits: dict, ou_fits: dict) -> None:
    """Выводит итоговые таблицы в лог."""
    sep = "─" * 80

    log.info("\n" + "=" * 80)
    log.info("ИТОГОВЫЙ ОТЧЁТ: СТОХАСТИЧЕСКИЕ МОДЕЛИ РИСК-ФАКТОРОВ")
    log.info("=" * 80)

    # Таблица выбора моделей
    log.info(f"\n{'Группа факторов':<30} {'Выбранная модель':<22} {'Причина выбора (кратко)'}")
    log.info(sep)
    summary_lines = [
        ("Акции (10 эмитентов)",       "GARCH(1,1)-t", "Кластеризация волатильности + тяжёлые хвосты (кризис 2022)"),
        ("Индексы (IMOEX, RTSI)",       "GARCH(1,1)-t", "Аналогично акциям"),
        ("Валюты (USDRUB, EURRUB)",     "GARCH(1,1)-t", "Скачок курса в 2022 + ARCH-эффекты"),
        ("Нефть Brent",                 "GARCH(1,1)-t", "Кластеризация волатильности нефтяного рынка"),
        ("Ставки G-кривой (12 тенор)", "Ornstein-Uhlenbeck", "Mean-reversion подтверждён; OU = Vasicek для ставок"),
    ]
    for grp, model, reason in summary_lines:
        log.info(f"  {grp:<28} {model:<22} {reason}")

    # Параметры GARCH
    log.info(f"\n── Параметры GARCH(1,1)-t")
    log.info(f"  {'Фактор':<8} {'μ':>9} {'ω':>12} {'α':>7} {'β':>7} {'ν':>5} {'α+β':>6} {'σ_ann':>8} {'LL':>10}")
    log.info("  " + sep)
    for name, fit in sorted(garch_fits.items()):
        log.info(f"  {name:<8} {fit['mu']:>9.5f} {fit['omega']:>12.2e} "
                 f"{fit['alpha']:>7.4f} {fit['beta']:>7.4f} {fit['nu']:>5.2f} "
                 f"{fit['persistence']:>6.4f} {fit['uncond_vol_annual']:>8.4f} {fit['loglik']:>10.1f}")

    # Параметры OU
    log.info(f"\n── Параметры Ornstein-Uhlenbeck (Vasicek)")
    log.info(f"  {'Тенор':<10} {'κ':>8} {'θ,%':>8} {'σ':>8} {'σ_eq':>8} {'T½, дн':>8} {'LL':>10}")
    log.info("  " + sep)
    for name, fit in sorted(ou_fits.items()):
        log.info(f"  {name:<10} {fit['kappa']:>8.4f} {fit['theta']:>8.4f} "
                 f"{fit['sigma']:>8.4f} {fit['sigma_eq']:>8.4f} "
                 f"{fit['halflife_days']:>8.1f} {fit['loglik']:>10.1f}")

    # AIC / BIC
    log.info(f"\n── AIC / BIC")
    log.info(f"  {'Фактор':<10} {'Модель':<22} {'AIC':>12} {'BIC':>12}")
    log.info("  " + sep)
    for name, fit in sorted({**garch_fits, **ou_fits}.items()):
        log.info(f"  {name:<10} {fit['model']:<22} {fit['aic']:>12.1f} {fit['bic']:>12.1f}")

    log.info("\n" + "=" * 80)
    log.info("ВЫВОД: Все модели оценены. Готовность к следующему этапу:")
    log.info("  • GARCH(1,1)-t → генерация сценариев доходностей (Monte Carlo)")
    log.info("  • OU (Vasicek) → симуляция траекторий процентных ставок")
    log.info("  • Параметры сохранены в reports/models/model_parameters.csv")
    log.info("=" * 80)


# ══════════════════════════════════════════════════════════════════════════════
# Главная функция
# ══════════════════════════════════════════════════════════════════════════════

def run() -> tuple[dict, dict]:
    log.info("=" * 65)
    log.info("Этап 4: Оценка стохастических моделей риск-факторов")
    log.info("=" * 65)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # ── [1] Загрузка данных ───────────────────────────────────────────────────
    log.info("\n[1/5] Загрузка данных")
    rf_path   = config.PROJECT_ROOT / "data" / "processed" / "all_risk_factors.csv"
    zcyc_path = config.PROJECT_ROOT / "data" / "processed" / "yield_curve_processed.csv"

    df   = pd.read_csv(rf_path,   index_col=0, parse_dates=True).dropna()
    zcyc = pd.read_csv(zcyc_path, index_col=0, parse_dates=True)

    log.info(f"  Риск-факторы: {df.shape[0]} строк × {df.shape[1]} колонок")
    log.info(f"  G-кривая:     {zcyc.shape[0]} строк × {zcyc.shape[1]} тенора")

    # ── [2] Оценка GARCH(1,1)-t ───────────────────────────────────────────────
    log.info("\n[2/5] Оценка GARCH(1,1)-t")
    garch_fits: dict = {}

    for group_name, tickers in GARCH_GROUPS.items():
        log.info(f"  ── Группа: {group_name}")
        group_fits = []

        for ticker in tickers:
            if ticker not in df.columns:
                log.warning(f"    {ticker}: столбец не найден, пропускаем")
                continue

            fit = fit_garch11_t(ticker, df[ticker])
            garch_fits[ticker] = fit
            group_fits.append(fit)

            log.info(f"    {ticker:<6}  α={fit['alpha']:.4f}  β={fit['beta']:.4f}  "
                     f"ν={fit['nu']:.2f}  α+β={fit['persistence']:.4f}  "
                     f"σ_ann={fit['uncond_vol_annual']:.4f}  "
                     f"LL={fit['loglik']:.1f}  {'OK' if fit['converged'] else 'не сошлось'}")

        if group_fits:
            log.info(f"    Построение графиков для {group_name}...")
            plot_garch_group(group_fits, group_name)
            plot_garch_diagnostics(group_fits, group_name)

    # ── [3] Оценка OU (Vasicek) ───────────────────────────────────────────────
    log.info("\n[3/5] Оценка Ornstein-Uhlenbeck (Vasicek)")
    ou_fits: dict = {}
    ou_fits_list  = []

    zcyc_cols = [c for c in RATE_TENORS if c in zcyc.columns]
    if not zcyc_cols:
        log.warning("  Тенора G-кривой не найдены в yield_curve_processed.csv")
    else:
        for tenor in zcyc_cols:
            fit = fit_ou(tenor, zcyc[tenor])
            if fit is not None:
                ou_fits[tenor]  = fit
                ou_fits_list.append(fit)
                log.info(f"  {tenor:<10}  κ={fit['kappa']:.4f}  θ={fit['theta']:.4f}%  "
                         f"σ={fit['sigma']:.4f}  T½={fit['halflife_days']:.1f}дн  "
                         f"LL={fit['loglik']:.1f}  {'OK' if fit['converged'] else 'не сошлось'}")

        if ou_fits_list:
            log.info("  Построение графиков OU...")
            plot_ou_levels(ou_fits_list)
            plot_ou_diagnostics(ou_fits_list)

    # ── [4] Диагностика ───────────────────────────────────────────────────────
    log.info("\n[4/5] Диагностика моделей")
    diagnostics = []
    for fit in list(garch_fits.values()) + list(ou_fits.values()):
        d = diagnose(fit)
        diagnostics.append(d)
        log.info(
            f"  {d['name']:<10}  z_mean={d['z_mean']:+.3f}  z_std={d['z_std']:.3f}  "
            f"z_kurt={d['z_kurt']:.2f}  "
            f"LB_z_p10={d.get('lb_z_p10', float('nan')):.3f}  "
            + (f"ARCH_ok={'да' if d.get('arch_removed') else 'нет'}" if "arch_removed" in d else "")
        )

    # ── [5] Сохранение результатов ────────────────────────────────────────────
    log.info("\n[5/5] Сохранение результатов")
    save_results(garch_fits, ou_fits, diagnostics)

    log.info("\n  Файлы в reports/figures/models/:")
    for p in sorted(FIGS_DIR.iterdir()):
        log.info(f"    {p.name:<45s}  {p.stat().st_size / 1024:6.1f} KB")

    # ── Итоговая таблица ──────────────────────────────────────────────────────
    _print_summary(garch_fits, ou_fits)

    return garch_fits, ou_fits


if __name__ == "__main__":
    run()
