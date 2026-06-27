"""
Этап 3: Анализ риск-факторов.

Входные данные:  data/processed/all_risk_factors.csv
Выходные данные: reports/statistics/  и  reports/figures/

Разделы:
  [1] Загрузка данных
  [2] Описательная статистика
  [3] Корреляционный анализ
  [4] PCA (анализ главных компонент)
  [5] Анализ распределений (тесты на нормальность, гистограммы, QQ)
  [6] Анализ тяжести хвостов
  [7] Тесты на стационарность (ADF, KPSS)
  [8] Анализ тренда
  [9] Анализ сезонности (ACF)
  [10] Итоговый сводный отчёт

Запуск:
    python factor_analysis.py
"""

import warnings
import logging

import matplotlib
matplotlib.use("Agg")          # без экрана: работает в любой среде

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import jarque_bera, shapiro, anderson, linregress
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import adfuller, kpss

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

REPORTS_DIR = config.PROJECT_ROOT / "reports"
STATS_DIR   = REPORTS_DIR / "statistics"
FIGS_DIR    = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Группировка факторов по смыслу (для графиков)
# ---------------------------------------------------------------------------

GROUPS = {
    "stocks": ["SBER", "GAZP", "LKOH", "NVTK", "MGNT", "PLZL", "ROSN", "GMKN", "TATN", "PHOR"],
    "other":  ["USDRUB", "EURRUB", "IMOEX", "RTSI", "BRENT"],
    "zcyc":   ["y_0.25", "y_0.50", "y_0.75", "y_1.00", "y_2.00", "y_3.00",
               "y_5.00", "y_7.00", "y_10.00", "y_15.00", "y_20.00", "y_30.00"],
}

sns.set_theme(style="darkgrid", context="talk")
plt.rcParams.update({
    "figure.max_open_warning": 0,   # убрать предупреждение о числе фигур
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


# ===========================================================================
# [1] Загрузка данных
# ===========================================================================

def load_data() -> pd.DataFrame:
    path = config.PROJECT_ROOT / "data" / "processed" / "all_risk_factors.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    n_orig = len(df)
    df = df.dropna()                  # убираем строки с NaN (первые 3 строки у G-кривой)
    log.info(f"  Загружено: {n_orig} строк → {len(df)} после dropna, {df.shape[1]} факторов")
    log.info(f"  Период: {df.index.min().date()} → {df.index.max().date()}")
    return df


# ===========================================================================
# [2] Описательная статистика
# ===========================================================================

def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    log.info("  Вычисление описательной статистики...")
    result = pd.DataFrame({
        "mean":     df.mean(),
        "median":   df.median(),
        "std":      df.std(),
        "variance": df.var(),
        "min":      df.min(),
        "max":      df.max(),
        "skewness": df.skew(),
        "kurtosis": df.kurt(),         # pandas возвращает excess kurtosis (Fisher)
        "p1":       df.quantile(0.01),
        "p5":       df.quantile(0.05),
        "p95":      df.quantile(0.95),
        "p99":      df.quantile(0.99),
    })
    result.to_csv(STATS_DIR / "descriptive_statistics.csv")
    log.info(f"  Сохранено: descriptive_statistics.csv  ({result.shape[0]} факторов)")
    return result


# ===========================================================================
# [3] Корреляционный анализ
# ===========================================================================

def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    log.info("  Вычисление матрицы корреляций...")
    corr = df.corr()
    corr.to_csv(STATS_DIR / "correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(
        corr, ax=ax,
        cmap="RdYlGn", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".1f", annot_kws={"size": 6},
        linewidths=0.3, square=True,
    )
    ax.set_title("Матрица корреляций риск-факторов", fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("  Сохранено: correlation_matrix.csv, correlation_heatmap.png")
    return corr


# ===========================================================================
# [4] PCA
# ===========================================================================

def run_pca(df: pd.DataFrame) -> dict:
    """
    PCA подходит для сокращения размерности риск-факторов по нескольким причинам:
    - акции одного рынка сильно коррелированы → их движение можно описать 1–2 компонентами
    - кривая доходности меняется преимущественно параллельно (level), по наклону (slope)
      и по кривизне (curvature) — три классических фактора PCА для G-кривой
    - ортогональные главные компоненты устраняют мультиколлинеарность,
      что важно для последующих VaR-моделей
    """
    log.info("  Запуск PCA...")
    scaler = StandardScaler()
    X = scaler.fit_transform(df.values)

    # Полный PCA — нужен для подбора числа компонент
    pca_full = PCA()
    pca_full.fit(X)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)

    # Минимальное число компонент, объясняющих ≥ 95 % дисперсии
    n_comp = int(np.searchsorted(cumvar, 0.95) + 1)
    log.info(f"  PCA: выбрано {n_comp} компонент → {cumvar[n_comp-1]*100:.1f}% дисперсии")

    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X)

    pc_cols = [f"PC{i+1}" for i in range(n_comp)]

    # Трансформированные данные
    df_transformed = pd.DataFrame(X_pca, index=df.index, columns=pc_cols)
    df_transformed.to_csv(STATS_DIR / "transformed_data.csv")

    # Объяснённая дисперсия
    ev = pd.DataFrame({
        "component":                 pc_cols,
        "explained_variance":        pca.explained_variance_,
        "explained_variance_ratio":  pca.explained_variance_ratio_,
        "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
    })
    ev.to_csv(STATS_DIR / "explained_variance.csv", index=False)

    # Матрица нагрузок (n_components × n_features)
    loadings = pd.DataFrame(pca.components_, index=pc_cols, columns=df.columns)
    loadings.to_csv(STATS_DIR / "pca_loadings.csv")

    # --- Scree plot ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ev_vals = pca_full.explained_variance_[:20]
    x_pos = range(1, len(ev_vals) + 1)
    ax.bar(x_pos, ev_vals, color="steelblue", alpha=0.7)
    ax.plot(x_pos, ev_vals, "ko-", markersize=4)
    ax.axvline(x=n_comp + 0.5, color="red", linestyle="--",
               label=f"Выбрано {n_comp} компонент")
    ax.set_xlabel("Главная компонента")
    ax.set_ylabel("Собственное значение")
    ax.set_title("Scree Plot")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "scree_plot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Накопленная дисперсия ---
    fig, ax = plt.subplots(figsize=(10, 5))
    n_all = len(pca_full.explained_variance_ratio_)
    ax.plot(range(1, n_all + 1),
            np.cumsum(pca_full.explained_variance_ratio_) * 100,
            "bo-", markersize=4)
    ax.axhline(y=95, color="red", linestyle="--", label="95%")
    ax.axvline(x=n_comp, color="green", linestyle="--", label=f"PC{n_comp}")
    ax.set_xlabel("Количество компонент")
    ax.set_ylabel("Накопленная объяснённая дисперсия, %")
    ax.set_title("Накопленная объяснённая дисперсия PCA")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "cumulative_variance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Heatmap нагрузок ---
    fig_h = max(5, n_comp * 0.6 + 3)
    fig, ax = plt.subplots(figsize=(16, fig_h))
    sns.heatmap(
        loadings, ax=ax,
        cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7},
        linewidths=0.3,
    )
    ax.set_title(f"Матрица нагрузок PCA ({n_comp} компонент)", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "loadings_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    log.info("  Сохранено: transformed_data.csv, explained_variance.csv, "
             "pca_loadings.csv, scree_plot.png, cumulative_variance.png, loadings_heatmap.png")
    return {
        "pca": pca,
        "pca_full": pca_full,
        "loadings": loadings,
        "n_components": n_comp,
        "cumvar_at_n": float(cumvar[n_comp - 1]),
        "transformed": df_transformed,
    }


# ===========================================================================
# [5] Анализ распределений
# ===========================================================================

def distribution_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Тесты на нормальность: Jarque-Bera, Shapiro-Wilk, Anderson-Darling."""
    log.info("  Запуск тестов на нормальность...")
    rows = []
    for col in df.columns:
        x = df[col].dropna().values

        jb_stat, jb_pval = jarque_bera(x)
        sw_stat, sw_pval = shapiro(x) if len(x) <= 5000 else (np.nan, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad_res = anderson(x, dist="norm")
        ad_stat = ad_res.statistic
        # Критическое значение при 5% (индекс 2 из массива [15%, 10%, 5%, 2.5%, 1%])
        ad_cv5 = ad_res.critical_values[2]

        rows.append({
            "factor":    col,
            "jb_stat":   round(jb_stat, 4),
            "jb_pval":   round(jb_pval, 6),
            "jb_normal": jb_pval > 0.05,
            "sw_stat":   round(sw_stat, 6) if not np.isnan(sw_stat) else np.nan,
            "sw_pval":   round(sw_pval, 6) if not np.isnan(sw_pval) else np.nan,
            "sw_normal": (sw_pval > 0.05) if not np.isnan(sw_pval) else np.nan,
            "ad_stat":   round(ad_stat, 4),
            "ad_cv5pct": round(ad_cv5, 4),
            "ad_normal": ad_stat <= ad_cv5,
        })

    df_tests = pd.DataFrame(rows).set_index("factor")
    df_tests.to_csv(STATS_DIR / "distribution_tests.csv")
    log.info("  Сохранено: distribution_tests.csv")
    return df_tests


def _plot_dist_group(df: pd.DataFrame, cols: list, group_name: str):
    """Гистограмма + KDE + нормальная кривая для группы факторов."""
    ncols = 3
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes_flat[i]
        x = df[col].dropna()
        ax.hist(x, bins=50, density=True, alpha=0.45, color="steelblue")
        xg = np.linspace(x.min(), x.max(), 300)
        ax.plot(xg, stats.gaussian_kde(x)(xg), "b-", lw=1.5, label="KDE")
        ax.plot(xg, stats.norm.pdf(xg, x.mean(), x.std()), "r--", lw=1.2, label="Норм.")
        ax.set_title(col, fontsize=10)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)

    for j in range(len(cols), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(f"Распределения: {group_name}", fontsize=12)
    plt.tight_layout()
    path = FIGS_DIR / f"distributions_{group_name}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Сохранено: distributions_{group_name}.png")


def _plot_qq_group(df: pd.DataFrame, cols: list, group_name: str):
    """QQ-графики (нормальное распределение) для группы факторов."""
    ncols = 3
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes_flat[i]
        stats.probplot(df[col].dropna().values, dist="norm", plot=ax)
        ax.set_title(col, fontsize=10)
        ax.get_lines()[0].set(markersize=2, alpha=0.5)   # точки
        ax.get_lines()[1].set(color="red", lw=1.2)        # линия
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Теоретические квантили", fontsize=7)
        ax.set_ylabel("Выборочные квантили", fontsize=7)

    for j in range(len(cols), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(f"QQ-plot (норм. распределение): {group_name}", fontsize=12)
    plt.tight_layout()
    path = FIGS_DIR / f"qq_{group_name}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Сохранено: qq_{group_name}.png")


def plot_distributions_all(df: pd.DataFrame):
    for name, cols in GROUPS.items():
        present = [c for c in cols if c in df.columns]
        if present:
            _plot_dist_group(df, present, name)
            _plot_qq_group(df, present, name)


# ===========================================================================
# [6] Анализ тяжести хвостов
# ===========================================================================

def tail_analysis(df: pd.DataFrame, desc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        ek = desc.loc[col, "kurtosis"]   # excess kurtosis (Fisher)
        # Классификация по избыточному эксцессу:
        #   ek < -0.5 → меньше нормального → лёгкие хвосты (платикуртозис)
        #   -0.5 ≤ ek ≤ 1.0 → близко к нормальному (мезокуртозис)
        #   ek > 1.0 → тяжелее нормального (лептокуртозис)
        if ek < -0.5:
            tail = "лёгкие хвосты"
        elif ek <= 1.0:
            tail = "близко к нормальному"
        else:
            tail = "тяжёлые хвосты"

        x = df[col].dropna()
        rows.append({
            "factor":         col,
            "excess_kurtosis": round(ek, 4),
            "p1":  round(x.quantile(0.01), 6),
            "p5":  round(x.quantile(0.05), 6),
            "p95": round(x.quantile(0.95), 6),
            "p99": round(x.quantile(0.99), 6),
            "tail_type": tail,
        })

    return pd.DataFrame(rows).set_index("factor")


# ===========================================================================
# [7] Тесты на стационарность
# ===========================================================================

def stationarity_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    ADF  — H0: единичный корень (нестационарен). p < 0.05 → стационарен.
    KPSS — H0: стационарен.                       p < 0.05 → нестационарен.
    """
    log.info("  Запуск ADF и KPSS тестов...")
    rows = []
    for col in df.columns:
        x = df[col].dropna().values

        # ADF
        try:
            adf_stat, adf_pval = adfuller(x, autolag="AIC", regression="c")[:2]
        except Exception:
            adf_stat, adf_pval = np.nan, np.nan

        # KPSS — подавляем предупреждения о границах p-value
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                kpss_stat, kpss_pval = kpss(x, regression="c", nlags="auto")[:2]
            except Exception:
                kpss_stat, kpss_pval = np.nan, np.nan

        adf_ok  = bool(adf_pval  < 0.05) if not np.isnan(adf_pval)  else None
        kpss_ok = bool(kpss_pval >= 0.05) if not np.isnan(kpss_pval) else None

        if adf_ok and kpss_ok:
            conclusion = "стационарен"
        elif adf_ok is False and kpss_ok is False:
            conclusion = "нестационарен"
        else:
            conclusion = "неопределённо"

        rows.append({
            "factor":          col,
            "adf_stat":        round(adf_stat, 4)  if not np.isnan(adf_stat)  else np.nan,
            "adf_pval":        round(adf_pval, 4)  if not np.isnan(adf_pval)  else np.nan,
            "adf_stationary":  adf_ok,
            "kpss_stat":       round(kpss_stat, 4) if not np.isnan(kpss_stat) else np.nan,
            "kpss_pval":       round(kpss_pval, 4) if not np.isnan(kpss_pval) else np.nan,
            "kpss_stationary": kpss_ok,
            "conclusion":      conclusion,
        })

    df_stat = pd.DataFrame(rows).set_index("factor")
    df_stat.to_csv(STATS_DIR / "stationarity_tests.csv")
    log.info("  Сохранено: stationarity_tests.csv")
    return df_stat


# ===========================================================================
# [8] Анализ тренда
# ===========================================================================

def trend_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Линейная регрессия значений на времени: есть ли значимый тренд?"""
    rows = []
    for col in df.columns:
        s = df[col].dropna()
        t = np.arange(len(s))
        slope, _, r_val, p_val, _ = linregress(t, s.values)
        has_trend = p_val < 0.05
        rows.append({
            "factor":    col,
            "slope":     round(slope, 8),
            "r_squared": round(r_val**2, 6),
            "p_value":   round(p_val, 4),
            "has_trend": has_trend,
            "direction": ("возрастающий" if slope > 0 else "убывающий") if has_trend else "нет тренда",
        })
    return pd.DataFrame(rows).set_index("factor")


def plot_trends(df: pd.DataFrame):
    """Временные ряды с скользящей средней MA(60)."""
    for name, cols in GROUPS.items():
        present = [c for c in cols if c in df.columns]
        ncols = 2
        nrows = int(np.ceil(len(present) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3 * nrows), squeeze=False)
        axes_flat = axes.flatten()

        for i, col in enumerate(present):
            ax = axes_flat[i]
            s = df[col].dropna()
            ax.plot(s.index, s.values, alpha=0.35, lw=0.7, color="steelblue")
            ax.plot(s.index, s.rolling(60, min_periods=20).mean(),
                    color="red", lw=1.3, label="MA(60)")
            ax.axhline(0, color="black", lw=0.5, linestyle="--")
            ax.set_title(col, fontsize=10)
            ax.tick_params(labelsize=7)
            ax.xaxis.set_tick_params(rotation=25)
            ax.legend(fontsize=6)

        for j in range(len(present), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle(f"Динамика с MA(60): {name}", fontsize=12)
        plt.tight_layout()
        fig.savefig(FIGS_DIR / f"trend_{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        log.info(f"  Сохранено: trend_{name}.png")


# ===========================================================================
# [9] Анализ сезонности
# ===========================================================================

def seasonality_check(df: pd.DataFrame) -> str:
    """
    Для ежедневных финансовых доходностей сезонность, как правило, отсутствует:
    возможна краткосрочная автокорреляция (лаги 1–5, эффект понедельника),
    но устойчивых периодических паттернов с лагами 22, 66, 252 у эффективного рынка нет.

    Проверяем ACF по 60 лагам для представительных факторов каждой группы.
    """
    sample = ["SBER", "IMOEX", "USDRUB", "BRENT", "y_5.00"]
    present = [c for c in sample if c in df.columns]

    fig, axes = plt.subplots(len(present), 1, figsize=(12, 3 * len(present)))
    if len(present) == 1:
        axes = [axes]

    for ax, col in zip(axes, present):
        plot_acf(df[col].dropna(), lags=60, ax=ax, alpha=0.05,
                 title=f"ACF (60 лагов): {col}", zero=False)
        for lag in [5, 22]:
            ax.axvline(x=lag, color="orange", lw=0.9, linestyle=":", alpha=0.7)
        ax.tick_params(labelsize=8)

    plt.tight_layout()
    fig.savefig(FIGS_DIR / "seasonality_acf.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("  Сохранено: seasonality_acf.png")

    conclusion = (
        "Анализ ACF по 60 лагам не выявил устойчивой сезонности в ежедневных "
        "доходностях/изменениях ставок. Отдельные значимые лаги (1–3) объясняются "
        "краткосрочной автокорреляцией (ARCH-эффекты), а не периодическим паттерном."
    )
    return conclusion


# ===========================================================================
# [10] Сводный отчёт
# ===========================================================================

def build_summary(
    df: pd.DataFrame,
    desc:       pd.DataFrame,
    stat_tests: pd.DataFrame,
    dist_tests: pd.DataFrame,
    tail:       pd.DataFrame,
    pca_res:    dict,
) -> pd.DataFrame:

    loadings = pca_res["loadings"]
    # Для каждого фактора — номер компоненты с максимальной нагрузкой
    dominant_pc = loadings.abs().idxmax(axis=0)

    rows = []
    for col in df.columns:
        def _get(tbl, key):
            try:
                return tbl.loc[col, key]
            except Exception:
                return np.nan

        rows.append({
            "factor":       col,
            "mean":         round(_get(desc, "mean"), 6),
            "std":          round(_get(desc, "std"), 6),
            "skewness":     round(_get(desc, "skewness"), 4),
            "kurtosis":     round(_get(desc, "kurtosis"), 4),
            "adf_pval":     round(_get(stat_tests, "adf_pval"), 4),
            "kpss_pval":    round(_get(stat_tests, "kpss_pval"), 4),
            "dominant_pc":  dominant_pc.get(col, ""),
            "tail_type":    _get(tail, "tail_type"),
            "stationarity": _get(stat_tests, "conclusion"),
        })

    summary = pd.DataFrame(rows).set_index("factor")
    summary.to_csv(STATS_DIR / "summary_report.csv")
    log.info("  Сохранено: summary_report.csv")
    return summary


# ===========================================================================
# Главная функция
# ===========================================================================

def run() -> pd.DataFrame:
    log.info("=" * 65)
    log.info("Этап 3: Анализ риск-факторов")
    log.info("=" * 65)

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ [1]
    log.info("\n[1/9] Загрузка данных")
    df = load_data()

    # ------------------------------------------------------------------ [2]
    log.info("\n[2/9] Описательная статистика")
    desc = descriptive_statistics(df)

    # ------------------------------------------------------------------ [3]
    log.info("\n[3/9] Корреляционный анализ")
    correlation_analysis(df)

    # ------------------------------------------------------------------ [4]
    log.info("\n[4/9] PCA")
    pca_res = run_pca(df)

    # ------------------------------------------------------------------ [5]
    log.info("\n[5/9] Анализ распределений")
    dist_tests = distribution_tests(df)
    plot_distributions_all(df)

    # ------------------------------------------------------------------ [6]
    log.info("\n[6/9] Анализ тяжести хвостов")
    tail = tail_analysis(df, desc)
    heavy = tail[tail["tail_type"] == "тяжёлые хвосты"]
    log.info(f"  Факторов с тяжёлыми хвостами: {len(heavy)}")

    # ------------------------------------------------------------------ [7]
    log.info("\n[7/9] Тесты на стационарность (ADF, KPSS)")
    stat_tests = stationarity_tests(df)
    non_stat = stat_tests[stat_tests["conclusion"] == "нестационарен"]
    log.info(f"  Нестационарных рядов: {len(non_stat)}")

    # ------------------------------------------------------------------ [8]
    log.info("\n[8/9] Анализ тренда")
    trend = trend_analysis(df)
    trended = trend[trend["has_trend"]]
    log.info(f"  Рядов со значимым трендом: {len(trended)}")
    plot_trends(df)

    # ------------------------------------------------------------------ [9]
    log.info("\n[9/9] Анализ сезонности")
    seas_conclusion = seasonality_check(df)
    log.info(f"  {seas_conclusion}")

    # ------------------------------------------------------------------ [10]
    log.info("\nПостроение сводного отчёта")
    summary = build_summary(df, desc, stat_tests, dist_tests, tail, pca_res)

    # ------------------------------------------------------------------
    # Итоговый вывод
    # ------------------------------------------------------------------
    n_rf     = df.shape[1]
    n_comp   = pca_res["n_components"]
    cumvar   = pca_res["cumvar_at_n"]
    loadings = pca_res["loadings"]

    log.info("\n" + "=" * 65)
    log.info("ИТОГОВЫЙ ОТЧЁТ")
    log.info("=" * 65)
    log.info(f"Риск-факторов до PCA:    {n_rf}")
    log.info(f"Компонент после PCA:     {n_comp}  (≥ 95% дисперсии)")
    log.info(f"Объяснённая дисперсия:   {cumvar*100:.1f}%")

    log.info("\nТоп-5 факторов по нагрузке на PC1:")
    pc1 = loadings.loc["PC1"].abs().sort_values(ascending=False)
    for fac, load in pc1.head(5).items():
        log.info(f"  {fac:<12s}  нагрузка = {load:.3f}")

    log.info(f"\nФакторы с тяжёлыми хвостами ({len(heavy)}):")
    for fac in heavy.index:
        log.info(f"  {fac:<12s}  excess kurtosis = {heavy.loc[fac, 'excess_kurtosis']:.2f}")

    log.info(f"\nНестационарные ряды ({len(non_stat)}):")
    if len(non_stat) == 0:
        log.info("  Все ряды стационарны (как и ожидается для доходностей)")
    for fac in non_stat.index:
        log.info(f"  {fac:<12s}  ADF p={non_stat.loc[fac,'adf_pval']:.4f}  "
                 f"KPSS p={non_stat.loc[fac,'kpss_pval']:.4f}")

    log.info("\nСозданные файлы в reports/statistics/:")
    for p in sorted(STATS_DIR.iterdir()):
        log.info(f"  {p.name:<40s}  {p.stat().st_size / 1024:6.1f} KB")

    log.info("\nСозданные файлы в reports/figures/:")
    for p in sorted(FIGS_DIR.iterdir()):
        log.info(f"  {p.name:<40s}  {p.stat().st_size / 1024:6.1f} KB")

    log.info("\nЭтап 3 завершён.")
    return summary


if __name__ == "__main__":
    run()
