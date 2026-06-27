"""
Презентационный график: рыночный шок 2022 года.
Сохраняет в:
  reports/figures/presentation/shock_2022_overview.png
  reports/figures/shock_2022_overview.png
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# ── Стили — идентичны остальным модулям проекта ─────────────────────────────
sns.set_theme(style="darkgrid", context="talk")
plt.rcParams.update({
    "figure.max_open_warning": 0,
    "figure.figsize":       (16, 9),
    "figure.dpi":           150,
    "savefig.dpi":          180,
    "font.size":            13,
    "axes.titlesize":       16,
    "axes.labelsize":       13,
    "legend.fontsize":      11,
    "xtick.labelsize":      11,
    "ytick.labelsize":      11,
    "axes.spines.top":      False,
    "axes.spines.right":    False,
})

PROJECT_ROOT = Path(__file__).parent
PERIOD_START = "2022-01-01"
PERIOD_END   = "2022-05-31"
SHOCK_DATE   = pd.Timestamp("2022-02-24")


def load_price_series() -> dict[str, pd.Series]:
    """Загружает ценовые ряды CLOSE для нормировки."""
    series = {}

    # SBER
    p = PROJECT_ROOT / "data" / "raw" / "stocks" / "SBER.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    series["SBER"] = df["CLOSE"]

    # IMOEX
    p = PROJECT_ROOT / "data" / "raw" / "indices" / "IMOEX.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    series["IMOEX"] = df["CLOSE"]

    # USDRUB
    p = PROJECT_ROOT / "data" / "raw" / "fx" / "USDRUB.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    series["USDRUB"] = df["CLOSE"]

    # EURRUB
    p = PROJECT_ROOT / "data" / "raw" / "fx" / "EURRUB.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    series["EURRUB"] = df["CLOSE"]

    return series


def normalize_index(s: pd.Series, start: str, end: str) -> pd.Series:
    """Нормирует к 100 на первую дату в периоде."""
    mask = (s.index >= start) & (s.index <= end)
    sub  = s[mask].dropna()
    if sub.empty:
        return sub
    base = sub.iloc[0]
    return (sub / base) * 100.0


def load_yield_10y(start: str, end: str) -> pd.Series:
    """Загружает уровень 10-летней доходности G-кривой."""
    p  = PROJECT_ROOT / "data" / "processed" / "yield_curve_processed.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    mask = (df.index >= start) & (df.index <= end)
    return df.loc[mask, "y_10.00"].dropna()


def draw_shock_line(ax, shock_date, ymin, ymax, label_top: bool = True):
    """Рисует вертикальную линию шока с аннотацией."""
    ax.axvline(shock_date, color="#C0392B", lw=2.2, linestyle="--", zorder=5, alpha=0.9)
    y_pos = ymax * 0.97 if label_top else ymin + (ymax - ymin) * 0.88
    ax.annotate(
        "24.02.2022\nрыночный шок",
        xy=(shock_date, y_pos),
        xytext=(shock_date + pd.Timedelta(days=4), y_pos),
        fontsize=10,
        color="#C0392B",
        fontweight="bold",
        va="top",
        ha="left",
    )


def main():
    # ── Загрузка данных ──────────────────────────────────────────────────────
    raw = load_price_series()
    indices = {
        name: normalize_index(s, PERIOD_START, PERIOD_END)
        for name, s in raw.items()
    }
    y10 = load_yield_10y(PERIOD_START, PERIOD_END)

    # ── Цвета ────────────────────────────────────────────────────────────────
    colors = {
        "SBER":   "#2471A3",   # синий
        "IMOEX":  "#1A5276",   # тёмно-синий
        "USDRUB": "#D35400",   # оранжевый
        "EURRUB": "#884EA0",   # фиолетовый
    }
    labels = {
        "SBER":   "SBER (акция)",
        "IMOEX":  "IMOEX (индекс)",
        "USDRUB": "USD/RUB",
        "EURRUB": "EUR/RUB",
    }

    # ── Компоновка: 2 панели, соотношение высот 2:1 ──────────────────────────
    fig = plt.figure(figsize=(16, 9))
    gs  = gridspec.GridSpec(
        2, 1, height_ratios=[2, 1], hspace=0.08,
        top=0.88, bottom=0.09, left=0.07, right=0.97,
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    # ── Верхняя панель: нормированные индексы ────────────────────────────────
    lw = 2.2
    for name, idx in indices.items():
        ax_top.plot(
            idx.index, idx.values,
            label=labels[name], color=colors[name], lw=lw,
        )

    ax_top.axhline(100, color="black", lw=0.7, linestyle=":", alpha=0.5)

    ymin_t, ymax_t = ax_top.get_ylim()
    # Принудительно расширяем диапазон, чтобы кризисные провалы были видны
    all_vals = np.concatenate([idx.values for idx in indices.values() if len(idx) > 0])
    ymin_t = min(all_vals.min(), 40) * 0.97
    ymax_t = max(all_vals.max(), 110) * 1.02
    ax_top.set_ylim(ymin_t, ymax_t)

    draw_shock_line(ax_top, SHOCK_DATE, ymin_t, ymax_t, label_top=True)

    ax_top.set_ylabel("Индекс (100 = 03.01.2022)", fontsize=12)
    ax_top.legend(loc="upper right", ncol=2, framealpha=0.85)
    ax_top.tick_params(labelbottom=False)

    # Подсветка зоны после шока
    ax_top.axvspan(
        SHOCK_DATE, pd.Timestamp("2022-03-25"),
        alpha=0.07, color="#C0392B", zorder=0,
    )

    # ── Нижняя панель: G-кривая 10Y ─────────────────────────────────────────
    ax_bot.fill_between(y10.index, y10.values, alpha=0.25, color="#1E8449")
    ax_bot.plot(y10.index, y10.values, color="#1E8449", lw=lw, label="G-кривая 10Y, % г.г.")

    ymin_b = max(0, y10.min() - 1)
    ymax_b = y10.max() + 1.5
    ax_bot.set_ylim(ymin_b, ymax_b)

    ax_bot.axvline(SHOCK_DATE, color="#C0392B", lw=2.2, linestyle="--", zorder=5, alpha=0.9)
    ax_bot.axvspan(
        SHOCK_DATE, pd.Timestamp("2022-03-25"),
        alpha=0.07, color="#C0392B", zorder=0,
    )

    ax_bot.set_ylabel("Доходность, % г.г.", fontsize=12)
    ax_bot.legend(loc="upper right", framealpha=0.85)
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax_bot.xaxis.set_major_locator(mdates.MonthLocator())

    # ── Заголовок ────────────────────────────────────────────────────────────
    fig.suptitle(
        "Рыночный шок 24 февраля 2022 года\n"
        "Шок объясняет тяжёлые хвосты распределений, высокий эксцесс и выбор GARCH-t модели",
        fontsize=14,
        fontweight="bold",
        y=0.97,
        va="top",
    )

    # ── Сохранение ───────────────────────────────────────────────────────────
    out_dirs = [
        PROJECT_ROOT / "reports" / "figures" / "presentation",
        PROJECT_ROOT / "reports" / "figures",
    ]
    filename = "shock_2022_overview.png"

    saved = []
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        path = d / filename
        fig.savefig(path, dpi=180, bbox_inches="tight")
        saved.append(path)

    plt.close(fig)
    return saved


if __name__ == "__main__":
    paths = main()
    print("График сохранён:")
    for p in paths:
        print(f"  {p}  ({p.stat().st_size / 1024:.1f} KB)")
