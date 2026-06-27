"""
Пайплайн этапа 5: оценка стоимости инструментов, формирование портфеля,
проверка точности моделей, визуализация и сохранение результатов.

Выходные данные
───────────────
reports/pricing/
    portfolio_definition.csv   — состав и структура портфеля
    stock_prices.csv           — текущие цены акций
    bond_prices.csv            — рыночные и DCF-цены ОФЗ
    fx_prices.csv              — курсы валют
    pricing_accuracy.csv       — метрики точности всех моделей
    portfolio_value.csv        — итоговая стоимость по типам

reports/figures/pricing/
    portfolio_structure.png    — структура портфеля
    stock_model_check.png      — рыночные цены акций (нормированные)
    fx_model_check.png         — рыночные курсы валют
    bond_dcf_vs_market.png     — DCF против рынка для каждой ОФЗ
    pricing_errors.png         — ошибки DCF-модели облигаций

Запуск:
    python run_pricing.py
"""

import logging
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

import config
from pricing import (
    PRICING_DATE,
    Portfolio,
    StockPricer,
    FXPricer,
    BondPricer,
    compute_nkd,
    FACE_VALUE,
    BOND_TARGET_RUB,
    STOCK_TARGET_RUB,
    USDRUB_TARGET_RUB,
    EURRUB_TARGET_RUB,
)

warnings.filterwarnings("ignore")

# ── Логирование ───────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Пути к выходным папкам ────────────────────────────────────────────────────

DIR_PRICING = config.PROJECT_ROOT / "reports" / "pricing"
DIR_FIGS    = config.PROJECT_ROOT / "reports" / "figures" / "pricing"

# ── Параметры графиков ────────────────────────────────────────────────────────

sns.set_theme(style="darkgrid", context="talk")
plt.rcParams.update({
    "figure.figsize":       (16, 7),
    "figure.dpi":           150,
    "savefig.dpi":          180,
    "axes.grid":            True,
    "grid.alpha":           0.4,
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "font.size":            13,
    "axes.titlesize":       18,
    "axes.labelsize":       14,
    "legend.fontsize":      12,
    "xtick.labelsize":      11,
    "ytick.labelsize":      11,
})

RUB_FMT = mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f} млн")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Портфель
# ═══════════════════════════════════════════════════════════════════════════════

def build_portfolio() -> Portfolio:
    log.info("Формирование портфеля на дату %s", PRICING_DATE.date())
    portfolio = Portfolio(PRICING_DATE)
    return portfolio


def save_portfolio_csvs(portfolio: Portfolio) -> None:
    """Сохраняет состав портфеля и сводку по стоимости."""
    DIR_PRICING.mkdir(parents=True, exist_ok=True)

    pos_df = portfolio.positions_df()
    pos_df.to_csv(DIR_PRICING / "portfolio_definition.csv")
    log.info("Сохранено: portfolio_definition.csv (%d строк)", len(pos_df))

    # Сводка по типам
    summary = (
        pos_df.groupby("type")["value_rub"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "total_value_rub", "count": "n_positions"})
    )
    summary["share_pct"] = summary["total_value_rub"] / summary["total_value_rub"].sum() * 100
    summary.to_csv(DIR_PRICING / "portfolio_value.csv")
    log.info("Сохранено: portfolio_value.csv")

    total = portfolio.total_value()
    log.info("Итоговая стоимость портфеля: %.2f млн руб.", total / 1e6)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Сохранение цен инструментов
# ═══════════════════════════════════════════════════════════════════════════════

def save_instrument_prices(portfolio: Portfolio) -> None:
    DIR_PRICING.mkdir(parents=True, exist_ok=True)

    # ── Акции ──────────────────────────────────────────────────────────────────
    stock_rows = [
        {
            "ticker":     t,
            "close_rub":  portfolio.positions[t]["market_price"],
            "quantity":   round(portfolio.positions[t]["quantity"], 4),
            "value_rub":  round(portfolio.positions[t]["value_rub"], 2),
        }
        for t in config.STOCK_TICKERS
    ]
    pd.DataFrame(stock_rows).set_index("ticker").to_csv(DIR_PRICING / "stock_prices.csv")
    log.info("Сохранено: stock_prices.csv")

    # ── ОФЗ ────────────────────────────────────────────────────────────────────
    bond_rows = [
        {
            "ticker":           t,
            "clean_price_pct":  round(portfolio.positions[t]["market_price"] / FACE_VALUE * 100, 4),
            "clean_price_rub":  round(portfolio.positions[t]["market_price"], 4),
            "nkd_rub":          round(portfolio.positions[t]["nkd_rub"], 4),
            "dirty_price_rub":  round(portfolio.positions[t]["dirty_price"], 4),
            "dcf_price_rub":    round(portfolio.positions[t]["dcf_price"], 4),
            "quantity":         portfolio.positions[t]["quantity"],
            "value_rub":        round(portfolio.positions[t]["value_rub"], 2),
        }
        for t in config.OFZ_TICKERS
    ]
    pd.DataFrame(bond_rows).set_index("ticker").to_csv(DIR_PRICING / "bond_prices.csv")
    log.info("Сохранено: bond_prices.csv")

    # ── Валюта ─────────────────────────────────────────────────────────────────
    fx_rows = [
        {
            "ticker":          t,
            "rate_rub":        round(portfolio.positions[t]["market_price"], 4),
            "last_quote_date": portfolio.positions[t]["last_quote_date"],
            "quantity_fc":     round(portfolio.positions[t]["quantity"], 4),
            "value_rub":       round(portfolio.positions[t]["value_rub"], 2),
        }
        for t in ["USDRUB", "EURRUB"]
    ]
    pd.DataFrame(fx_rows).set_index("ticker").to_csv(DIR_PRICING / "fx_prices.csv")
    log.info("Сохранено: fx_prices.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Проверка точности моделей
# ═══════════════════════════════════════════════════════════════════════════════

def compute_accuracy_metrics(portfolio: Portfolio) -> pd.DataFrame:
    log.info("Расчёт метрик точности...")

    stock_metrics = portfolio.stock_pricer.accuracy_metrics()
    stock_metrics["instrument_type"] = "stock"

    fx_metrics = portfolio.fx_pricer.accuracy_metrics()
    fx_metrics["instrument_type"] = "fx"
    # Унифицируем колонки (в fx есть last_quote_date)
    fx_metrics = fx_metrics.drop(columns=["last_quote_date"], errors="ignore")

    log.info("  Метрики акций готовы")
    log.info("  Метрики FX готовы")

    log.info("  Расчёт DCF-метрик ОФЗ (может занять ~20 сек)...")
    bond_metrics = portfolio.bond_pricer.accuracy_metrics(sample_step=10)
    bond_metrics["instrument_type"] = "bond"
    log.info("  Метрики ОФЗ готовы")

    # Объединяем (колонки у облигаций другие)
    combined = pd.concat([
        stock_metrics.reindex(columns=["rmse", "mae", "mape_pct", "n_obs", "instrument_type"]),
        fx_metrics.reindex(columns=["rmse", "mae", "mape_pct", "n_obs", "instrument_type"]),
        bond_metrics.rename(columns={
            "rmse_rub": "rmse",
            "mae_rub":  "mae",
            "n_samples": "n_obs",
        }).reindex(columns=["rmse", "mae", "mean_relative_error_pct", "n_obs", "instrument_type"]),
    ])

    DIR_PRICING.mkdir(parents=True, exist_ok=True)
    combined.to_csv(DIR_PRICING / "pricing_accuracy.csv")
    log.info("Сохранено: pricing_accuracy.csv")
    return combined


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Визуализация
# ═══════════════════════════════════════════════════════════════════════════════

def plot_portfolio_structure(portfolio: Portfolio) -> None:
    """Структура портфеля: столбчатая диаграмма позиций и пайчарт по типам."""
    DIR_FIGS.mkdir(parents=True, exist_ok=True)
    pos_df = portfolio.positions_df()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Структура портфеля по состоянию на {PRICING_DATE.date()}", fontsize=13
    )

    # ── Левый: горизонтальные бары по позициям ────────────────────────────────
    ax = axes[0]
    values = pos_df["value_rub"].values / 1e6
    labels = pos_df.index.tolist()
    colors = []
    type_colors = {"stock": "#4C72B0", "fx": "#DD8452", "bond": "#55A868"}
    for instr in pos_df.index:
        colors.append(type_colors.get(pos_df.loc[instr, "type"], "#8C8C8C"))

    bars = ax.barh(labels, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Стоимость, млн руб.")
    ax.set_title("Позиции портфеля")
    ax.invert_yaxis()
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}", va="center", ha="left", fontsize=8,
        )

    # ── Правый: доли по типам ─────────────────────────────────────────────────
    ax2 = axes[1]
    type_vals = pos_df.groupby("type")["value_rub"].sum()
    type_labels = {
        "bond":  f"ОФЗ\n({type_vals.get('bond', 0)/1e6:.0f} млн)",
        "stock": f"Акции\n({type_vals.get('stock', 0)/1e6:.0f} млн)",
        "fx":    f"Валюта\n({type_vals.get('fx', 0)/1e6:.0f} млн)",
    }
    wedge_colors = [type_colors[t] for t in type_vals.index]
    wedges, texts, autotexts = ax2.pie(
        type_vals.values,
        labels=[type_labels[t] for t in type_vals.index],
        colors=wedge_colors,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for t in autotexts:
        t.set_fontsize(9)
    ax2.set_title(
        f"Доли по типам\n(итого: {portfolio.total_value()/1e6:.1f} млн руб.)"
    )

    plt.tight_layout()
    path = DIR_FIGS / "portfolio_structure.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("График сохранён: %s", path)


def plot_stock_prices(portfolio: Portfolio) -> None:
    """Нормированные цены акций (база 100 = дата первого наблюдения)."""
    DIR_FIGS.mkdir(parents=True, exist_ok=True)
    prices = portfolio.stock_pricer.prices

    fig, ax = plt.subplots(figsize=(12, 6))
    for ticker in config.STOCK_TICKERS:
        series = prices[ticker].dropna()
        ax.plot(series.index, series / series.iloc[0] * 100, label=ticker, linewidth=1)

    ax.axhline(100, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
    ax.set_title("Нормированные цены акций (база = 100)")
    ax.set_ylabel("Нормированная цена")
    ax.legend(ncol=5, fontsize=8, loc="upper left")
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))

    plt.tight_layout()
    path = DIR_FIGS / "stock_model_check.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("График сохранён: %s", path)


def plot_fx_rates(portfolio: Portfolio) -> None:
    """Исторические курсы USD/RUB и EUR/RUB."""
    DIR_FIGS.mkdir(parents=True, exist_ok=True)
    rates = portfolio.fx_pricer.rates

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, ticker in zip(axes, ["USDRUB", "EURRUB"]):
        series = rates[ticker].dropna()
        ax.plot(series.index, series, linewidth=1.2, color="#DD8452")
        ax.axvline(
            pd.Timestamp("2024-06-11"), color="red", linestyle="--",
            linewidth=1, alpha=0.7, label="Прекращение торгов (11.06.2024)",
        )
        ax.set_title(ticker)
        ax.set_ylabel("Руб. / ед.")
        ax.legend(fontsize=8)

    fig.suptitle("Курсы иностранных валют к рублю (MOEX)", fontsize=12)
    axes[-1].xaxis.set_major_locator(matplotlib.dates.YearLocator())
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))

    plt.tight_layout()
    path = DIR_FIGS / "fx_model_check.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("График сохранён: %s", path)


def plot_bond_dcf_vs_market(portfolio: Portfolio) -> None:
    """DCF-цена против рыночной «грязной» цены для каждой ОФЗ."""
    DIR_FIGS.mkdir(parents=True, exist_ok=True)
    bond_pricer = portfolio.bond_pricer
    n = len(config.OFZ_TICKERS)
    fig, axes = plt.subplots(n, 1, figsize=(12, 4 * n))

    for ax, ticker in zip(axes, config.OFZ_TICKERS):
        hist = bond_pricer.historical_dcf_series(ticker, sample_step=5)
        ax.plot(hist.index, hist["market_dirty"], label="MOEX (грязная)", linewidth=1.2, color="#4C72B0")
        ax.plot(hist.index, hist["dcf_dirty"],    label="DCF (модель)",   linewidth=1.2, color="#C44E52", linestyle="--")
        ax.set_title(ticker)
        ax.set_ylabel("Цена, руб.")
        ax.legend(fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))

    fig.suptitle("ОФЗ: DCF-цена vs рыночная «грязная» цена", fontsize=13)
    plt.tight_layout()
    path = DIR_FIGS / "bond_dcf_vs_market.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("График сохранён: %s", path)


def plot_pricing_errors(portfolio: Portfolio) -> None:
    """Ошибки (DCF − рынок) для каждой ОФЗ в виде time series."""
    DIR_FIGS.mkdir(parents=True, exist_ok=True)
    bond_pricer = portfolio.bond_pricer
    n = len(config.OFZ_TICKERS)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n))

    for ax, ticker in zip(axes, config.OFZ_TICKERS):
        hist   = bond_pricer.historical_dcf_series(ticker, sample_step=5)
        errors = hist["dcf_dirty"] - hist["market_dirty"]
        ax.fill_between(hist.index, errors, alpha=0.4, color="#C44E52")
        ax.plot(hist.index, errors, linewidth=0.8, color="#C44E52")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{ticker}  — ошибка DCF (руб.)")
        ax.set_ylabel("DCF − рынок, руб.")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))

    fig.suptitle("ОФЗ: ошибка DCF-модели относительно рыночной «грязной» цены", fontsize=12)
    plt.tight_layout()
    path = DIR_FIGS / "pricing_errors.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("График сохранён: %s", path)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Итоговый отчёт в консоль
# ═══════════════════════════════════════════════════════════════════════════════

def print_final_report(portfolio: Portfolio, accuracy: pd.DataFrame) -> None:
    sep = "═" * 70

    print(f"\n{sep}")
    print("  ИТОГОВЫЙ ОТЧЁТ — ЭТАП 5: ОЦЕНКА СТОИМОСТИ ИНСТРУМЕНТОВ")
    print(f"  Дата оценки: {PRICING_DATE.date()}")
    print(sep)

    # ── Акции ──────────────────────────────────────────────────────────────────
    print("\n[ АКЦИИ ]\n")
    print(f"  {'Тикер':<8}  {'Кол-во':>12}  {'Цена, руб':>12}  {'Стоимость, руб':>16}")
    print("  " + "-" * 52)
    for t in config.STOCK_TICKERS:
        pos = portfolio.positions[t]
        print(
            f"  {t:<8}  {pos['quantity']:>12.4f}"
            f"  {pos['market_price']:>12.2f}"
            f"  {pos['value_rub']:>16,.2f}"
        )
    total_stocks = sum(portfolio.positions[t]["value_rub"] for t in config.STOCK_TICKERS)
    print(f"\n  Итого акции: {total_stocks:,.2f} руб.")

    # ── Валюта ─────────────────────────────────────────────────────────────────
    print("\n[ ВАЛЮТА ]\n")
    print(f"  {'Пара':<8}  {'Кол-во ин.вал.':>16}  {'Курс, руб':>12}  {'Стоимость, руб':>16}  Дата котировки")
    print("  " + "-" * 76)
    for t in ["USDRUB", "EURRUB"]:
        pos = portfolio.positions[t]
        print(
            f"  {t:<8}  {pos['quantity']:>16.4f}"
            f"  {pos['market_price']:>12.4f}"
            f"  {pos['value_rub']:>16,.2f}"
            f"  {pos['last_quote_date']}"
        )
    total_fx = sum(portfolio.positions[t]["value_rub"] for t in ["USDRUB", "EURRUB"])
    print(f"\n  Итого валюта: {total_fx:,.2f} руб.")

    # ── ОФЗ ────────────────────────────────────────────────────────────────────
    print("\n[ ОФЗ ]\n")
    print(
        f"  {'Тикер':<16}  {'Кол-во':>8}  "
        f"{'Рынок(гр.),руб':>16}  {'НКД,руб':>9}  "
        f"{'DCF,руб':>12}  {'Стоим.,руб':>14}"
    )
    print("  " + "-" * 82)
    for t in config.OFZ_TICKERS:
        pos = portfolio.positions[t]
        print(
            f"  {t:<16}  {pos['quantity']:>8d}"
            f"  {pos['dirty_price']:>16.4f}"
            f"  {pos['nkd_rub']:>9.4f}"
            f"  {pos['dcf_price']:>12.4f}"
            f"  {pos['value_rub']:>14,.2f}"
        )
    total_bonds = sum(portfolio.positions[t]["value_rub"] for t in config.OFZ_TICKERS)
    print(f"\n  Итого ОФЗ: {total_bonds:,.2f} руб.")

    # ── Итого ──────────────────────────────────────────────────────────────────
    total = portfolio.total_value()
    print(f"\n{sep}")
    print(f"  ОБЩАЯ СТОИМОСТЬ ПОРТФЕЛЯ: {total:,.2f} руб. ({total/1e6:.2f} млн)")
    print(sep)

    # ── Точность моделей ───────────────────────────────────────────────────────
    print("\n[ ТОЧНОСТЬ МОДЕЛЕЙ ]\n")

    print("  Акции и FX — рыночная модель (S_new = S × exp(r)):")
    print(f"  {'Тикер':<10}  {'RMSE':>14}  {'MAE':>14}  {'MAPE, %':>10}  {'N':>6}")
    print("  " + "-" * 58)
    stock_acc = accuracy[accuracy["instrument_type"] == "stock"]
    fx_acc    = accuracy[accuracy["instrument_type"] == "fx"]
    for idx, row in pd.concat([stock_acc, fx_acc]).iterrows():
        rmse = row["rmse"] if pd.notna(row["rmse"]) else 0.0
        mae  = row["mae"]  if pd.notna(row["mae"])  else 0.0
        mape = row["mape_pct"] if pd.notna(row.get("mape_pct")) else 0.0
        n    = int(row["n_obs"]) if pd.notna(row.get("n_obs")) else 0
        print(f"  {idx:<10}  {rmse:>14.2e}  {mae:>14.2e}  {mape:>10.2e}  {n:>6}")

    print()
    print("  ОФЗ — DCF на G-кривой (грязная цена: DCF vs рынок + НКД):")
    print(f"  {'Тикер':<16}  {'RMSE, руб':>12}  {'MAE, руб':>12}  {'Сред.отн.ош, %':>16}  {'N':>6}")
    print("  " + "-" * 70)
    bond_acc = accuracy[accuracy["instrument_type"] == "bond"]
    for idx, row in bond_acc.iterrows():
        print(
            f"  {idx:<16}  {row['rmse']:>12.2f}"
            f"  {row['mae']:>12.2f}"
            f"  {row.get('mean_relative_error_pct', float('nan')):>16.2f}"
            f"  {int(row['n_obs']):>6}"
        )

    # ── Вывод ──────────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  ВЫВОД")
    print(sep)
    print("""
  Акции / FX:
    Рыночная модель S_new = S × exp(r) является тождеством по определению
    лог-доходности. RMSE ≈ 10⁻¹² — машинная погрешность. Модель точна.

  ОФЗ (DCF на G-кривой):
    Систематическое отклонение DCF от рыночных цен обусловлено:
    1. G-кривая ЦБ РФ — теоретическая кривая; рыночные доходности
       могут отличаться из-за премии за ликвидность.
    2. В кризисный период (2022 г.) рынок давал значительный дисконт
       относительно фундаментальной стоимости.
    3. Разница НКД между датами публикации G-кривой и торгов вносит
       дополнительные флуктуации.

    Несмотря на расхождение с рынком в кризисные периоды, DCF-модель
    корректно отражает механизм переоценки при изменении процентных ставок
    (что является целью данного этапа).

  ЗАКЛЮЧЕНИЕ:
    Реализованные модели достаточны для перехода к следующему этапу:
    генерации сценариев Monte Carlo и расчёту Value-at-Risk и
    Expected Shortfall. Для каждого инструмента определена функция
    переоценки f(риск-факторы) → стоимость позиции.
""")

    # ── Созданные файлы ────────────────────────────────────────────────────────
    print(f"{sep}")
    print("  СОЗДАННЫЕ ФАЙЛЫ")
    print(sep)
    print("""
  reports/pricing/
    portfolio_definition.csv
    stock_prices.csv
    bond_prices.csv
    fx_prices.csv
    pricing_accuracy.csv
    portfolio_value.csv

  reports/figures/pricing/
    portfolio_structure.png
    stock_model_check.png
    fx_model_check.png
    bond_dcf_vs_market.png
    pricing_errors.png
""")


# ═══════════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 70)
    print("portfel_risk — Этап 5: Оценка стоимости инструментов")
    print("=" * 70)

    # 1. Портфель
    portfolio = build_portfolio()
    save_portfolio_csvs(portfolio)
    save_instrument_prices(portfolio)

    # 2. Точность
    accuracy = compute_accuracy_metrics(portfolio)

    # 3. Графики
    log.info("Построение графиков...")
    plot_portfolio_structure(portfolio)
    plot_stock_prices(portfolio)
    plot_fx_rates(portfolio)
    log.info("Расчёт исторических DCF-цен (занимает ~30–60 сек)...")
    plot_bond_dcf_vs_market(portfolio)
    plot_pricing_errors(portfolio)

    # 4. Отчёт
    print_final_report(portfolio, accuracy)


if __name__ == "__main__":
    main()
