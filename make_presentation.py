"""
Generate a PowerPoint deck for the market risk project defense.

The script uses already computed CSV/PNG artifacts from reports/ and does not
rerun project calculations.

Output:
    reports/presentation/market_risk_presentation.pptx
"""

from __future__ import annotations

import math
import os
import posixpath
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from statistics import NormalDist
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.chart.data import CategoryChartData


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
OUT_DIR = REPORTS / "presentation"
OUT_PPTX = OUT_DIR / "market_risk_presentation.pptx"
OUT_NOTES = OUT_DIR / "market_risk_speaker_notes.md"
PRES_FIGS = FIGS / "presentation"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

NAVY = RGBColor(16, 38, 71)
BLUE = RGBColor(44, 96, 160)
SKY = RGBColor(217, 230, 246)
GRAY = RGBColor(93, 105, 118)
LIGHT_GRAY = RGBColor(241, 244, 248)
MID_GRAY = RGBColor(205, 213, 224)
GREEN = RGBColor(40, 130, 95)
RED = RGBColor(186, 66, 70)
ORANGE = RGBColor(221, 132, 58)
WHITE = RGBColor(255, 255, 255)


@dataclass
class DeckState:
    prs: Presentation
    used_figures: list[str]
    missing_figures: list[str]
    slide_titles: list[str]
    notes: list[str]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def fig_path(relative: str, state: DeckState | None = None) -> Path | None:
    path = FIGS / relative
    if path.exists():
        if state is not None:
            state.used_figures.append(rel(path))
        return path
    if state is not None:
        state.missing_figures.append(rel(path))
    return None


def set_run(run, size=18, bold=False, color=NAVY):
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_textbox(slide, x, y, w, h, text, size=18, color=NAVY, bold=False,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, fill=None):
    box = slide.shapes.add_textbox(x, y, w, h)
    if fill is not None:
        box.fill.solid()
        box.fill.fore_color.rgb = fill
        box.line.color.rgb = fill
    tf = box.text_frame
    tf.clear()
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    set_run(run, size=size, bold=bold, color=color)
    return box


def add_title(slide, title: str, kicker: str | None = None):
    if kicker:
        add_textbox(slide, Inches(0.55), Inches(0.18), Inches(4.2), Inches(0.22),
                    kicker.upper(), size=8.5, color=BLUE, bold=True)
    add_textbox(slide, Inches(0.55), Inches(0.42), Inches(11.8), Inches(0.55),
                title, size=25, color=NAVY, bold=True)
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.05), Inches(12.2), Inches(0.015)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = MID_GRAY
    line.line.color.rgb = MID_GRAY


def add_footer(slide, n: int):
    add_textbox(slide, Inches(11.9), Inches(7.15), Inches(0.8), Inches(0.2),
                f"{n:02d}", size=8, color=GRAY, align=PP_ALIGN.RIGHT)


def add_bullets(slide, items, x, y, w, h, size=15):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.color.rgb = NAVY
        p.space_after = Pt(6)
    return box


def add_metric_card(slide, x, y, w, h, value, label, color=BLUE):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT_GRAY
    shape.line.color.rgb = MID_GRAY
    add_textbox(slide, x + Inches(0.12), y + Inches(0.12), w - Inches(0.24), Inches(0.45),
                value, size=24, bold=True, color=color, align=PP_ALIGN.CENTER)
    add_textbox(slide, x + Inches(0.12), y + Inches(0.72), w - Inches(0.24), Inches(0.35),
                label, size=10, color=GRAY, align=PP_ALIGN.CENTER)


def add_image_fit(slide, image_path: Path | None, x, y, w, h, placeholder: str):
    if image_path is None:
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
        shape.fill.solid()
        shape.fill.fore_color.rgb = LIGHT_GRAY
        shape.line.color.rgb = MID_GRAY
        add_textbox(slide, x + Inches(0.15), y + h / 2 - Inches(0.2), w - Inches(0.3),
                    Inches(0.45), placeholder, size=13, color=GRAY,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        return

    with Image.open(image_path) as img:
        iw, ih = img.size
    target_ratio = w / h
    img_ratio = iw / ih
    if img_ratio > target_ratio:
        pic_w = w
        pic_h = w / img_ratio
        pic_x = x
        pic_y = y + (h - pic_h) / 2
    else:
        pic_h = h
        pic_w = h * img_ratio
        pic_x = x + (w - pic_w) / 2
        pic_y = y
    slide.shapes.add_picture(str(image_path), pic_x, pic_y, width=pic_w, height=pic_h)


def add_table(slide, rows, x, y, w, h, header_fill=NAVY, font_size=10):
    n_rows = len(rows)
    n_cols = len(rows[0]) if rows else 1
    table_shape = slide.shapes.add_table(n_rows, n_cols, x, y, w, h)
    table = table_shape.table
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(val)
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
                color = WHITE
                bold = True
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT_GRAY
                color = NAVY
                bold = False
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for run in p.runs:
                    set_run(run, size=font_size, bold=bold, color=color)
    return table_shape


def add_slide(state: DeckState, title: str, notes: str, kicker: str | None = None):
    slide = state.prs.slides.add_slide(state.prs.slide_layouts[6])
    add_title(slide, title, kicker)
    state.slide_titles.append(title)
    state.notes.append(notes)
    add_footer(slide, len(state.slide_titles))
    return slide


def add_pipeline(slide):
    labels = ["Данные", "Риск-\nфакторы", "PCA /\nстатистика", "Модели",
              "Pricing", "Monte\nCarlo", "VaR / ES", "Backtesting"]
    x0, y = Inches(0.75), Inches(2.6)
    box_w, box_h, gap = Inches(1.35), Inches(0.72), Inches(0.18)
    for i, label in enumerate(labels):
        x = x0 + i * (box_w + gap)
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, box_w, box_h)
        shape.fill.solid()
        shape.fill.fore_color.rgb = SKY if i not in (5, 6, 7) else RGBColor(230, 239, 235)
        shape.line.color.rgb = BLUE if i not in (5, 6, 7) else GREEN
        add_textbox(slide, x + Inches(0.04), y + Inches(0.12), box_w - Inches(0.08),
                    Inches(0.45), label, size=11, bold=True, color=NAVY,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if i < len(labels) - 1:
            arr = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, x + box_w - Inches(0.02), y + Inches(0.22),
                gap + Inches(0.04), Inches(0.28)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MID_GRAY
            arr.line.color.rgb = MID_GRAY


def add_flow(slide, labels, x0, y, box_w, box_h, gap):
    for i, label in enumerate(labels):
        x = x0 + i * (box_w + gap)
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, box_w, box_h)
        shape.fill.solid()
        shape.fill.fore_color.rgb = LIGHT_GRAY
        shape.line.color.rgb = MID_GRAY
        add_textbox(slide, x + Inches(0.08), y + Inches(0.13), box_w - Inches(0.16),
                    box_h - Inches(0.22), label, size=12, bold=True, color=NAVY,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if i < len(labels) - 1:
            arr = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, x + box_w + Inches(0.03), y + Inches(0.25),
                gap - Inches(0.06), Inches(0.28)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = BLUE
            arr.line.color.rgb = BLUE


def get_portfolio_total() -> float:
    df = read_csv(REPORTS / "pricing" / "portfolio_definition.csv")
    if "value_rub" in df:
        return float(df["value_rub"].sum())
    info = read_csv(REPORTS / "risk" / "monte_carlo_results.csv")
    if not info.empty and {"parameter", "value"}.issubset(info.columns):
        row = info[info["parameter"] == "portfolio_value_rub"]
        if not row.empty:
            return float(row.iloc[0]["value"])
    return 260_000_000.0


def fmt_m(value: float) -> str:
    return f"{value / 1e6:.2f} млн"


def setup_plot_style() -> None:
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 190,
        "font.size": 14,
        "axes.titlesize": 18,
        "axes.labelsize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, name: str) -> Path:
    PRES_FIGS.mkdir(parents=True, exist_ok=True)
    path = PRES_FIGS / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def generate_presentation_figures() -> None:
    setup_plot_style()
    make_portfolio_pie()
    make_stock_distribution_qq()
    make_garch_focus()
    make_ou_focus()
    make_bond_pricing_focus()
    make_mc_trajectories()
    make_backtesting_focus()
    make_tests_matrix()


def make_portfolio_pie() -> None:
    df = read_csv(REPORTS / "pricing" / "portfolio_value.csv")
    if df.empty or "type" not in df or "total_value_rub" not in df:
        return
    mapping = {"fx": "FX", "bond": "ОФЗ", "stock": "Акции"}
    labels = [mapping.get(str(t), str(t)) for t in df["type"]]
    values = df["total_value_rub"].astype(float).values
    colors = ["#2F5E9E", "#4C9A73", "#D98B3A"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors[: len(values)],
        textprops={"fontsize": 14, "color": "#102647"},
        wedgeprops={"linewidth": 1.5, "edgecolor": "white"},
    )
    for t in autotexts:
        t.set_fontsize(15)
        t.set_fontweight("bold")
        t.set_color("white")
    ax.set_title("Структура портфеля по стоимости")
    ax.axis("equal")
    save_fig(fig, "portfolio_pie.png")


def make_stock_distribution_qq() -> None:
    rf = pd.read_csv(ROOT / "data" / "processed" / "all_risk_factors.csv", index_col=0, parse_dates=True)
    tickers = ["SBER", "GAZP", "LKOH"]
    nd = NormalDist()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for j, ticker in enumerate(tickers):
        x = rf[ticker].dropna().values * 100
        axes[0, j].hist(x, bins=55, color="#2F5E9E", alpha=0.82, density=True)
        axes[0, j].axvline(0, color="#102647", lw=1.2)
        axes[0, j].set_title(f"{ticker}: распределение")
        axes[0, j].set_xlabel("Доходность, %")
        axes[0, j].set_ylabel("Плотность" if j == 0 else "")

        xs = np.sort(x)
        n = len(xs)
        probs = (np.arange(1, n + 1) - 0.5) / n
        q = np.array([nd.inv_cdf(float(p)) for p in probs])
        q = q * np.std(xs, ddof=1) + np.mean(xs)
        axes[1, j].scatter(q, xs, s=10, color="#D98B3A", alpha=0.55)
        mn, mx = min(q.min(), xs.min()), max(q.max(), xs.max())
        axes[1, j].plot([mn, mx], [mn, mx], color="#102647", lw=1.4)
        axes[1, j].set_title(f"{ticker}: QQ-график")
        axes[1, j].set_xlabel("Нормальные квантили")
        axes[1, j].set_ylabel("Факт. квантили" if j == 0 else "")
    fig.suptitle("Тяжёлые хвосты на примере трёх акций", fontsize=20, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "stocks_distribution_qq_focus.png")


def _garch_sigma(series: pd.Series, params: pd.Series) -> pd.Series:
    r = series.dropna().astype(float)
    mu = float(params["mu"])
    omega = float(params["omega"])
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    eps = r.values - mu
    sig2 = np.empty(len(eps))
    sig2[0] = omega / max(1.0 - alpha - beta, 1e-9)
    for i in range(1, len(eps)):
        sig2[i] = omega + alpha * eps[i - 1] ** 2 + beta * sig2[i - 1]
    return pd.Series(np.sqrt(sig2), index=r.index)


def make_garch_focus() -> None:
    rf = pd.read_csv(ROOT / "data" / "processed" / "all_risk_factors.csv", index_col=0, parse_dates=True)
    params = pd.read_csv(REPORTS / "models" / "model_parameters.csv").set_index("factor")
    ticker = "SBER"
    r = rf[ticker].dropna()
    sigma = _garch_sigma(r, params.loc[ticker])
    fig, ax1 = plt.subplots(figsize=(14, 5.8))
    ax1.plot(r.index, r.values * 100, color="#9AA6B2", lw=1.0, label="Дневная доходность")
    ax1.axhline(0, color="#102647", lw=0.8)
    ax1.set_ylabel("Доходность, %")
    ax1.set_title("GARCH: доходность и условная волатильность на примере SBER")
    ax2 = ax1.twinx()
    ax2.plot(sigma.index, sigma.values * 100, color="#D64545", lw=2.4, label="Условная волатильность GARCH")
    ax2.set_ylabel("Волатильность, %")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "garch_focus_sber.png")


def make_ou_focus() -> None:
    zcyc = pd.read_csv(ROOT / "data" / "processed" / "yield_curve_processed.csv", index_col=0, parse_dates=True)
    params = pd.read_csv(REPORTS / "models" / "model_parameters.csv").set_index("factor")
    tenor = "y_10.00"
    s = zcyc[tenor].dropna()
    p = params.loc[tenor]
    theta = float(p["theta"])
    kappa = float(p["kappa"])
    start = float(s.iloc[-1])
    horizon = 252
    t = np.arange(horizon + 1) / 252
    expected = theta + (start - theta) * np.exp(-kappa * t)
    future_idx = pd.date_range(s.index[-1], periods=horizon + 1, freq="B")
    fig, ax = plt.subplots(figsize=(14, 5.8))
    ax.plot(s.index, s.values, color="#2F5E9E", lw=2.0, label="Исторический уровень 10Y")
    ax.plot(future_idx, expected, color="#D98B3A", lw=2.8, label="Ожидаемая OU-траектория")
    ax.axhline(theta, color="#4C9A73", lw=2.0, ls="--", label=f"Долгосрочный уровень θ ≈ {theta:.1f}%")
    ax.set_title("OU / Vasicek: возврат процентной ставки к долгосрочному уровню")
    ax.set_ylabel("Ставка, % годовых")
    ax.legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "ou_focus_10y.png")


def make_bond_pricing_focus() -> None:
    # Rebuild a clean one-bond chart from the same pricing engine.
    import pricing
    ticker = "SU26232RMFS7"
    pricer = pricing.BondPricer()
    hist = pricer.historical_dcf_series(ticker, sample_step=10)
    fig, ax = plt.subplots(figsize=(14, 5.8))
    ax.plot(hist.index, hist["market_dirty"], color="#2F5E9E", lw=2.4, label="Рынок + НКД")
    ax.plot(hist.index, hist["dcf_dirty"], color="#D98B3A", lw=2.4, label="DCF по G-кривой")
    ax.set_title(f"Pricing ОФЗ: рыночная цена vs DCF ({ticker})")
    ax.set_ylabel("Цена, руб. за облигацию")
    ax.legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "bond_dcf_single.png")


def make_mc_trajectories() -> None:
    pnl = read_csv(REPORTS / "risk" / "pnl_distribution.csv")
    if pnl.empty or "pnl_10d" not in pnl:
        return
    baseline = get_portfolio_total()
    sample = pnl["pnl_10d"].sample(20, random_state=7).values
    days = np.array([0, 10])
    fig, ax = plt.subplots(figsize=(14, 5.8))
    for value in sample:
        path = np.array([baseline, baseline + value]) / 1e6
        ax.plot(days, path, lw=3.0, alpha=0.72, color="#2F5E9E" if value >= 0 else "#D64545")
    ax.axhline(baseline / 1e6, color="#102647", lw=2.0, ls="--", label="Текущая стоимость")
    ax.set_title("Monte Carlo: 20 случайных сценариев стоимости портфеля")
    ax.set_xlabel("Горизонт, торговые дни")
    ax.set_ylabel("Стоимость портфеля, млн руб.")
    ax.set_xticks([0, 10])
    ax.legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "mc_20_portfolio_trajectories.png")


def make_backtesting_focus() -> None:
    bt = pd.read_csv(REPORTS / "backtesting" / "backtesting_results.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(14, 5.8))
    ax.plot(bt["date"], bt["pnl_total"] / 1e6, color="#2F5E9E", lw=2.0, label="Фактический P&L")
    ax.plot(bt["date"], -bt["var_total"] / 1e6, color="#D64545", lw=2.4, label="-VaR 99%")
    viol = bt[bt["violation"] == 1]
    if not viol.empty:
        ax.scatter(viol["date"], viol["pnl_total"] / 1e6, color="#D64545", s=85, zorder=5, label="Нарушения")
    ax.axhline(0, color="#102647", lw=1.0)
    ax.set_title("Backtesting 2025: P&L против прогнозного VaR")
    ax.set_ylabel("Млн руб.")
    ax.legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "backtesting_full_focus.png")


def make_tests_matrix() -> None:
    kupiec = pd.read_csv(REPORTS / "backtesting" / "kupiec_results.csv").set_index("portfolio")
    christ = pd.read_csv(REPORTS / "backtesting" / "christoffersen_results.csv").set_index("portfolio")
    ht = pd.read_csv(REPORTS / "backtesting" / "hurlin_tokpavi_results.csv").set_index("portfolio")
    portfolios = ["Full", "Stocks", "Bonds", "FX"]
    tests = [("Kupiec", kupiec), ("Christoffersen", christ), ("Hurlin–Tokpavi", ht)]
    matrix = np.zeros((len(portfolios), len(tests)))
    labels = []
    for i, p in enumerate(portfolios):
        row = []
        for j, (_, df) in enumerate(tests):
            reject = bool(df.loc[p, "reject_5pct"])
            matrix[i, j] = 0 if reject else 1
            row.append("ОТКЛ." if reject else "OK")
        labels.append(row)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    cmap = matplotlib.colors.ListedColormap(["#D64545", "#4C9A73"])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(tests)), [t[0] for t in tests])
    ax.set_yticks(range(len(portfolios)), ["Полный", "Акции", "ОФЗ", "FX"])
    for i in range(len(portfolios)):
        for j in range(len(tests)):
            ax.text(j, i, labels[i][j], ha="center", va="center",
                    color="white", fontsize=16, fontweight="bold")
    ax.set_title("Результаты статистических тестов VaR")
    ax.tick_params(length=0)
    fig.tight_layout()
    save_fig(fig, "backtesting_tests_matrix.png")


def add_notes_to_pptx(pptx_path: Path, notes: list[str]) -> None:
    """Inject simple speaker notes into the pptx package."""
    tmp_path = pptx_path.with_suffix(".tmp.pptx")
    if tmp_path.exists():
        tmp_path.unlink()

    ns_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("", ns_ct)

    with zipfile.ZipFile(pptx_path, "r") as zin:
        names = set(zin.namelist())
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)

                if item.filename == "[Content_Types].xml":
                    root = ET.fromstring(data)
                    existing = {el.attrib.get("PartName") for el in root}
                    for i in range(1, len(notes) + 1):
                        part = f"/ppt/notesSlides/notesSlide{i}.xml"
                        if part not in existing:
                            override = ET.SubElement(root, f"{{{ns_ct}}}Override")
                            override.set("PartName", part)
                            override.set(
                                "ContentType",
                                "application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml",
                            )
                    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)

                elif re.match(r"ppt/slides/_rels/slide\d+\.xml\.rels$", item.filename):
                    slide_no = int(re.search(r"slide(\d+)\.xml\.rels", item.filename).group(1))
                    if slide_no <= len(notes):
                        root = ET.fromstring(data)
                        ids = []
                        for el in root:
                            rid = el.attrib.get("Id", "")
                            if rid.startswith("rId") and rid[3:].isdigit():
                                ids.append(int(rid[3:]))
                        new_id = f"rId{max(ids, default=0) + 1}"
                        rel_el = ET.SubElement(root, f"{{{ns_rel}}}Relationship")
                        rel_el.set("Id", new_id)
                        rel_el.set(
                            "Type",
                            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide",
                        )
                        rel_el.set("Target", f"../notesSlides/notesSlide{slide_no}.xml")
                        data = ET.tostring(root, encoding="utf-8", xml_declaration=True)

                zout.writestr(item, data)

            for i, note in enumerate(notes, start=1):
                note_xml = build_notes_xml(note)
                zout.writestr(f"ppt/notesSlides/notesSlide{i}.xml", note_xml)

    shutil.move(tmp_path, pptx_path)


def xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_notes_xml(note: str) -> str:
    paragraphs = []
    for line in note.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        paragraphs.append(
            f"<a:p><a:r><a:rPr lang=\"ru-RU\" sz=\"1200\"/><a:t>{xml_escape(line)}</a:t></a:r></a:p>"
        )
    if not paragraphs:
        paragraphs = ["<a:p/>"]
    body = "".join(paragraphs)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr>
        <a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm>
      </p:grpSpPr>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="Notes Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="685800" y="914400"/><a:ext cx="7772400" cy="4572000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
        <p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>{body}</p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:notes>"""


def build_deck() -> DeckState:
    generate_presentation_figures()
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    state = DeckState(prs=prs, used_figures=[], missing_figures=[], slide_titles=[], notes=[])

    total_value = get_portfolio_total()
    var_df = read_csv(REPORTS / "risk" / "var_results.csv")
    es_df = read_csv(REPORTS / "risk" / "es_results.csv")
    bt_summary = read_csv(REPORTS / "backtesting" / "subportfolio_summary.csv")
    full_summary = read_csv(REPORTS / "backtesting" / "portfolio_summary.csv")
    if not full_summary.empty and not bt_summary.empty:
        bt_all = pd.concat([full_summary, bt_summary], ignore_index=True)
    elif not full_summary.empty:
        bt_all = full_summary
    else:
        bt_all = bt_summary

    # 1
    slide = add_slide(
        state,
        "Оценка рыночного риска портфеля методом Monte Carlo",
        """Начинаю с постановки: цель проекта — построить полный цикл оценки рыночного риска учебного портфеля.
На защите важно подчеркнуть, что это не только расчет VaR, а весь pipeline от источников данных до backtesting.
Портфель состоит из ОФЗ, российских акций и крупных валютных позиций.
Основные меры риска — VaR 99% и Expected Shortfall 97.5%.
Отдельный фокус презентации — интерпретация результатов backtesting, особенно валютного блока.
В конце покажу, какие части модели статистически проходят проверку, а где выявлено ограничение спецификации.""",
    )
    add_textbox(slide, Inches(0.7), Inches(2.25), Inches(7.0), Inches(0.7),
                "VaR 99%  ·  Expected Shortfall 97.5%  ·  Backtesting", size=22, color=BLUE, bold=True)
    add_metric_card(slide, Inches(0.75), Inches(3.55), Inches(2.2), Inches(1.2), "260 млн", "стоимость портфеля", BLUE)
    add_metric_card(slide, Inches(3.25), Inches(3.55), Inches(2.2), Inches(1.2), "10 000", "сценариев MC", GREEN)
    add_metric_card(slide, Inches(5.75), Inches(3.55), Inches(2.2), Inches(1.2), "2025", "backtesting", ORANGE)
    add_image_fit(slide, fig_path("risk/var_comparison.png", state), Inches(8.3), Inches(1.55), Inches(4.5), Inches(4.9), "График VaR/ES не найден")

    # 2
    slide = add_slide(
        state,
        "Постановка задачи",
        """На этом слайде коротко фиксирую требования задачи.
Нужно оценить риск портфеля на горизонтах один и десять торговых дней.
В качестве мер риска выбраны VaR 99% и Expected Shortfall 97.5%, потому что они отражают разные уровни хвоста убытков.
Состав портфеля задан техническим заданием: пять ОФЗ, десять акций и валютные позиции в долларах и евро.
Backtesting за 2025 год нужен, чтобы проверить не только итоговую цифру риска, но и качество прогнозов ex ante.
Это задает структуру всей презентации: данные, факторы, модели, pricing, риск и валидация.""",
        "Задача",
    )
    add_bullets(slide, ["оценить рыночный риск", "горизонты 1 и 10 дней", "VaR 99%, ES 97.5%", "backtesting за 2025 год"],
                Inches(0.75), Inches(1.55), Inches(3.55), Inches(2.05), size=17)
    add_textbox(slide, Inches(0.8), Inches(4.0), Inches(4.25), Inches(1.15),
                "Бизнес-задача: оценить максимально возможные потери инвестиционного портфеля и проверить качество модели на истории 2025 года.",
                size=16, color=GRAY)
    add_image_fit(slide, fig_path("presentation/portfolio_pie.png", state), Inches(5.3), Inches(1.25), Inches(5.6), Inches(4.55), "portfolio_pie.png не найден")
    add_metric_card(slide, Inches(10.95), Inches(2.35), Inches(1.55), Inches(1.05), "≈260", "млн руб.", BLUE)
    add_textbox(slide, Inches(5.6), Inches(6.05), Inches(5.0), Inches(0.45),
                "Валютные позиции доминируют в стоимости портфеля.", size=15, color=GRAY, align=PP_ALIGN.CENTER)

    # 3
    slide = add_slide(
        state,
        "Общий pipeline",
        """Здесь показываю архитектуру проекта как последовательный воспроизводимый pipeline.
Сначала загружаются данные из первоисточников, затем они приводятся к единому календарю и превращаются в риск-факторы.
После этого идет статистический анализ и PCA, который помогает понять структуру факторов.
Дальше выбираются стохастические модели и оцениваются их параметры.
Pricing engine переводит сценарии риск-факторов в стоимость портфеля и P&L.
Финальные шаги — Monte Carlo, расчет VaR/ES и backtesting.""",
        "Архитектура",
    )
    add_pipeline(slide)
    add_textbox(slide, Inches(1.0), Inches(4.2), Inches(11.1), Inches(0.55),
                "Каждый этап сохраняет промежуточные CSV и PNG, поэтому результаты можно проверить отдельно.", size=17, color=GRAY, align=PP_ALIGN.CENTER)

    # 4
    slide = add_slide(
        state,
        "Данные и источники",
        """Этот слайд закрывает вопрос происхождения данных.
Для ставок используется G-кривая ЦБ РФ, это источник для процентного риска и DCF по ОФЗ.
MOEX ISS используется для акций, ОФЗ, индексов и биржевых валютных рядов.
Brent загружается через Yahoo Finance как внешний рыночный фактор.
Период данных — с начала 2021 года до начала 2026 года, что покрывает стрессовый период 2022 года и backtesting 2025.
На защите важно отдельно сказать: FX-данные MOEX после июня 2024 имеют ограничение, и это проявляется в backtesting.""",
        "Данные",
    )
    rows = [["Источник", "Данные", "Роль в модели"],
            ["ЦБ РФ", "G-кривая 0.25–30 лет", "ставки / DCF ОФЗ"],
            ["MOEX ISS", "акции, ОФЗ, индексы, FX", "рыночные факторы"],
            ["Yahoo Finance", "Brent BZ=F", "сырьевой фактор"]]
    add_table(slide, rows, Inches(0.85), Inches(1.45), Inches(11.6), Inches(2.4), font_size=13)
    add_textbox(slide, Inches(0.95), Inches(4.2), Inches(4.4), Inches(1.1),
                "Загружены цены, ставки, купоны и индексы. Разные источники нужны, потому что процентные ставки, биржевые инструменты и Brent публикуются разными площадками.",
                size=14, color=GRAY)
    add_flow(slide, ["Источник", "Тип данных", "Использование\nв модели"],
             Inches(6.1), Inches(4.45), Inches(1.75), Inches(0.72), Inches(0.55))
    add_metric_card(slide, Inches(1.0), Inches(5.75), Inches(2.6), Inches(0.75), "2021–2025", "период", BLUE)
    add_metric_card(slide, Inches(4.0), Inches(5.75), Inches(2.6), Inches(0.75), "27", "риск-факторов", GREEN)

    # 5
    slide = add_slide(
        state,
        "Риск-факторы",
        """Здесь объясняю, какие именно риск-факторы вошли в модель.
Всего используется 27 исходных факторов: десять акций, две валютные пары, два индекса, Brent и двенадцать теноров G-кривой.
Для ценовых факторов используются логарифмические доходности.
Для ставок используются первые разности, потому что процентный риск естественно измерять изменениями уровней ставок.
Индексы и Brent не входят напрямую в портфель, но помогают описать рыночную среду и корреляции.
Такой набор факторов покрывает фондовый, валютный, сырьевой и процентный риск.""",
        "Факторы",
    )
    chart_data = CategoryChartData()
    chart_data.categories = ["Акции", "FX", "Индексы", "Brent", "G-кривая"]
    chart_data.add_series("Факторы", (10, 2, 2, 1, 12))
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.85), Inches(1.55), Inches(7.0), Inches(4.7), chart_data
    ).chart
    chart.has_legend = False
    chart.value_axis.has_major_gridlines = False
    chart.category_axis.tick_labels.font.size = Pt(11)
    chart.value_axis.tick_labels.font.size = Pt(10)
    chart.plots[0].series[0].format.fill.solid()
    chart.plots[0].series[0].format.fill.fore_color.rgb = BLUE
    add_metric_card(slide, Inches(8.6), Inches(1.75), Inches(2.9), Inches(1.25), "27", "исходных риск-факторов", BLUE)
    add_metric_card(slide, Inches(8.6), Inches(3.25), Inches(2.9), Inches(1.25), "12", "теноров G-кривой", GREEN)
    add_textbox(slide, Inches(8.45), Inches(4.85), Inches(3.4), Inches(1.0),
                "Примеры: SBER, GAZP, LKOH; USD/RUB, EUR/RUB; ставки 2Y, 5Y, 10Y; Brent.",
                size=13, color=GRAY)
    add_flow(slide, ["История", "Доходности", "Факторы", "Monte Carlo"],
             Inches(0.95), Inches(6.15), Inches(1.55), Inches(0.45), Inches(0.28))

    # 6
    slide = add_slide(
        state,
        "PCA и корреляции",
        """PCA нужен как аналитический инструмент: он показывает, насколько факторы сжимаются в несколько общих движений.
Перед PCA факторы стандартизируются, поэтому компоненты не зависят от масштаба переменных.
Результат: 13 компонент объясняют около 95.1% дисперсии.
Важно не сказать, что PCA используется внутри Monte Carlo.
Правильная формулировка: финальная VaR-модель использует исходные факторы, чтобы pricing оставался прозрачным и интерпретируемым.
Корреляционная heatmap дополнительно показывает сильные связи между факторами российского рынка.""",
        "Структура факторов",
    )
    add_metric_card(slide, Inches(0.75), Inches(1.35), Inches(2.65), Inches(1.1), "13 PC", "95.1% дисперсии", BLUE)
    add_bullets(slide, ["PCA показывает общие рыночные движения", "13 компонент покрывают 95% дисперсии", "в VaR оставлены исходные факторы для прозрачного pricing"],
                Inches(0.72), Inches(2.65), Inches(2.95), Inches(1.95), size=13)
    add_image_fit(slide, fig_path("cumulative_variance.png", state), Inches(3.95), Inches(1.25), Inches(4.05), Inches(4.85), "cumulative_variance.png не найден")
    add_image_fit(slide, fig_path("correlation_heatmap.png", state), Inches(8.25), Inches(1.25), Inches(4.05), Inches(4.85), "correlation_heatmap.png не найден")
    add_textbox(slide, Inches(3.95), Inches(6.25), Inches(4.05), Inches(0.35),
                "Накопленная дисперсия PCA", size=11, color=GRAY, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(8.25), Inches(6.25), Inches(4.05), Inches(0.35),
                "Корреляции риск-факторов", size=11, color=GRAY, align=PP_ALIGN.CENTER)

    # 7
    slide = add_slide(
        state,
        "Статистические свойства факторов",
        """На этом слайде объясняю, почему простая нормальная модель недостаточна.
Гистограммы и QQ-графики показывают тяжелые хвосты, особенно у российских акций в стрессовые периоды.
Тесты стационарности для доходностей в целом подтверждают стационарность, что важно для GARCH-моделей.
Сезонность не является главным эффектом в этих данных.
Именно тяжелые хвосты и кластеризация волатильности мотивируют выбор GARCH с t-инновациями.
Для ставок логика другая: уровни ставок mean-reverting, поэтому дальше используется OU/Vasicek.""",
        "Диагностика",
    )
    add_bullets(slide, ["тяжёлые хвосты отвергают нормальность", "доходности в основном стационарны", "сезонность не является ключевым эффектом", "вывод: нужна модель с переменной волатильностью"],
                Inches(0.72), Inches(1.35), Inches(3.2), Inches(2.65), size=14)
    add_image_fit(slide, fig_path("presentation/stocks_distribution_qq_focus.png", state), Inches(3.95), Inches(1.25), Inches(8.25), Inches(5.25), "stocks_distribution_qq_focus.png не найден")

    # 8
    slide = add_slide(
        state,
        "Выбор стохастических моделей",
        """Здесь связываю статистику факторов с выбором моделей.
Для акций, индексов, валют и Brent применяется GARCH(1,1) с t-инновациями.
Это минимальная модель, которая учитывает переменную волатильность и тяжелые хвосты.
Для G-кривой используется Ornstein-Uhlenbeck или Vasicek, потому что ставки имеют свойство возврата к долгосрочному уровню.
Параметры оцениваются методом максимального правдоподобия.
Такая комбинация моделей разделяет ценовой риск и процентный риск, но сохраняет общую корреляционную структуру в Monte Carlo.""",
        "Модели",
    )
    rows = [["Фактор", "Модель", "Причина"],
            ["Акции", "GARCH(1,1)-t", "волатильность + хвосты"],
            ["Индексы", "GARCH(1,1)-t", "рыночный режим"],
            ["FX", "GARCH(1,1)-t", "исторический FX-риск"],
            ["Brent", "GARCH(1,1)-t", "сырьевые хвосты"],
            ["G-кривая", "OU / Vasicek", "mean reversion"]]
    add_table(slide, rows, Inches(0.72), Inches(1.25), Inches(3.9), Inches(2.75), font_size=9)
    add_bullets(slide, ["GARCH-t: после шоков волатильность растёт", "OU/Vasicek: ставка возвращается к долгосрочному уровню", "параметры оценены MLE"],
                Inches(0.8), Inches(4.3), Inches(3.75), Inches(1.7), size=12)
    add_image_fit(slide, fig_path("presentation/garch_focus_sber.png", state), Inches(4.85), Inches(1.2), Inches(3.85), Inches(5.2), "garch_focus_sber.png не найден")
    add_image_fit(slide, fig_path("presentation/ou_focus_10y.png", state), Inches(8.85), Inches(1.2), Inches(3.85), Inches(5.2), "ou_focus_10y.png не найден")

    # 9
    slide = add_slide(
        state,
        "Pricing engine",
        """На этом слайде показываю, как сценарии риск-факторов превращаются в денежный P&L.
Для акций и валют используется рыночная формула через логарифмическую доходность.
Для ОФЗ построена DCF-модель: будущие купоны и номинал дисконтируются по G-кривой.
НКД учитывается отдельно при формировании стоимости облигаций.
График DCF против рыночной цены нужен не для идеального совпадения, а для проверки разумности pricing engine.
Главная цель pricing engine — переоценивать портфель в сценариях Monte Carlo.""",
        "Pricing",
    )
    add_flow(slide, ["Сценарий\nрынка", "Новые\nцены", "Переоценка\nинструментов", "Стоимость\nпортфеля", "P&L"],
             Inches(0.7), Inches(1.25), Inches(1.55), Inches(0.68), Inches(0.28))
    add_bullets(slide, ["акции и FX: S_new = S × exp(r)", "ОФЗ: DCF по G-кривой и купонам", "pricing engine нужен для сценарного P&L"],
                Inches(0.85), Inches(2.35), Inches(3.25), Inches(1.85), size=13)
    add_image_fit(slide, fig_path("presentation/bond_dcf_single.png", state), Inches(4.35), Inches(2.15), Inches(7.75), Inches(4.35), "bond_dcf_single.png не найден")

    # 10
    slide = add_slide(
        state,
        "Monte Carlo",
        """Этот слайд объясняет механику генерации сценариев.
Используется 10 тысяч сценариев и фиксированный seed 42 для воспроизводимости.
Корреляции между факторами учитываются через историческую корреляционную матрицу и разложение Холецкого.
Для GARCH-факторов генерируются t-инновации, для ставок — OU-динамика.
Сценарии строятся на горизонтах один и десять торговых дней.
После генерации каждый сценарий проходит через pricing engine, и получается распределение P&L.""",
        "Сценарии",
    )
    add_metric_card(slide, Inches(0.75), Inches(1.35), Inches(2.3), Inches(1.1), "10 000", "сценариев", BLUE)
    add_metric_card(slide, Inches(3.3), Inches(1.35), Inches(2.3), Inches(1.1), "seed 42", "воспроизводимость", GREEN)
    add_metric_card(slide, Inches(5.85), Inches(1.35), Inches(2.3), Inches(1.1), "1 / 10", "торг. дней", ORANGE)
    add_bullets(slide, ["корреляции через Cholesky", "GARCH-t для рыночных факторов", "OU для теноров G-кривой", "pricing каждого сценария → P&L"],
                Inches(8.65), Inches(1.25), Inches(3.45), Inches(1.75), size=12)
    add_image_fit(slide, fig_path("presentation/mc_20_portfolio_trajectories.png", state), Inches(0.75), Inches(2.85), Inches(11.35), Inches(3.65), "mc_20_portfolio_trajectories.png не найден")

    # 12
    slide = add_slide(
        state,
        "Распределение P&L",
        """Здесь показываю центральный объект Monte Carlo — распределение P&L.
VaR 99% — это квантиль убытка: какой убыток не должен быть превышен в 99% сценариев.
Expected Shortfall 97.5% — это средний убыток в хвосте, то есть более устойчивый взгляд на экстремальные потери.
На графике видны отметки VaR и ES для горизонтов один и десять дней.
Десятидневное распределение шире, потому что накапливаются GARCH-эффекты и нелинейная переоценка облигаций.
Эта картинка напрямую приводит к числам на следующем слайде.""",
        "P&L",
    )
    add_image_fit(slide, fig_path("risk/pnl_distribution.png", state), Inches(0.75), Inches(1.25), Inches(11.8), Inches(5.4), "pnl_distribution.png не найден")
    add_textbox(slide, Inches(0.95), Inches(6.35), Inches(11.2), Inches(0.35),
                "VaR — 99% квантиль убытка; ES — средний убыток в хвосте распределения.", size=14, color=GRAY, align=PP_ALIGN.CENTER)

    # 13
    slide = add_slide(
        state,
        "Результаты VaR и ES",
        """На этом слайде называю главные численные результаты.
Для одного дня VaR 99% около 4.24 млн рублей, ES 97.5% около 4.23 млн рублей.
Для десяти дней VaR 99% около 17.36 млн рублей, ES 97.5% около 18.38 млн рублей.
Десятидневный риск не является простым умножением на корень из десяти, потому что модель многошаговая.
GARCH создает нелинейную динамику волатильности, а ОФЗ переоцениваются через DCF по новой кривой ставок.
На защите важно сказать, что ES считается на другом уровне доверия, поэтому его нельзя механически сравнивать с VaR 99% как одну и ту же квантиль.""",
        "Риск-метрики",
    )
    rows = [["Метрика", "1 день", "10 дней"],
            ["VaR 99%", "4.24 млн", "17.36 млн"],
            ["ES 97.5%", "4.23 млн", "18.38 млн"]]
    add_table(slide, rows, Inches(0.95), Inches(1.45), Inches(5.7), Inches(2.1), font_size=18)
    add_textbox(slide, Inches(0.95), Inches(4.1), Inches(5.8), Inches(0.9),
                "10-дневный риск отражает многошаговый GARCH и нелинейную DCF-переоценку.", size=17, color=GRAY)
    add_textbox(slide, Inches(0.95), Inches(5.25), Inches(5.8), Inches(0.75),
                "Основной вклад в риск даёт валютная позиция, поэтому FX-ограничение важно для интерпретации backtesting.", size=14, color=GRAY)
    add_image_fit(slide, fig_path("risk/var_comparison.png", state), Inches(7.1), Inches(1.35), Inches(5.0), Inches(4.55), "var_comparison.png не найден")

    # 14
    slide = add_slide(
        state,
        "Backtesting",
        """Здесь перехожу от оценки риска к проверке качества модели.
Backtesting выполнен за 2025 год: каждый день строится прогнозный VaR, затем сравнивается с фактическим P&L.
Акции и облигации дают приемлемое число нарушений.
Полный портфель и FX имеют ноль нарушений, но это не победа модели, а признак чрезмерной консервативности FX-блока.
Правильная формулировка: backtesting выявляет спецификационную проблему валютного блока после изменения режима торгов USD/RUB и EUR/RUB на MOEX.
Именно это объясняет результаты тестов на следующем слайде.""",
        "Валидация",
    )
    add_image_fit(slide, fig_path("presentation/backtesting_full_focus.png", state), Inches(0.75), Inches(1.2), Inches(11.45), Inches(4.45), "backtesting_full_focus.png не найден")
    add_textbox(slide, Inches(0.9), Inches(5.9), Inches(11.3), Inches(0.65),
                "Backtesting показывает приемлемое качество для акций и облигаций, но выявляет спецификационную проблему валютного блока после изменения режима торгов USD/RUB и EUR/RUB на MOEX.",
                size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # 15
    slide = add_slide(
        state,
        "Тесты VaR-backtesting",
        """На этом слайде фиксирую статистическую интерпретацию.
Kupiec проверяет правильность доли нарушений: при 254 днях ожидалось около 2.54 нарушения.
У полного портфеля и FX нарушений ноль, поэтому Kupiec отвергает модель как слишком консервативную.
У акций одно нарушение, у ОФЗ четыре — эти результаты статистически приемлемы.
Christoffersen не отвергает независимость нарушений, но при нуле нарушений для FX он малоинформативен.
Hurlin-Tokpavi также не отвергает модель, но главный сигнал остается в Kupiec для FX-блока.""",
        "Тесты",
    )
    rows = [["Портфель", "Наруш.", "Kupiec", "Christoff.", "H&T"],
            ["Полный", "0", "отв., p≈0.024", "приним.", "приним."],
            ["Акции", "1", "приним.", "приним.", "приним."],
            ["ОФЗ", "4", "приним.", "приним.", "приним."],
            ["Валюта", "0", "отв., p≈0.024", "приним.", "приним."]]
    add_table(slide, rows, Inches(0.75), Inches(1.25), Inches(6.15), Inches(3.35), font_size=12)
    add_bullets(slide, ["Kupiec отвергает Full и FX из-за 0 нарушений при ожидаемых 2.54", "это означает консервативность, а не недооценку риска", "Christoffersen и H&T не отвергают независимость/покрытие", "акции и ОФЗ статистически приемлемы"],
                Inches(0.9), Inches(4.95), Inches(6.2), Inches(1.35), size=12)
    add_image_fit(slide, fig_path("presentation/backtesting_tests_matrix.png", state), Inches(7.25), Inches(1.25), Inches(5.05), Inches(4.95), "backtesting_tests_matrix.png не найден")

    # 16
    slide = add_slide(
        state,
        "Ограничения и выводы",
        """В завершение важно не переобещать результат.
Проект реализует полный цикл оценки рыночного риска, и для акций и облигаций backtesting выглядит приемлемым.
Главное ограничение — валютный блок: после июня 2024 MOEX FX-данные не отражают полноценный рыночный риск.
PCA использован как диагностический инструмент, а не как факторная модель внутри Monte Carlo.
Также есть статическая корреляционная матрица, клиппинг экстремальных сценариев и DCF ОФЗ без ликвидностной премии.
Итоговый вывод: модель пригодна для учебного анализа, а backtesting правильно выявляет слабое место спецификации.""",
        "Финал",
    )
    add_textbox(slide, Inches(0.75), Inches(1.25), Inches(5.6), Inches(0.35),
                "Основные результаты проекта", size=18, bold=True, color=NAVY)
    add_bullets(slide, ["реализован полный pipeline оценки риска", "рассчитаны VaR и Expected Shortfall", "проведен Monte Carlo на 10 000 сценариев", "выполнен backtesting", "выявлено ограничение валютного блока"],
                Inches(0.85), Inches(1.75), Inches(5.4), Inches(2.4), size=14)
    add_textbox(slide, Inches(6.85), Inches(1.25), Inches(5.2), Inches(0.35),
                "Ограничения модели", size=18, bold=True, color=NAVY)
    add_bullets(slide, ["FX после июня 2024", "статическая корреляция", "PCA как аналитический инструмент", "DCF без ликвидностной премии"],
                Inches(6.95), Inches(1.75), Inches(5.0), Inches(2.0), size=14)
    add_textbox(slide, Inches(0.9), Inches(5.15), Inches(11.5), Inches(0.85),
                "Поставленная цель достигнута: реализована воспроизводимая система оценки рыночного риска инвестиционного портфеля, позволяющая рассчитывать VaR, Expected Shortfall и проводить статистическую валидацию модели.",
                size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    return state


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = build_deck()
    state.prs.save(OUT_PPTX)
    add_notes_to_pptx(OUT_PPTX, state.notes)
    write_speaker_notes(state)

    print(f"Презентация сохранена: {OUT_PPTX}")
    print(f"Конспект сохранён: {OUT_NOTES}")
    print(f"Число слайдов: {len(state.slide_titles)}")
    print("\nИспользованные графики:")
    for item in state.used_figures:
        print(f"  - {item}")
    print("\nОтсутствующие графики:")
    if state.missing_figures:
        for item in state.missing_figures:
            print(f"  - {item}")
    else:
        print("  нет")
    print("\nКраткое содержание слайдов:")
    for i, title in enumerate(state.slide_titles, start=1):
        print(f"  {i:02d}. {title}")


def write_speaker_notes(state: DeckState) -> None:
    lines = [
        "# Конспект к презентации",
        "",
        "Файл содержит краткий смысл каждого слайда и готовый текст для устного рассказа.",
        "Ориентир по времени: 15 минут на 16 слайдов, то есть примерно 45-60 секунд на содержательный слайд.",
        "",
    ]
    for i, (title, note) in enumerate(zip(state.slide_titles, state.notes), start=1):
        summary = slide_summary(title)
        lines.extend([
            f"## Слайд {i}. {title}",
            "",
            f"**Смысл слайда:** {summary}",
            "",
            "**Что говорить:**",
            "",
            normalize_note(note),
            "",
        ])
    OUT_NOTES.write_text("\n".join(lines), encoding="utf-8")


def slide_summary(title: str) -> str:
    summaries = {
        "Оценка рыночного риска портфеля методом Monte Carlo":
            "открыть защиту, назвать тему, меры риска и главный результат проекта.",
        "Постановка задачи":
            "зафиксировать состав портфеля, горизонты риска и критерии проверки модели.",
        "Общий pipeline":
            "показать, что проект воспроизводим и проходит полный путь от данных до backtesting.",
        "Данные и источники":
            "объяснить происхождение данных и заранее обозначить ограничение FX-источника.",
        "Риск-факторы":
            "показать, какие 27 факторов описывают фондовый, валютный, сырьевой и процентный риск.",
        "PCA и корреляции":
            "объяснить роль PCA как диагностического инструмента, не смешивая его с Monte Carlo.",
        "Статистические свойства факторов":
            "обосновать, почему нужны модели с тяжелыми хвостами и переменной волатильностью.",
        "Выбор стохастических моделей":
            "связать свойства факторов с GARCH-t для ценовых факторов и OU/Vasicek для ставок.",
        "Pricing engine":
            "показать, как сценарии риск-факторов превращаются в стоимость портфеля и P&L.",
        "Структура портфеля":
            "подчеркнуть доминирование валютных позиций и его влияние на итоговый риск.",
        "Monte Carlo":
            "описать генерацию сценариев, корреляции, горизонты и воспроизводимость расчетов.",
        "Распределение P&L":
            "перейти от сценариев к распределению убытков и визуально показать VaR/ES.",
        "Результаты VaR и ES":
            "назвать ключевые числа риска и объяснить отличие 1-дневного и 10-дневного горизонта.",
        "Backtesting":
            "показать, что модель проверялась ex ante на 2025 год и где проявилась FX-проблема.",
        "Тесты VaR-backtesting":
            "интерпретировать Kupiec, Christoffersen и Hurlin-Tokpavi по полному портфелю и подпортфелям.",
        "Ограничения и выводы":
            "закрыть выступление честным выводом: модель полезна, но FX-спецификация ограничена.",
    }
    return summaries.get(title, "кратко объяснить ключевую идею слайда и связать ее с общей логикой защиты.")


def normalize_note(note: str) -> str:
    sentences = []
    for line in note.strip().splitlines():
        line = line.strip()
        if line:
            sentences.append(line)
    return " ".join(sentences)


if __name__ == "__main__":
    main()
