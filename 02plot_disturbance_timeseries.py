#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Global Protected Area Forest Disturbance Time Series & Trend Analysis.

This script aggregates annual forest disturbance rates, proportion of disturbed PAs,
and area-weighted mean disturbance patch sizes (2001–2025) across:
1. Geography (Global + 6 Continents)
2. IUCN Categories (Strict I–II vs. Multi-use III–VI)
3. PA Size Classes (SPA <1000 ha vs. LPA >=1000 ha)
4. Biomes (Temperate, Boreal, Mediterranean, Tropical/subtropical, Other)

"""

import argparse
import os
import string
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

try:
    import pymannkendall as mk
except ImportError:
    print("🚨 缺少 pymannkendall 库！请在终端运行: pip install pymannkendall")
    raise

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 全局配置与视觉样式常量 (Configuration & Styles)
# ==============================================================================

DEFAULT_CONTINENT_ORDER = [
    "Africa",
    "South America",
    "Asia",
    "Oceania",
    "North America",
    "Europe",
]

# 核心色彩体系
C_RATE = "#8B1E3F"        # 深酒红 (扰动率)
C_PROP = "#707070"        # 质感灰 (受损保护区比例)
C_PATCH = "#0F766E"       # 深青绿 (斑块面积)
C_PATCH_FILL = "#99C7C3"  # 莫兰迪青 (IQR 填充)

# 线宽与线型
LW_MAIN = 0.5
LS_RATE = "-"
LS_PROP = "-"
LS_PATCH = "-"

LW_GLOBAL_TREND = 1.2
LW_SEGMENT_TREND = 0.6
LS_SEGMENT = "--"  # 分段趋势线 (短虚线)
LS_GLOBAL = "-."   # 整体长期趋势线 (点划线)

CM_TO_INCH = 1 / 2.54


# ==============================================================================
# 2. 基础配置与绘图辅助函数 (Styling & Helper Functions)
# ==============================================================================

def setup_matplotlib_rc():
    """配置学术期刊标准的 Matplotlib 全局样式。"""
    plt.rcParams["mathtext.default"] = "regular"
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 5.5
    plt.rcParams["axes.labelsize"] = 6.0
    plt.rcParams["axes.titlesize"] = 5.5
    plt.rcParams["xtick.labelsize"] = 5.2
    plt.rcParams["ytick.labelsize"] = 5.2
    plt.rcParams["legend.fontsize"] = 5.2
    plt.rcParams["xtick.major.size"] = 2
    plt.rcParams["ytick.major.size"] = 2
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["axes.linewidth"] = 0.5
    plt.rcParams["xtick.major.width"] = 0.5
    plt.rcParams["ytick.major.width"] = 0.5


def clean_formatter() -> FuncFormatter:
    """去除浮点数多余的末尾零格式化工具。"""
    return FuncFormatter(lambda x, pos: f"{x:g}")


def get_adaptive_ylim(vmin: float, vmax: float, margin_ratio: float = 0.10) -> Tuple[float, float]:
    """自适应计算 Y 轴上下限并保留边距。"""
    data_range = vmax - vmin
    margin = (
        vmax * margin_ratio
        if data_range == 0 and vmax != 0
        else (data_range * margin_ratio if data_range != 0 else 1.0)
    )
    return max(0.0, vmin - margin), vmax + margin


def plot_global_trend(ax: plt.Axes, x: pd.Series, y: pd.Series, color: str):
    """计算并在图上绘制 2001–2025 全周期显著 Mann-Kendall 趋势线 (p < 0.05)。"""
    valid = y.notna()
    if valid.sum() < 4:
        return
    xv, yv = x[valid].values, y[valid].values
    res = mk.original_test(yv)
    if res.p < 0.05:
        t = np.arange(len(yv))
        trend_line = res.slope * t + res.intercept
        ax.plot(
            xv,
            trend_line,
            color=color,
            alpha=0.4,
            linestyle=LS_GLOBAL,
            linewidth=LW_GLOBAL_TREND,
            zorder=4,
        )


def plot_segment_trend(ax: plt.Axes, x: pd.Series, y: pd.Series, color: str):
    """计算并在图上绘制 2001–2014 与 2015–2025 分段显著趋势线 (p < 0.05)。"""
    for m in [x <= 2014, x >= 2015]:
        sub_x, sub_y = x[m], y[m]
        valid = sub_y.notna()
        if valid.sum() < 4:
            continue
        xv, yv = sub_x[valid].values, sub_y[valid].values
        res = mk.original_test(yv)
        if res.p < 0.05:
            t = np.arange(len(yv))
            trend_line = res.slope * t + res.intercept
            ax.plot(
                xv,
                trend_line,
                color=color,
                alpha=0.8,
                linestyle=LS_SEGMENT,
                linewidth=LW_SEGMENT_TREND,
                zorder=4,
            )


def plot_all_trends(ax: plt.Axes, x: pd.Series, y: pd.Series, color: str):
    """一键绘制分段与全时段的显著趋势线。"""
    plot_segment_trend(ax, x, y, color)
    plot_global_trend(ax, x, y, color)


def get_legend_elements() -> List:
    """生成主图与附图共用的统一图例句柄。"""
    return [
        Line2D([0], [0], color=C_RATE, lw=LW_MAIN, linestyle=LS_RATE, label="Disturbance rate (% yr$^{-1}$)"),
        Line2D([0], [0], color=C_PROP, lw=LW_MAIN, linestyle=LS_PROP, label="Proportion of disturbed PAs (%)"),
        Line2D([0], [0], color=C_PATCH, lw=LW_MAIN, linestyle=LS_PATCH, label="Area-weighted mean\ndisturbance patch size (ha)"),
        Rectangle((0, 0), 1, 1, facecolor=C_PATCH_FILL, alpha=0.4, edgecolor="none", label="Patch interquartile range (IQR)"),
        Line2D([0], [0], color="#333333", lw=LW_GLOBAL_TREND, linestyle=LS_GLOBAL, label="Long-term trend\n(2001–2025, p < 0.05)"),
        Line2D([0], [0], color="#333333", lw=LW_SEGMENT_TREND, linestyle=LS_SEGMENT, label="Piecewise trend\n(p < 0.05)"),
        Line2D([0], [0], color="#999999", lw=1.0, linestyle=":", label="Sensor/Algorithm update (GFC)"),
    ]


# ==============================================================================
# 3. 数据清洗与多维度面板聚合 (Data Preprocessing & Aggregation)
# ==============================================================================

def classify_iucn_group(x: str) -> str:
    """将 IUCN 分类编码映射为 I–II 和 III–VI 分组。"""
    val = str(x).strip().replace(" ", "").upper()
    if val in ["IA", "IB", "I", "II"]:
        return "I–II"
    if val in ["III", "IV", "V", "VI"]:
        return "III–VI"
    return "Unknown"


def classify_biome(x: str) -> str:
    """将生物群落分为标准四大类与其他。"""
    valid_bios = ["Temperate", "Boreal", "Mediterranean", "Tropical/subtropical"]
    x_str = str(x).strip()
    return x_str if x_str in valid_bios else "Other"


def load_and_aggregate_timeseries(
    csv_path: str,
    years: Sequence[int] = range(2001, 2026),
    continent_order: Optional[List[str]] = None,
) -> pd.DataFrame:
    """读取保护区逐年数据，并计算全维度（地理、IUCN、面积大小、生物群落）的时序面板。"""
    if continent_order is None:
        continent_order = DEFAULT_CONTINENT_ORDER

    df = pd.read_csv(csv_path)
    df["Continent"] = df["Continent"].fillna("Unknown").astype(str).replace({"Australia": "Oceania"})

    df_valid = df[df["ForestArea_ha"] > 0].copy()

    # 衍生分类变量
    df_valid["Size_Class"] = np.where(df_valid["GIS_AREA"] < 1000, "SPA (<1000 ha)", "LPA (≥1000 ha)")
    iucn_raw = df_valid.get("IUCN_CAT", pd.Series(["Unknown"] * len(df_valid))).fillna("Unknown")
    df_valid["IUCN_Group"] = iucn_raw.apply(classify_iucn_group)

    bio_raw = df_valid.get("BIO_GRP", pd.Series(["Other"] * len(df_valid))).fillna("Other")
    df_valid["Biome_Group"] = bio_raw.apply(classify_biome)

    # 数值类型预转换
    for y in years:
        loss_col = f"LossArea_{y}"
        patch_col = f"PatchAWMean_ha_{y}"
        df_valid[loss_col] = pd.to_numeric(df_valid.get(loss_col, 0), errors="coerce").fillna(0.0)
        df_valid[patch_col] = pd.to_numeric(df_valid.get(patch_col, 0), errors="coerce").fillna(0.0)

    # 聚合任务清单
    tasks = [("Geography", "Global", None)]
    for reg in continent_order:
        tasks.append(("Geography", reg, "Continent"))
    for iucn in ["I–II", "III–VI"]:
        tasks.append(("IUCN_Group", iucn, "IUCN_Group"))
    for sz in ["SPA (<1000 ha)", "LPA (≥1000 ha)"]:
        tasks.append(("Size_Class", sz, "Size_Class"))
    for bio in ["Temperate", "Boreal", "Mediterranean", "Tropical/subtropical", "Other"]:
        tasks.append(("Biome_Group", bio, "Biome_Group"))

    records_all = []
    for dim, cat, col in tasks:
        sub_df = df_valid if col is None else df_valid[df_valid[col] == cat]
        total_forest = sub_df["ForestArea_ha"].sum()
        total_pas = len(sub_df)

        if total_forest == 0 or total_pas == 0:
            continue

        for y in years:
            loss_col = f"LossArea_{y}"
            patch_col = f"PatchAWMean_ha_{y}"

            loss_area_y = sub_df[loss_col].sum()
            dist_pas_y = (sub_df[loss_col] > 0).sum()

            rate = (loss_area_y / total_forest) * 100 if total_forest > 0 else 0.0
            prop = (dist_pas_y / total_pas) * 100 if total_pas > 0 else 0.0

            active_df = sub_df[(sub_df[loss_col] > 0) & (sub_df[patch_col] > 0)]
            if len(active_df) >= 5:
                pq = np.nanpercentile(active_df[patch_col].values, [25, 50, 75]).tolist()
            else:
                pq = [np.nan, np.nan, np.nan]

            records_all.append(
                {
                    "Dimension": dim,
                    "Category": cat,
                    "Year": y,
                    "Dist_Rate": rate,
                    "Prop_Dist": prop,
                    "Patch_q25": pq[0],
                    "Patch_awmean": pq[1],
                    "Patch_q75": pq[2],
                }
            )

    return pd.DataFrame(records_all)


# ==============================================================================
# 4. 图表生成 (Figure 2 & Supplementary Figures)
# ==============================================================================

def plot_figure_2_main(
    df_ts_all: pd.DataFrame,
    out_path: str,
    continent_order: Optional[List[str]] = None,
):
    """绘制 Figure 2: 全球与各大洲（共 7 个区域）时序动态主图。"""
    if continent_order is None:
        continent_order = DEFAULT_CONTINENT_ORDER

    fig = plt.figure(figsize=(16.0 * CM_TO_INCH, 10 * CM_TO_INCH))
    gs_upper = fig.add_gridspec(2, 4, wspace=0.3, hspace=0.05, left=0.06, right=0.92, top=0.98, bottom=0.57)
    gs_lower = fig.add_gridspec(2, 4, wspace=0.3, hspace=0.05, left=0.06, right=0.92, top=0.49, bottom=0.08)

    df_geo = df_ts_all[df_ts_all["Dimension"] == "Geography"]
    regions_to_plot = ["Global"] + continent_order
    fmt = clean_formatter()

    for i, reg in enumerate(regions_to_plot):
        col = i if i < 4 else i - 4
        gs_target = gs_upper if i < 4 else gs_lower
        ax_rate = fig.add_subplot(gs_target[0, col])
        ax_patch = fig.add_subplot(gs_target[1, col], sharex=ax_rate)

        df_sub = df_geo[df_geo["Category"] == reg]
        r_min, r_max = df_sub["Dist_Rate"].min(), df_sub["Dist_Rate"].max()
        p_min, p_max = df_sub["Prop_Dist"].min(), df_sub["Prop_Dist"].max()
        pt_min, pt_max = df_sub["Patch_q25"].min(), df_sub["Patch_q75"].max()

        # 1. 扰动率与受损保护区比例 (双轴)
        ax_rate.plot(df_sub["Year"], df_sub["Dist_Rate"], color=C_RATE, linestyle=LS_RATE, linewidth=LW_MAIN, zorder=3)
        ax_prop = ax_rate.twinx()
        ax_prop.plot(df_sub["Year"], df_sub["Prop_Dist"], color=C_PROP, linestyle=LS_PROP, linewidth=LW_MAIN, zorder=3)

        ax_rate.set_ylim(get_adaptive_ylim(r_min, r_max))
        ax_prop.set_ylim(get_adaptive_ylim(p_min, p_max))
        ax_rate.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_prop.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_rate.yaxis.set_major_formatter(fmt)
        ax_prop.yaxis.set_major_formatter(fmt)

        ax_rate.tick_params(axis="y", labelcolor=C_RATE, labelrotation=90, pad=2)
        ax_prop.tick_params(axis="y", labelcolor=C_PROP, labelrotation=90, pad=2)
        ax_rate.axvline(2015, color="#999999", linestyle=":", linewidth=0.8, zorder=1)
        ax_rate.set_title(f"{reg}", fontsize=5.5, pad=5)

        ax_rate.text(
            -0.10,
            1.02,
            string.ascii_lowercase[i],
            transform=ax_rate.transAxes,
            fontsize=10.0,
            va="bottom",
            ha="left",
            clip_on=False,
        )
        ax_rate.set_xticks(np.arange(2005, 2026, 5))
        ax_rate.tick_params(axis="x", labelbottom=False)

        for ax_ in [ax_rate, ax_prop]:
            ax_.spines["top"].set_visible(False)
            ax_.spines["bottom"].set_visible(False)
        ax_rate.spines["left"].set_color(C_RATE)
        ax_prop.spines["right"].set_color(C_PROP)

        # 2. 斑块面积与 IQR
        ax_patch.fill_between(
            df_sub["Year"],
            df_sub["Patch_q25"],
            df_sub["Patch_q75"],
            color=C_PATCH_FILL,
            alpha=0.3,
            edgecolor="none",
            zorder=2,
        )
        ax_patch.plot(
            df_sub["Year"],
            df_sub["Patch_awmean"],
            color=C_PATCH,
            linestyle=LS_PATCH,
            linewidth=LW_MAIN,
            zorder=3,
        )

        # 趋势拟合线
        plot_all_trends(ax_rate, df_sub["Year"], df_sub["Dist_Rate"], C_RATE)
        plot_all_trends(ax_prop, df_sub["Year"], df_sub["Prop_Dist"], C_PROP)
        plot_all_trends(ax_patch, df_sub["Year"], df_sub["Patch_awmean"], C_PATCH)

        ax_patch.set_ylim(get_adaptive_ylim(pt_min, pt_max))
        ax_patch.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_patch.yaxis.set_major_formatter(fmt)
        ax_patch.tick_params(axis="y", labelcolor=C_PATCH, labelrotation=90, pad=2)
        ax_patch.axvline(2015, color="#999999", linestyle=":", linewidth=0.8, zorder=1)

        ax_patch.set_xticks(np.arange(2005, 2026, 5))
        ax_patch.set_xticklabels([str(yr) for yr in np.arange(2005, 2026, 5)], fontsize=5.2)
        ax_patch.tick_params(axis="x", labelbottom=True)

        ax_patch.spines["top"].set_visible(False)
        ax_patch.spines["right"].set_visible(False)
        ax_patch.spines["left"].set_color(C_PATCH)

        fig.canvas.draw()
        if col == 0:
            ax_rate.set_ylabel("Disturbance rate\n(% yr$^{-1}$)", fontsize=5.5, linespacing=1.2, color=C_RATE)
            ax_patch.set_ylabel(
                "Area-weighted mean\ndisturbance patch size (ha)",
                fontsize=5.5,
                linespacing=1.2,
                color=C_PATCH,
            )

        ax_rate.tick_params(axis="y", labelleft=True, width=0.5, length=2.0)
        ax_patch.tick_params(axis="y", labelleft=True, width=0.5, length=2.0)

        is_rightmost_main = (i < 4 and col == 3) or (i >= 4 and col == 2)
        if is_rightmost_main:
            ax_prop.set_ylabel("Proportion of\ndisturbed PAs (%)", fontsize=5.5, linespacing=1.2, color=C_PROP)
        else:
            ax_prop.set_ylabel("")

        ax_prop.tick_params(axis="y", labelright=True, width=0.5, length=2.0)
        ax_rate.tick_params(axis="x", pad=2, width=0.5, length=2.0)
        ax_patch.tick_params(axis="x", pad=2, width=0.5, length=2.0)

        plt.setp(ax_rate.get_yticklabels(), va="center", ha="right")
        plt.setp(ax_patch.get_yticklabels(), va="center", ha="right")
        plt.setp(ax_prop.get_yticklabels(), va="center", ha="left")

    # 公共图例
    ax_legend = fig.add_subplot(gs_lower[:, 3])
    ax_legend.axis("off")
    ax_legend.legend(
        handles=get_legend_elements(),
        loc="center",
        bbox_to_anchor=(0.65, 0.35),
        frameon=False,
        fontsize=5.2,
        handlelength=2.5,
        borderpad=1,
        labelspacing=1.0,
    )

    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Figure 2 (各大洲主图) 已保存至: {out_path}")


def plot_category_ts(
    df_data: pd.DataFrame,
    cat_list: List[str],
    out_path: str,
    title_prefix: str = "",
    title_dict: Optional[Dict[str, str]] = None,
):
    """绘制分组时序附图 (适用于 IUCN、SizeClass、Biome 等不同类目数量的自适应排版)。"""
    num_cats = len(cat_list)
    fmt = clean_formatter()

    if num_cats <= 2:
        fig = plt.figure(figsize=(16.0 * CM_TO_INCH, 5.5 * CM_TO_INCH))
        gs_up = fig.add_gridspec(1, 3, wspace=0.35, left=0.06, right=0.92, top=0.95, bottom=0.5375)
        gs_dn = fig.add_gridspec(1, 3, wspace=0.35, left=0.06, right=0.92, top=0.4875, bottom=0.15)
        gs_rows = [(gs_up, gs_dn)]
        leg_gs_up, leg_gs_dn = gs_up[0, 2], gs_dn[0, 2]
    else:
        fig = plt.figure(figsize=(16.0 * CM_TO_INCH, 10.0 * CM_TO_INCH))
        gs_r1_up = fig.add_gridspec(1, 3, wspace=0.35, left=0.06, right=0.92, top=0.98, bottom=0.76)
        gs_r1_dn = fig.add_gridspec(1, 3, wspace=0.35, left=0.06, right=0.92, top=0.74, bottom=0.56)
        gs_r2_up = fig.add_gridspec(1, 3, wspace=0.35, left=0.06, right=0.92, top=0.47, bottom=0.25)
        gs_r2_dn = fig.add_gridspec(1, 3, wspace=0.35, left=0.06, right=0.92, top=0.23, bottom=0.05)
        gs_rows = [(gs_r1_up, gs_r1_dn), (gs_r2_up, gs_r2_dn)]
        leg_gs_up, leg_gs_dn = gs_r2_up[0, 2], gs_r2_dn[0, 2]

    for i, cat in enumerate(cat_list):
        row_idx = i // 3
        col_idx = i % 3
        gs_up, gs_dn = gs_rows[row_idx]

        ax_rate = fig.add_subplot(gs_up[0, col_idx])
        ax_patch = fig.add_subplot(gs_dn[0, col_idx], sharex=ax_rate)

        df_sub = df_data[df_data["Category"] == cat]

        if df_sub.empty or df_sub["Dist_Rate"].dropna().empty:
            r_min, r_max = 0.0, 1.0
        else:
            r_min, r_max = df_sub["Dist_Rate"].min(), df_sub["Dist_Rate"].max()

        if df_sub.empty or df_sub["Prop_Dist"].dropna().empty:
            p_min, p_max = 0.0, 1.0
        else:
            p_min, p_max = df_sub["Prop_Dist"].min(), df_sub["Prop_Dist"].max()

        if df_sub.empty or df_sub["Patch_q25"].dropna().empty:
            pt_min, pt_max = 0.0, 1.0
        else:
            pt_min, pt_max = df_sub["Patch_q25"].min(), df_sub["Patch_q75"].max()

        if not df_sub.empty:
            ax_rate.plot(df_sub["Year"], df_sub["Dist_Rate"], color=C_RATE, linestyle=LS_RATE, linewidth=LW_MAIN, zorder=3)
        ax_prop = ax_rate.twinx()
        if not df_sub.empty:
            ax_prop.plot(df_sub["Year"], df_sub["Prop_Dist"], color=C_PROP, linestyle=LS_PROP, linewidth=LW_MAIN, zorder=3)

        ax_rate.set_ylim(get_adaptive_ylim(r_min, r_max))
        ax_prop.set_ylim(get_adaptive_ylim(p_min, p_max))
        ax_rate.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_prop.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_rate.yaxis.set_major_formatter(fmt)
        ax_prop.yaxis.set_major_formatter(fmt)

        ax_rate.tick_params(axis="y", labelleft=True, labelcolor=C_RATE, labelrotation=90, pad=2, width=0.5, length=2.0)
        ax_prop.tick_params(axis="y", labelright=True, labelcolor=C_PROP, labelrotation=90, pad=2, width=0.5, length=2.0)
        ax_rate.tick_params(axis="x", pad=2, width=0.5, length=2.0, labelbottom=False)
        ax_rate.axvline(2015, color="#999999", linestyle=":", linewidth=0.8, zorder=1)

        display_title = title_dict[cat] if (title_dict and cat in title_dict) else f"{title_prefix}{cat}"
        ax_rate.set_title(display_title, fontsize=5.5, pad=5)
        ax_rate.text(-0.20, 1.05, string.ascii_lowercase[i], transform=ax_rate.transAxes, fontsize=10.0, va="bottom", ha="left")
        ax_rate.set_xticks(np.arange(2005, 2026, 5))

        for ax_ in [ax_rate, ax_prop]:
            ax_.spines["top"].set_visible(False)
            ax_.spines["bottom"].set_visible(False)
        ax_rate.spines["left"].set_color(C_RATE)
        ax_prop.spines["right"].set_color(C_PROP)

        if not df_sub.empty:
            ax_patch.fill_between(
                df_sub["Year"],
                df_sub["Patch_q25"],
                df_sub["Patch_q75"],
                color=C_PATCH_FILL,
                alpha=0.3,
                edgecolor="none",
                zorder=2,
            )
            ax_patch.plot(df_sub["Year"], df_sub["Patch_awmean"], color=C_PATCH, linestyle=LS_PATCH, linewidth=LW_MAIN, zorder=3)

            plot_all_trends(ax_rate, df_sub["Year"], df_sub["Dist_Rate"], C_RATE)
            plot_all_trends(ax_prop, df_sub["Year"], df_sub["Prop_Dist"], C_PROP)
            plot_all_trends(ax_patch, df_sub["Year"], df_sub["Patch_awmean"], C_PATCH)

        ax_patch.set_ylim(get_adaptive_ylim(pt_min, pt_max))
        ax_patch.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_patch.yaxis.set_major_formatter(fmt)
        ax_patch.tick_params(axis="y", labelleft=True, labelcolor=C_PATCH, labelrotation=90, pad=2, width=0.5, length=2.0)
        ax_patch.tick_params(axis="x", pad=2, width=0.5, length=2.0, labelbottom=True)
        ax_patch.axvline(2015, color="#999999", linestyle=":", linewidth=0.8, zorder=1)
        ax_patch.set_xticks(np.arange(2005, 2026, 5))
        ax_patch.set_xticklabels([str(yr) for yr in np.arange(2005, 2026, 5)], fontsize=5.2)

        ax_patch.spines["top"].set_visible(False)
        ax_patch.spines["right"].set_visible(False)
        ax_patch.spines["left"].set_color(C_PATCH)

        fig.canvas.draw()
        if col_idx == 0:
            ax_rate.set_ylabel("Disturbance rate\n(% yr$^{-1}$)", fontsize=5.5, linespacing=1.2, color=C_RATE)
            ax_patch.set_ylabel("Area-weighted mean\ndisturbance patch size (ha)", fontsize=5.5, linespacing=1.2, color=C_PATCH)

        is_rightmost = (row_idx == 0 and col_idx == min(2, num_cats - 1)) or (
            row_idx == 1 and col_idx == min(2, num_cats - 4)
        )
        if is_rightmost:
            ax_prop.set_ylabel("Proportion of\ndisturbed PAs (%)", fontsize=5.5, linespacing=1.2, color=C_PROP)
        else:
            ax_prop.set_ylabel("")

        plt.setp(ax_rate.get_yticklabels(), va="center", ha="right")
        plt.setp(ax_patch.get_yticklabels(), va="center", ha="right")
        plt.setp(ax_prop.get_yticklabels(), va="center", ha="left")

    bbox_top = leg_gs_up.get_position(fig)
    bbox_bot = leg_gs_dn.get_position(fig)
    ax_legend_cat = fig.add_axes([bbox_top.x0, bbox_bot.y0, bbox_top.width, bbox_top.y1 - bbox_bot.y0])
    ax_legend_cat.axis("off")
    ax_legend_cat.legend(
        handles=get_legend_elements(),
        loc="center",
        frameon=False,
        fontsize=5.5,
        handlelength=2.5,
        borderpad=1,
        labelspacing=1.5,
    )

    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ 已生成并保存: {out_path}")


# ==============================================================================
# 5. Mann-Kendall 趋势检验与 Excel 导出 (Trend Tests & Excel Export)
# ==============================================================================

def run_mk_test(ts_series: pd.Series) -> Tuple[str, float, float]:
    """对单一时序序列执行 Mann-Kendall 检验并计算 Sen's Slope。"""
    ts_clean = ts_series.dropna()
    if len(ts_clean) < 4:
        return "No Data", np.nan, np.nan
    res = mk.original_test(ts_clean)
    return res.trend, res.p, res.slope


def export_mk_trends_to_excel(
    df_ts_all: pd.DataFrame,
    out_excel_path: str,
    continent_order: Optional[List[str]] = None,
):
    """计算全周期 (2001-2025) 与分段 (2001-2014, 2015-2025) 趋势检验，并分 4 个 Sheet 导出。"""
    if continent_order is None:
        continent_order = DEFAULT_CONTINENT_ORDER

    metrics = {
        "Dist_Rate": "Disturbance Rate (% yr-1)",
        "Prop_Dist": "Proportion of Disturbed PAs (%)",
        "Patch_awmean": "Area-weighted Patch Size (ha)",
    }

    trend_results = []
    grouped = df_ts_all.groupby(["Dimension", "Category"])

    for (dim_field, cat_name), group_df in grouped:
        df_p1 = group_df[group_df["Year"] <= 2014]
        df_p2 = group_df[group_df["Year"] >= 2015]

        for metric_col, metric_name in metrics.items():
            trend_all, pval_all, slope_all = run_mk_test(group_df[metric_col])
            trend_p1, pval_p1, slope_p1 = run_mk_test(df_p1[metric_col])
            trend_p2, pval_p2, slope_p2 = run_mk_test(df_p2[metric_col])

            trend_results.append(
                {
                    "Dimension": dim_field,
                    "Category": cat_name,
                    "Metric": metric_name,
                    "Trend (2001-2025)": trend_all,
                    "Sen Slope (2001-2025)": slope_all,
                    "P-value (2001-2025)": pval_all,
                    "Trend (2001-2014)": trend_p1,
                    "Sen Slope (2001-2014)": slope_p1,
                    "P-value (2001-2014)": pval_p1,
                    "Trend (2015-2025)": trend_p2,
                    "Sen Slope (2015-2025)": slope_p2,
                    "P-value (2015-2025)": pval_p2,
                }
            )

    df_trends = pd.DataFrame(trend_results)

    # 格式化 P 值与斜率
    for col in ["P-value (2001-2025)", "P-value (2001-2014)", "P-value (2015-2025)"]:
        df_trends[col] = df_trends[col].apply(
            lambda x: "<0.001" if isinstance(x, (int, float)) and x < 0.001 else (f"{x:.3f}" if pd.notnull(x) else "NaN")
        )

    for col in ["Sen Slope (2001-2025)", "Sen Slope (2001-2014)", "Sen Slope (2015-2025)"]:
        df_trends[col] = df_trends[col].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "NaN")

    sheet_mapping = {
        "Geography": "Geography",
        "IUCN_Group": "IUCN",
        "Size_Class": "Size",
        "Biome_Group": "Biome",
    }

    with pd.ExcelWriter(out_excel_path, engine="openpyxl") as writer:
        for dim_field, sheet_name in sheet_mapping.items():
            sub_df = df_trends[df_trends["Dimension"] == dim_field].drop(columns=["Dimension"])
            if dim_field == "Geography":
                geo_order = ["Global"] + continent_order
                sub_df["Cat_Order"] = sub_df["Category"].map({reg: i for i, reg in enumerate(geo_order)})
                sub_df = sub_df.sort_values(["Cat_Order", "Metric"]).drop(columns=["Cat_Order"])
            else:
                sub_df = sub_df.sort_values(["Category", "Metric"])

            sub_df.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.sheets[sheet_name]
            for col_cells in worksheet.columns:
                length = max(len(str(cell.value)) for cell in col_cells)
                worksheet.column_dimensions[col_cells[0].column_letter].width = length + 2

    print(f"✓ 趋势统计检验表已拆分 4 张 Sheet 导出至: {out_excel_path}")


# ==============================================================================
# 6. 主程序入口 (CLI Main)
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Protected Area Disturbance Time Series & Trend Analysis")
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="data/01WDPA_Global_Forest_Loss_MMU_AWMean_BIO.csv",
        help="Path to the input annual loss and patch size CSV file",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="results",
        help="Directory to save output figures and tables",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_matplotlib_rc()

    os.makedirs(args.output_dir, exist_ok=True)
    out_fig_timeseries = os.path.join(args.output_dir, "Figure2_TimeSeries_Global_Continents.png")
    out_fig_iucn = os.path.join(args.output_dir, "Supplementary_Figure_TimeSeries_IUCN.png")
    out_fig_size = os.path.join(args.output_dir, "Supplementary_Figure_TimeSeries_SizeClass.png")
    out_fig_biome = os.path.join(args.output_dir, "Supplementary_Figure_TimeSeries_Biome.png")
    out_excel_trends = os.path.join(args.output_dir, "Supplementary_Table1_MK_Trends.xlsx")

    print("=" * 80)
    print("步骤 1: 读取数据并聚合全维度面板数据 (2001–2025)...")
    print("=" * 80)
    df_ts_all = load_and_aggregate_timeseries(args.input, continent_order=DEFAULT_CONTINENT_ORDER)
    print(f">> 成功提取面板记录共 {len(df_ts_all):,} 条。")

    print("\n" + "=" * 80)
    print("步骤 2: 绘制 Figure 2 (全球及各大洲主图)...")
    print("=" * 80)
    plot_figure_2_main(df_ts_all, out_fig_timeseries, continent_order=DEFAULT_CONTINENT_ORDER)

    print("\n" + "=" * 80)
    print("步骤 3: 绘制独立子分类附图 (IUCN, Size Class, Biome)...")
    print("=" * 80)
    iucn_rename = {
        "I–II": "Strict PA (IUCN I–II)",
        "III–VI": "Multi-use PA (IUCN III–VI)",
    }
    plot_category_ts(
        df_ts_all[df_ts_all["Dimension"] == "IUCN_Group"],
        ["I–II", "III–VI"],
        out_fig_iucn,
        title_dict=iucn_rename,
    )
    plot_category_ts(
        df_ts_all[df_ts_all["Dimension"] == "Size_Class"],
        ["SPA (<1000 ha)", "LPA (≥1000 ha)"],
        out_fig_size,
        title_prefix="",
    )
    plot_category_ts(
        df_ts_all[df_ts_all["Dimension"] == "Biome_Group"],
        ["Temperate", "Boreal", "Mediterranean", "Tropical/subtropical", "Other"],
        out_fig_biome,
        title_prefix="",
    )

    print("\n" + "=" * 80)
    print("步骤 4: 执行三段式 Mann-Kendall 趋势检验并导出 Excel...")
    print("=" * 80)
    export_mk_trends_to_excel(df_ts_all, out_excel_trends, continent_order=DEFAULT_CONTINENT_ORDER)

    print("\n" + "=" * 80)
    print("🎉 全部时序绘图与统计检验任务已圆满完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
