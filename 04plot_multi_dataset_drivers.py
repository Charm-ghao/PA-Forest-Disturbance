#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Dataset Forest Disturbance Driver Comparison & Typology Harmonization.

This script processes and harmonizes forest disturbance drivers across three global datasets:
1. GDFL / WRI (2001–2025, 7 classes)
2. GHFD / GFD (2001–2020, 10 classes)
3. DGFL / SCI (2001–2015, 5 classes)

Key Deliverables:
- Multi-dataset raw category composite plots (Figure 4 raw).
- Unified 4-category harmonization (Wildfire, Agriculture, Forestry, Others) (Figure 4 AB & CD).
- GDFL regional climate vs. anthropogenic disturbance time series + MK trend Excel export.
- Subgroup stacked dynamics (IUCN 2-row, Size class 2-row, Biome 5-row).
- Continent-level cumulative and annual stacked dynamics (WRI & GFD Supplementary Figs).
"""

import argparse
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

try:
    import pymannkendall as mk
except ImportError:
    print("🚨 缺少 pymannkendall 库！请在终端运行: pip install pymannkendall")
    raise

warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 全局配置与常量定义 (Global Constants & Color Palettes)
# ==============================================================================

AREA_SCALE = 1_000_000.0  # 公顷 (ha) 转换为 百万公顷 (Mha)
AREA_UNIT = "Mha"
CM_TO_INCH = 1 / 2.54

CONTINENT_ORDER_GDFL = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania",
]

# 趋势拟合线全局样式
LW_GLOBAL_TREND = 1.4
LW_SEGMENT_TREND = 0.8
LS_SEGMENT = "--"
LS_GLOBAL = "-."
ALPHA_GLOBAL_TREND = 0.60
ALPHA_SEGMENT_TREND = 0.70

CLIMATE_LINE_COLOR = "#D55E00"
ANTHRO_LINE_COLOR = "#4D4D4D"
YEAR_MARK_COLOR = "#999999"

# ---- 1.1 WRI / GDFL (2001–2025) ----
WRI_YEARS = list(range(2001, 2026))
WRI_DRIVERS = {
    "WRI_01": "Permanent agriculture",
    "WRI_02": "Hard commodities",
    "WRI_03": "Shifting cultivation",
    "WRI_04": "Logging",
    "WRI_06": "Settlements & infrastructure",
    "WRI_05": "Wildfire",
    "WRI_07": "Other natural disturbances",
}
WRI_ORDER = ["WRI_01", "WRI_02", "WRI_03", "WRI_04", "WRI_06", "WRI_05", "WRI_07"]
WRI_COLORS = {
    "WRI_01": "#4E4E4E",
    "WRI_02": "#A0A0A0",
    "WRI_03": "#59A5D8",
    "WRI_04": "#B07AA1",
    "WRI_06": "#EDC948",
    "WRI_05": "#E15759",
    "WRI_07": "#F28E2B",
}
WRI_FIRE_KEY = "WRI_05"
GDFL_CLIMATE_CODES = ["WRI_05", "WRI_07"]
GDFL_ANTHRO_CODES = ["WRI_01", "WRI_02", "WRI_03", "WRI_04", "WRI_06"]

# ---- 1.2 GFD / GHFD (2001–2020) ----
GFD_YEARS = list(range(2001, 2021))
GFD_DRIVERS = {
    "GFD_11": "Shifting cultivation",
    "GFD_12": "Forestry replanting",
    "GFD_13": "Plantation renewal",
    "GFD_14": "Deforestation",
    "GFD_18": "Built-up expansion",
    "GFD_19": "Cropland expansion",
    "GFD_21": "Oil palm cultivation",
    "GFD_22": "Artificial forest expansion",
    "GFD_15": "Forest fire",
    "GFD_20": "Flood disturbance",
}
GFD_ORDER = [
    "GFD_11", "GFD_12", "GFD_13", "GFD_14", "GFD_18",
    "GFD_19", "GFD_21", "GFD_22", "GFD_15", "GFD_20"
]
GFD_COLORS = {
    "GFD_11": "#E15759",
    "GFD_12": "#F28E2B",
    "GFD_13": "#EDC948",
    "GFD_14": "#59A14F",
    "GFD_18": "#76B7B2",
    "GFD_19": "#4E79A7",
    "GFD_21": "#B07AA1",
    "GFD_22": "#FF9DA7",
    "GFD_15": "#9C755F",
    "GFD_20": "#BAB0AC",
}
GFD_FIRE_KEY = "GFD_15"

# ---- 1.3 SCI / DGFL (2001–2015) ----
SCI_YEARS = list(range(2001, 2016))
SCI_DRIVERS = {
    "SCI_01": "Deforestation",
    "SCI_02": "Shifting agriculture",
    "SCI_03": "Forestry",
    "SCI_05": "Urbanization",
    "SCI_04": "Wildfire",
}
SCI_ORDER = ["SCI_01", "SCI_02", "SCI_03", "SCI_05", "SCI_04"]
SCI_COLORS = {
    "SCI_01": "#8E24AA",
    "SCI_02": "#00ACC1",
    "SCI_03": "#FFB300",
    "SCI_05": "#D81B60",
    "SCI_04": "#43A047",
}
SCI_FIRE_KEY = "SCI_04"

# ---- 1.4 Unified 4-Category Harmonization ----
COMMON_ORDER = ["Wildfire", "Agriculture", "Forestry", "Others"]
COMMON_NAMES = {
    "Wildfire": "Wildfire",
    "Agriculture": "Agriculture",
    "Forestry": "Forestry",
    "Others": "Other disturbances",
}
COMMON_COLORS = {
    "Wildfire": "#D55E00",     # 火警红
    "Agriculture": "#E69F00",  # 麦黄色
    "Forestry": "#009E73",     # 森林绿
    "Others": "#56B4E9",       # 水蓝色
}

WRI_MAP_CODES = {
    "Agriculture": ["WRI_01", "WRI_02", "WRI_03"],
    "Forestry": ["WRI_04"],
    "Wildfire": ["WRI_05"],
    "Others": ["WRI_06", "WRI_07"],
}
GFD_MAP_CODES = {
    "Agriculture": ["GFD_11", "GFD_19", "GFD_21"],
    "Forestry": ["GFD_12", "GFD_13", "GFD_22"],
    "Wildfire": ["GFD_15"],
    "Others": ["GFD_14", "GFD_18", "GFD_20"],
}
SCI_MAP_CODES = {
    "Agriculture": ["SCI_02"],
    "Forestry": ["SCI_03"],
    "Wildfire": ["SCI_04"],
    "Others": ["SCI_01", "SCI_05"],
}


# ==============================================================================
# 2. 基础环境与绘图辅助函数 (Styling & Helpers)
# ==============================================================================

def setup_matplotlib_rc():
    """配置符合学术期刊规范的全局 Matplotlib 参数。"""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "figure.titlesize": 8,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "mathtext.default": "regular",
        }
    )


def format_axis(ax: plt.Axes):
    """统一坐标轴刻度与单边框格式。"""
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=5.5,
        width=0.5,
        length=2,
        direction="out",
        pad=2,
        top=False,
        right=False,
    )
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["left"].set_edgecolor("black")
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["bottom"].set_edgecolor("black")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.00):
    """添加子图小写字母序号。"""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.0, va="bottom", ha="right")


def get_csv_col_name(yr: int, driver_code: str) -> str:
    prefix, num_str = driver_code.split("_")
    num = str(int(num_str))
    return f"{yr}_{prefix}_{num}"


def one_decimal_formatter(x, pos) -> str:
    return f"{x:.1f}"


def two_decimal_formatter(x, pos) -> str:
    return f"{x:.2f}"


def run_mk_test_np(y_array: np.ndarray) -> Tuple[str, float, float]:
    """计算一维数组的 Mann-Kendall 趋势检验与 Sen's Slope。"""
    valid = ~np.isnan(y_array)
    if valid.sum() < 4:
        return "No Data", np.nan, np.nan
    res = mk.original_test(y_array[valid])
    return res.trend, res.p, res.slope


def plot_global_trend(ax: plt.Axes, x: Sequence, y: Sequence, color: str):
    """绘制全周期趋势拟合线。"""
    arr_x = np.asarray(x)
    arr_y = np.asarray(y, dtype=float)
    valid = ~np.isnan(arr_y)
    if valid.sum() < 4:
        return
    xv, yv = arr_x[valid], arr_y[valid]
    res = mk.original_test(yv)
    if res.p < 0.05:
        t = np.arange(len(yv))
        trend_line = res.slope * t + res.intercept
        ax.plot(
            xv,
            trend_line,
            color=color,
            linestyle=LS_GLOBAL,
            linewidth=LW_GLOBAL_TREND,
            alpha=ALPHA_GLOBAL_TREND,
            zorder=4,
        )


def plot_segment_trend(ax: plt.Axes, x: Sequence, y: Sequence, color: str):
    """绘制分段 (2001-2014 与 2015-2025) 趋势拟合线。"""
    arr_x = np.asarray(x)
    arr_y = np.asarray(y, dtype=float)
    for m in [arr_x <= 2014, arr_x >= 2015]:
        sub_x, sub_y = arr_x[m], arr_y[m]
        valid = ~np.isnan(sub_y)
        if valid.sum() < 4:
            continue
        xv, yv = sub_x[valid], sub_y[valid]
        res = mk.original_test(yv)
        if res.p < 0.05:
            t = np.arange(len(yv))
            trend_line = res.slope * t + res.intercept
            ax.plot(
                xv,
                trend_line,
                color=color,
                linestyle=LS_SEGMENT,
                linewidth=LW_SEGMENT_TREND,
                alpha=ALPHA_SEGMENT_TREND,
                zorder=4,
            )


# ==============================================================================
# 3. 数据清洗与分组衍生 (Data Preparation & Aggregations)
# ==============================================================================

def clean_iucn_cat(x) -> str:
    if pd.isna(x):
        return "Unknown"
    return str(x).strip().replace(" ", "")


def classify_iucn_group(x) -> str:
    xu = str(x).upper()
    if xu in ["IA", "IB", "I", "II"]:
        return "Strict PA (IUCN I–II)"
    elif xu in ["III", "IV", "V", "VI"]:
        return "Multi-use PA (IUCN III–VI)"
    return "Unknown"


def classify_biome(x) -> str:
    valid_bios = ["Temperate", "Boreal", "Mediterranean", "Tropical/subtropical"]
    x_str = str(x).strip()
    return x_str if x_str in valid_bios else "Other"


def prepare_dataset(filepath: str) -> pd.DataFrame:
    """读取原始驱动数据并统一大洲名称。"""
    df = pd.read_csv(filepath)
    if "Continent" in df.columns:
        df["Continent"] = df["Continent"].replace({"Australia": "Oceania"})
    return df


def prepare_gdfl_dataframe(wri_df: pd.DataFrame) -> pd.DataFrame:
    """准备 GDFL/WRI 衍生分类变量（大洲、保护区大小、IUCN、生物群落）。"""
    df = wri_df.copy()
    df["Continent"] = df["Continent"].replace({"Australia": "Oceania"})
    df["Continent_Group"] = df["Continent"].fillna("Unknown")
    df = df[df["Continent_Group"].isin(CONTINENT_ORDER_GDFL)].copy()

    df["GIS_AREA"] = pd.to_numeric(df["GIS_AREA"], errors="coerce").fillna(0.0)
    df["Size_Class"] = np.where(df["GIS_AREA"] < 1000, "SPA (<1000 ha)", "LPA (≥1000 ha)")
    df["IUCN_clean"] = df.get("IUCN_CAT", pd.Series(["Unknown"] * len(df), index=df.index)).apply(clean_iucn_cat)
    df["IUCN_Group"] = df["IUCN_clean"].apply(classify_iucn_group)
    df["Biome_Group"] = df.get("BIO_GRP", pd.Series(["Other"] * len(df), index=df.index)).apply(classify_biome)

    for yr in WRI_YEARS:
        for code in WRI_ORDER:
            col = get_csv_col_name(yr, code)
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def prepare_ghfd_dataframe(gfd_df: pd.DataFrame) -> pd.DataFrame:
    """准备 GHFD/GFD 衍生大洲分类变量与数值清洗。"""
    df = gfd_df.copy()
    df["Continent"] = df["Continent"].replace({"Australia": "Oceania"})
    df["Continent_Group"] = df["Continent"].fillna("Unknown")
    df = df[df["Continent_Group"].isin(CONTINENT_ORDER_GDFL)].copy()
    df["GIS_AREA"] = pd.to_numeric(df["GIS_AREA"], errors="coerce").fillna(0.0)

    for yr in GFD_YEARS:
        for code in GFD_ORDER:
            col = get_csv_col_name(yr, code)
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def sum_driver_codes(df: pd.DataFrame, yr: int, codes: List[str]) -> pd.Series:
    total = pd.Series(np.zeros(len(df)), index=df.index)
    for code in codes:
        col = get_csv_col_name(yr, code)
        if col in df.columns:
            total += pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return total


def aggregate_global_yearly(df: pd.DataFrame, years: Sequence[int], driver_order: List[str]) -> pd.DataFrame:
    rows = []
    for yr in years:
        row = {"Year": yr}
        for d in driver_order:
            col = get_csv_col_name(yr, d)
            row[d] = pd.to_numeric(df[col], errors="coerce").sum() if col in df.columns else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_global_total(df: pd.DataFrame, years: Sequence[int], driver_order: List[str]) -> Dict[str, float]:
    totals = {}
    for d in driver_order:
        val = 0.0
        for yr in years:
            col = get_csv_col_name(yr, d)
            if col in df.columns:
                val += pd.to_numeric(df[col], errors="coerce").sum()
        totals[d] = val
    return totals


def aggregate_unified_yearly(df: pd.DataFrame, years: Sequence[int], mapping_codes: Dict[str, List[str]]) -> pd.DataFrame:
    rows = []
    for yr in years:
        row = {"Year": yr}
        for common_cat, raw_codes in mapping_codes.items():
            val = 0.0
            for code in raw_codes:
                col = get_csv_col_name(yr, code)
                if col in df.columns:
                    val += pd.to_numeric(df[col], errors="coerce").sum()
            row[common_cat] = val
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_unified_total(df: pd.DataFrame, years: Sequence[int], mapping_codes: Dict[str, List[str]]) -> Dict[str, float]:
    totals = {}
    for common_cat, raw_codes in mapping_codes.items():
        val = 0.0
        for yr in years:
            for code in raw_codes:
                col = get_csv_col_name(yr, code)
                if col in df.columns:
                    val += pd.to_numeric(df[col], errors="coerce").sum()
        totals[common_cat] = val
    return totals


def aggregate_climate_anthro_by_group(df: pd.DataFrame, group_col: Optional[str] = None, group_value: Optional[str] = None) -> pd.DataFrame:
    sub = df.copy() if group_col is None else df[df[group_col] == group_value].copy()
    rows = []
    for yr in WRI_YEARS:
        climate_area = sum_driver_codes(sub, yr, GDFL_CLIMATE_CODES).sum()
        anthro_area = sum_driver_codes(sub, yr, GDFL_ANTHRO_CODES).sum()
        rows.append(
            {
                "Year": yr,
                "Climate_Area_Mha": climate_area / AREA_SCALE,
                "Anthro_Area_Mha": anthro_area / AREA_SCALE,
            }
        )
    return pd.DataFrame(rows)


def aggregate_common_classes_by_group(
    df: pd.DataFrame,
    mapping_codes: Dict[str, List[str]] = WRI_MAP_CODES,
    years: Sequence[int] = WRI_YEARS,
    group_col: Optional[str] = None,
    group_value: Optional[str] = None,
) -> pd.DataFrame:
    sub = df.copy() if group_col is None else df[df[group_col] == group_value].copy()
    rows = []
    for yr in years:
        row = {"Year": yr}
        for common_cat, raw_codes in mapping_codes.items():
            area = 0.0
            for code in raw_codes:
                col = get_csv_col_name(yr, code)
                if col in sub.columns:
                    area += pd.to_numeric(sub[col], errors="coerce").fillna(0.0).sum()
            row[common_cat] = area / AREA_SCALE
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_unified_total_for_groups(df: pd.DataFrame, group_items: List[Tuple[str, str, str]]) -> Dict[str, Dict[str, float]]:
    data = {}
    for title, group_col, group_value in group_items:
        sub = df[df[group_col] == group_value]
        totals = {}
        for cat, codes in WRI_MAP_CODES.items():
            val = 0.0
            for yr in WRI_YEARS:
                for code in codes:
                    col = get_csv_col_name(yr, code)
                    if col in sub.columns:
                        val += pd.to_numeric(sub[col], errors="coerce").fillna(0.0).sum()
            totals[cat] = val / AREA_SCALE
        data[title] = totals
    return data


def aggregate_unified_total_for_continents(df: pd.DataFrame, mapping_codes: Dict[str, List[str]], years: Sequence[int]) -> Dict[str, Dict[str, float]]:
    data = {}
    for cont in CONTINENT_ORDER_GDFL:
        sub = df[df["Continent_Group"] == cont]
        totals = {}
        for cat, codes in mapping_codes.items():
            val = 0.0
            for yr in years:
                for code in codes:
                    col = get_csv_col_name(yr, code)
                    if col in sub.columns:
                        val += pd.to_numeric(sub[col], errors="coerce").fillna(0.0).sum()
            totals[cat] = val / AREA_SCALE
        data[cont] = totals
    return data


# ==============================================================================
# 4. 图表生成逻辑 (Plotting Workflows)
# ==============================================================================

# ---- 4.1 原始多分类对比图 (Raw Categories Composite) ----
def plot_stacked_total_three(ax: plt.Axes, sci_totals: Dict, gfd_totals: Dict, wri_totals: Dict):
    dataset_names = ["DGFL\n(2001–2015)", "GHFD\n(2001–2020)", "GDFL\n(2001–2025)"]
    y_positions = [2, 1, 0]
    total_max = max(sum(sci_totals.values()), sum(gfd_totals.values()), sum(wri_totals.values())) / AREA_SCALE

    for y, totals, order, colors in [
        (2, sci_totals, SCI_ORDER, SCI_COLORS),
        (1, gfd_totals, GFD_ORDER, GFD_COLORS),
        (0, wri_totals, WRI_ORDER, WRI_COLORS),
    ]:
        left = 0.0
        for d in order:
            v = totals[d] / AREA_SCALE
            ax.barh(y, v, left=left, color=colors[d], edgecolor=colors[d], linewidth=0.5, height=0.55)
            left += v

    ax.set_yticks(y_positions)
    ax.set_yticklabels(dataset_names)
    ax.set_xlim(0, total_max * 1.08)
    ax.set_xlabel(f"Disturbance area ({AREA_UNIT})", fontsize=5.5)
    ax.set_title("Global cumulative driver composition", fontsize=5.5, pad=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(one_decimal_formatter))
    format_axis(ax)


def plot_stacked_yearly_panel_with_fire(
    ax: plt.Axes,
    yearly_df: pd.DataFrame,
    order: List[str],
    colors: Dict[str, str],
    title: str,
    years: Sequence[int],
    fire_key: Optional[str] = None,
):
    bottom = np.zeros(len(yearly_df))
    for d in order:
        vals = yearly_df[d].values / AREA_SCALE
        ax.bar(
            yearly_df["Year"], vals, bottom=bottom, width=0.8,
            color=colors[d], edgecolor=colors[d], linewidth=0.5, alpha=0.90, zorder=1
        )
        bottom += vals

    ax.set_title(title, fontsize=5.5, pad=3)
    ax.set_xlim(min(years) - 0.6, max(years) + 0.6)

    if max(years) >= 2025:
        xticks = [years[0], 2005, 2010, 2015, 2020, 2025]
    elif max(years) >= 2020:
        xticks = [years[0], 2005, 2010, 2015, 2020, years[-1]]
    else:
        xticks = [years[0], 2005, 2010, years[-1]]

    xticks = sorted(list(dict.fromkeys([xv for xv in xticks if min(years) <= xv <= max(years)])))
    ax.set_xticks(xticks)
    ax.set_xlabel("Year", fontsize=5.5)
    ax.set_ylabel(f"Disturbance area ({AREA_UNIT})", fontsize=5.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(one_decimal_formatter))
    format_axis(ax)


def add_bottom_legends_raw(fig: plt.Figure):
    ax_leg_wri = fig.add_axes([0.00, 0.00, 0.28, 0.13])
    ax_leg_gfd = fig.add_axes([0.43, 0.00, 0.35, 0.13])
    ax_leg_sci = fig.add_axes([0.82, 0.00, 0.18, 0.13])

    for ax_leg in [ax_leg_wri, ax_leg_gfd, ax_leg_sci]:
        ax_leg.axis("off")

    ax_leg_wri.text(0.0, 1.00, "GDFL", transform=ax_leg_wri.transAxes, fontsize=5.5, ha="left", va="bottom")
    wri_handles = [
        mpatches.Patch(facecolor=WRI_COLORS[d], edgecolor=WRI_COLORS[d], linewidth=0.5, label=WRI_DRIVERS[d])
        for d in WRI_ORDER
    ]
    ax_leg_wri.legend(
        handles=wri_handles, loc="upper left", bbox_to_anchor=(0.0, 0.92),
        frameon=False, ncol=2, fontsize=5.5, handlelength=1.5, labelspacing=0.5, columnspacing=1.0, borderaxespad=0.0
    )

    ax_leg_gfd.text(0.0, 1.00, "GHFD", transform=ax_leg_gfd.transAxes, fontsize=5.5, ha="left", va="bottom")
    gfd_handles = [
        mpatches.Patch(facecolor=GFD_COLORS[d], edgecolor=GFD_COLORS[d], linewidth=0.5, label=GFD_DRIVERS[d])
        for d in GFD_ORDER
    ]
    ax_leg_gfd.legend(
        handles=gfd_handles, loc="upper left", bbox_to_anchor=(0.0, 0.92),
        frameon=False, ncol=2, fontsize=5.5, handlelength=1.5, labelspacing=0.5, columnspacing=1.0, borderaxespad=0.0
    )

    ax_leg_sci.text(0.0, 1.00, "DGFL", transform=ax_leg_sci.transAxes, fontsize=5.5, ha="left", va="bottom")
    sci_handles = [
        mpatches.Patch(facecolor=SCI_COLORS[d], edgecolor=SCI_COLORS[d], linewidth=0.5, label=SCI_DRIVERS[d])
        for d in SCI_ORDER
    ]
    ax_leg_sci.legend(
        handles=sci_handles, loc="upper left", bbox_to_anchor=(0.0, 0.92),
        frameon=False, ncol=1, fontsize=5.5, handlelength=1.5, labelspacing=0.5, columnspacing=1.0, borderaxespad=0.0
    )


# ---- 4.2 统一四分类图 (Unified 4 Categories) ----
def plot_stacked_total_unified(ax: plt.Axes, sci_totals: Dict, gfd_totals: Dict, wri_totals: Dict):
    dataset_names = ["DGFL\n(2001–2015)", "GHFD\n(2001–2020)", "GDFL\n(2001–2025)"]
    y_positions = [2, 1, 0]

    for y, totals in [(2, sci_totals), (1, gfd_totals), (0, wri_totals)]:
        left = 0.0
        total_area = sum(totals.values())

        for cat in COMMON_ORDER:
            v_pct = (totals[cat] / total_area * 100) if total_area > 0 else 0.0
            ax.barh(
                y, v_pct, left=left, color=COMMON_COLORS[cat], edgecolor=COMMON_COLORS[cat],
                linewidth=0.5, height=0.55
            )
            if cat == "Wildfire" and v_pct > 2:
                ax.text(
                    left + v_pct / 2, y, f"{v_pct:.0f}%",
                    ha="center", va="center", fontsize=5.5, color="white", fontweight="bold"
                )
            left += v_pct

    ax.set_yticks(y_positions)
    ax.set_yticklabels(dataset_names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of disturbed area (%)", fontsize=5.5)
    ax.set_title("Global cumulative driver composition", fontsize=5.5, pad=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))
    format_axis(ax)


def plot_stacked_yearly_panel_unified(ax: plt.Axes, yearly_df: pd.DataFrame, title: str, years: Sequence[int]):
    bottom = np.zeros(len(yearly_df))
    for cat in COMMON_ORDER:
        vals = yearly_df[cat].values / AREA_SCALE
        ax.bar(
            yearly_df["Year"], vals, bottom=bottom, width=0.8,
            color=COMMON_COLORS[cat], edgecolor=COMMON_COLORS[cat],
            linewidth=0.5, alpha=0.90, zorder=1
        )
        bottom += vals

    ax.set_title(title, fontsize=5.5, pad=3)
    ax.set_xlim(min(years) - 0.6, max(years) + 0.6)

    if max(years) >= 2025:
        xticks = [years[0], 2005, 2010, 2015, 2020, 2025]
    elif max(years) >= 2020:
        xticks = [years[0], 2005, 2010, 2015, 2020, years[-1]]
    else:
        xticks = [years[0], 2005, 2010, years[-1]]

    xticks = sorted(list(dict.fromkeys([xv for xv in xticks if min(years) <= xv <= max(years)])))
    ax.set_xticks(xticks)
    ax.set_xlabel("Year", fontsize=5.5)
    ax.set_ylabel(f"Disturbance area ({AREA_UNIT})", fontsize=5.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(one_decimal_formatter))
    format_axis(ax)


def add_unified_legends(fig: plt.Figure):
    ax_leg_bar = fig.add_axes([0.1, 0.08, 0.8, 0.06])
    ax_leg_bar.axis("off")
    bar_handles = [
        mpatches.Patch(
            facecolor=COMMON_COLORS[d], edgecolor=COMMON_COLORS[d],
            linewidth=0.5, label=COMMON_NAMES[d]
        )
        for d in COMMON_ORDER
    ]
    ax_leg_bar.legend(
        handles=bar_handles, loc="center", ncol=len(COMMON_ORDER),
        frameon=False, fontsize=5.5, handlelength=1.5, columnspacing=1.5
    )


# ---- 4.3 区域时序与 MK 趋势检验导出 ----
def plot_climate_anthro_lines(ax: plt.Axes, ts_df: pd.DataFrame, title: str, show_ylabel: bool = True):
    ax.plot(ts_df["Year"], ts_df["Climate_Area_Mha"], color=CLIMATE_LINE_COLOR, linewidth=1.1, label="Climate-related")
    ax.plot(ts_df["Year"], ts_df["Anthro_Area_Mha"], color=ANTHRO_LINE_COLOR, linewidth=1.1, label="Anthropogenic")

    plot_segment_trend(ax, ts_df["Year"].values, ts_df["Climate_Area_Mha"].values, CLIMATE_LINE_COLOR)
    plot_global_trend(ax, ts_df["Year"].values, ts_df["Climate_Area_Mha"].values, CLIMATE_LINE_COLOR)

    plot_segment_trend(ax, ts_df["Year"].values, ts_df["Anthro_Area_Mha"].values, ANTHRO_LINE_COLOR)
    plot_global_trend(ax, ts_df["Year"].values, ts_df["Anthro_Area_Mha"].values, ANTHRO_LINE_COLOR)

    ax.axvline(2015, color=YEAR_MARK_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_title(title, fontsize=5.5, pad=1, loc="left")
    ax.set_xlim(WRI_YEARS[0], WRI_YEARS[-1])
    ax.set_xticks([2005, 2015, 2025])
    ax.set_xlabel("Year", fontsize=5.5, labelpad=1)

    if show_ylabel:
        ax.set_ylabel(f"Disturbance area ({AREA_UNIT})", fontsize=5.5, labelpad=1)

    ax.tick_params(axis="both", labelsize=5.5, length=2, width=0.5, direction="out")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(two_decimal_formatter))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)


def plot_gdfl_region_climate_anthro_figure(wri_df: pd.DataFrame, out_fig_path: str, out_excel_path: str):
    df = prepare_gdfl_dataframe(wri_df)
    panel_items = [("Global", None, None)]
    panel_items += [(cont, "Continent_Group", cont) for cont in CONTINENT_ORDER_GDFL]

    fig, axes = plt.subplots(
        2, 4, figsize=(17.5 * CM_TO_INCH, 8.0 * CM_TO_INCH),
        gridspec_kw={"wspace": 0.50, "hspace": 0.55}
    )
    axes_flat = axes.flatten()
    trend_results = []

    for i, (title, group_col, group_value) in enumerate(panel_items):
        ax = axes_flat[i]
        ts_df = aggregate_climate_anthro_by_group(df, group_col=group_col, group_value=group_value)

        years_arr = ts_df["Year"].values
        mask_p1 = years_arr <= 2014
        mask_p2 = years_arr >= 2015

        for metric_col, metric_name in [("Climate_Area_Mha", "Climate-related"), ("Anthro_Area_Mha", "Anthropogenic")]:
            y_data = ts_df[metric_col].values * AREA_SCALE  # 转换为 ha 计算真实斜率

            trend_all, pval_all, slope_all = run_mk_test_np(y_data)
            trend_p1, pval_p1, slope_p1 = run_mk_test_np(y_data[mask_p1])
            trend_p2, pval_p2, slope_p2 = run_mk_test_np(y_data[mask_p2])

            trend_results.append(
                {
                    "Region": title,
                    "Driver": metric_name,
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

        is_leftmost = (i % 4 == 0)
        plot_climate_anthro_lines(ax, ts_df, title, show_ylabel=is_leftmost)
        add_panel_label(ax, chr(ord("a") + i), x=-0.18, y=1.02)

    ax_leg = axes_flat[-1]
    ax_leg.axis("off")
    legend_handles = [
        Line2D([0], [0], color=CLIMATE_LINE_COLOR, linewidth=1.2, label="Climate-related"),
        Line2D([0], [0], color=ANTHRO_LINE_COLOR, linewidth=1.2, label="Anthropogenic"),
        Line2D([0], [0], color="#333333", lw=LW_GLOBAL_TREND, linestyle=LS_GLOBAL, label="Long-term trend (2001–2025, p < 0.05)"),
        Line2D([0], [0], color="#333333", lw=LW_SEGMENT_TREND, linestyle=LS_SEGMENT, label="Piecewise trend (p < 0.05)"),
    ]
    ax_leg.legend(
        handles=legend_handles, loc="center left", bbox_to_anchor=(-0.45, 0.5),
        frameon=False, fontsize=5.2, handlelength=3.0, labelspacing=0.8
    )

    plt.savefig(out_fig_path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"✅ GDFL 区域气候与人为时序图已保存至:\n{out_fig_path}")

    # 导出 Excel 统计结果
    df_trends = pd.DataFrame(trend_results)
    for col in ["P-value (2001-2025)", "P-value (2001-2014)", "P-value (2015-2025)"]:
        df_trends[col] = df_trends[col].apply(
            lambda x: "<0.001" if isinstance(x, (int, float)) and x < 0.001 else (f"{x:.3f}" if pd.notnull(x) else "NaN")
        )
    for col in ["Sen Slope (2001-2025)", "Sen Slope (2001-2014)", "Sen Slope (2015-2025)"]:
        df_trends[col] = df_trends[col].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "NaN")

    df_trends.to_excel(out_excel_path, index=False)
    print(f"✅ 区域趋势检验统计表已导出至:\n{out_excel_path}")


# ---- 4.4 子分组 2 行与 5 行排版图 ----
def plot_group_cumulative_unified(ax: plt.Axes, group_totals: Dict, group_names: List[str]):
    y_positions = np.arange(len(group_names))[::-1]
    for i, name in enumerate(group_names):
        totals = group_totals[name]
        total_area = sum(totals.values())
        left = 0.0
        y = y_positions[i]

        for cat in COMMON_ORDER:
            v_pct = (totals[cat] / total_area * 100) if total_area > 0 else 0.0
            ax.barh(
                y, v_pct, left=left, color=COMMON_COLORS[cat], edgecolor=COMMON_COLORS[cat],
                linewidth=0.5, height=0.45
            )
            if cat == "Wildfire" and v_pct > 2:
                ax.text(
                    left + v_pct / 2, y, f"{v_pct:.0f}%",
                    ha="center", va="center", fontsize=5.0, color="white", fontweight="bold"
                )
            left += v_pct

    ax.set_yticks(y_positions)
    ax.set_yticklabels(group_names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of disturbed area (%)", fontsize=5.5)
    ax.set_title("Cumulative driver composition (2001–2025)", fontsize=5.5, pad=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))
    format_axis(ax)


def plot_common_stacked_bars(
    ax: plt.Axes,
    yearly_df: pd.DataFrame,
    title: str,
    years: Sequence[int] = WRI_YEARS,
):
    bottom = np.zeros(len(yearly_df))
    for cat in COMMON_ORDER:
        vals = yearly_df[cat].values
        ax.bar(
            yearly_df["Year"], vals, bottom=bottom, width=0.8,
            color=COMMON_COLORS[cat], edgecolor=COMMON_COLORS[cat],
            linewidth=0.4, alpha=0.92
        )
        bottom += vals

    ax.axvline(2015, color=YEAR_MARK_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_title(title, fontsize=5.5, pad=1, loc="left")
    ax.set_xlim(years[0] - 0.6, years[-1] + 0.6)
    ax.set_xticks([2001, 2005, 2010, 2015, 2020, 2025] if max(years) >= 2025 else [2001, 2005, 2010, 2015, 2020])
    ax.set_xlabel("Year", fontsize=5.5, labelpad=1)
    ax.set_ylabel(f"Disturbance area ({AREA_UNIT})", fontsize=5.5, labelpad=1)
    ax.tick_params(axis="both", labelsize=5.5, length=2, width=0.5, direction="out")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(two_decimal_formatter))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)


def plot_gdfl_subgroup_2row_figure(df: pd.DataFrame, group_items: List[Tuple[str, str, str]], output_path: str):
    fig = plt.figure(figsize=(16 * CM_TO_INCH, 7.8 * CM_TO_INCH))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.91, bottom=0.16)
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.35, hspace=0.50)

    ax_cum = fig.add_subplot(gs[:, 0])
    group_totals = aggregate_unified_total_for_groups(df, group_items)
    group_names = [item[0] for item in group_items]
    plot_group_cumulative_unified(ax_cum, group_totals, group_names)
    add_panel_label(ax_cum, "a", x=-0.28, y=1.02)

    for row_idx, (title, group_col, group_value) in enumerate(group_items):
        ax_stack = fig.add_subplot(gs[row_idx, 1])
        stack_df = aggregate_common_classes_by_group(df, group_col=group_col, group_value=group_value)
        plot_common_stacked_bars(ax_stack, stack_df, f"{title}")
        add_panel_label(ax_stack, chr(ord("b") + row_idx), x=-0.16, y=1.04)

    stack_handles = [
        mpatches.Patch(facecolor=COMMON_COLORS[cat], edgecolor=COMMON_COLORS[cat], linewidth=0.4, label=COMMON_NAMES[cat])
        for cat in COMMON_ORDER
    ]
    ax_leg = fig.add_axes([0.1, 0.035, 0.8, 0.02])
    ax_leg.axis("off")
    ax_leg.legend(handles=stack_handles, loc="center", ncol=4, frameon=False, fontsize=5.5, handlelength=1.5, columnspacing=1.5)

    plt.savefig(output_path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"✅ GDFL 2行分组图已保存至:\n{output_path}")


def plot_gdfl_biome_5row_figure(df: pd.DataFrame, group_items: List[Tuple[str, str, str]], output_path: str):
    fig = plt.figure(figsize=(16 * CM_TO_INCH, 15.5 * CM_TO_INCH))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.95, bottom=0.09)
    gs = gridspec.GridSpec(5, 2, figure=fig, wspace=0.35, hspace=0.45)

    ax_cum = fig.add_subplot(gs[:, 0])
    group_totals = aggregate_unified_total_for_groups(df, group_items)
    group_names = [item[0] for item in group_items]
    plot_group_cumulative_unified(ax_cum, group_totals, group_names)
    add_panel_label(ax_cum, "a", x=-0.28, y=1.01)

    for row_idx, (title, group_col, group_value) in enumerate(group_items):
        ax_stack = fig.add_subplot(gs[row_idx, 1])
        stack_df = aggregate_common_classes_by_group(df, group_col=group_col, group_value=group_value)
        plot_common_stacked_bars(ax_stack, stack_df, f"{title}")
        add_panel_label(ax_stack, chr(ord("b") + row_idx), x=-0.16, y=1.04)

    stack_handles = [
        mpatches.Patch(facecolor=COMMON_COLORS[cat], edgecolor=COMMON_COLORS[cat], linewidth=0.4, label=COMMON_NAMES[cat])
        for cat in COMMON_ORDER
    ]
    ax_leg = fig.add_axes([0.1, 0.02, 0.8, 0.02])
    ax_leg.axis("off")
    ax_leg.legend(handles=stack_handles, loc="center", ncol=4, frameon=False, fontsize=5.5, handlelength=1.5, columnspacing=1.5)

    plt.savefig(output_path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"✅ GDFL 生物群落 5行图已保存至:\n{output_path}")


# ---- 4.5 大洲附图 (Supplementary Fig 8) ----
def plot_continent_cumulative_unified(ax: plt.Axes, cont_totals: Dict, title_text: str):
    y_positions = np.arange(len(CONTINENT_ORDER_GDFL))[::-1]
    for i, cont in enumerate(CONTINENT_ORDER_GDFL):
        totals = cont_totals[cont]
        total_area = sum(totals.values())
        shares = {cat: (val / total_area * 100 if total_area > 0 else 0) for cat, val in totals.items()}
        top2_cats = sorted(shares, key=shares.get, reverse=True)[:2]

        left = 0.0
        y = y_positions[i]
        for cat in COMMON_ORDER:
            v_pct = shares[cat]
            ax.barh(
                y, v_pct, left=left, color=COMMON_COLORS[cat], edgecolor=COMMON_COLORS[cat],
                linewidth=0.5, height=0.6
            )
            if cat in top2_cats and v_pct > 5:
                ax.text(
                    left + v_pct / 2, y, f"{v_pct:.0f}%",
                    ha="center", va="center", fontsize=5.0, color="white", fontweight="bold"
                )
            left += v_pct

    ax.set_yticks(y_positions)
    ax.set_yticklabels(CONTINENT_ORDER_GDFL)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of disturbed area (%)", fontsize=5.5)
    ax.set_title(title_text, fontsize=5.5, pad=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))
    format_axis(ax)


def plot_continent_supp8(
    df: pd.DataFrame,
    mapping_codes: Dict[str, List[str]],
    years: Sequence[int],
    title_prefix: str,
    output_path: str,
):
    fig = plt.figure(figsize=(16 * CM_TO_INCH, 18 * CM_TO_INCH))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.96, bottom=0.07)
    gs = gridspec.GridSpec(4, 2, figure=fig, wspace=0.30, hspace=0.40)

    ax_cum = fig.add_subplot(gs[0, :])
    cont_totals = aggregate_unified_total_for_continents(df, mapping_codes, years)
    plot_continent_cumulative_unified(ax_cum, cont_totals, f"Cumulative driver composition by continent ({years[0]}–{years[-1]})")
    add_panel_label(ax_cum, "a", x=-0.06, y=1.02)

    for i, cont in enumerate(CONTINENT_ORDER_GDFL):
        row = (i // 2) + 1
        col = i % 2
        ax = fig.add_subplot(gs[row, col])
        yearly_df = aggregate_common_classes_by_group(df, mapping_codes=mapping_codes, years=years, group_col="Continent_Group", group_value=cont)
        plot_common_stacked_bars(ax, yearly_df, f"{cont}", years=years)
        add_panel_label(ax, chr(ord("b") + i), x=-0.16, y=1.02)

    ax_leg = fig.add_axes([0.1, 0.01, 0.8, 0.02])
    ax_leg.axis("off")
    bar_handles = [
        mpatches.Patch(facecolor=COMMON_COLORS[d], edgecolor=COMMON_COLORS[d], linewidth=0.5, label=COMMON_NAMES[d])
        for d in COMMON_ORDER
    ]
    ax_leg.legend(handles=bar_handles, loc="center", ncol=len(COMMON_ORDER), frameon=False, fontsize=5.5, handlelength=1.5, columnspacing=1.5)

    plt.savefig(output_path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"✅ Supplementary Fig 8 ({title_prefix}) 已保存至:\n{output_path}")


# ==============================================================================
# 5. 终端检查统计打印 (Terminal Statistics Printers)
# ==============================================================================

def print_wri_four_categories_area(wri_df: pd.DataFrame):
    """在终端输出 WRI/GDFL 全球及各大洲四类驱动力的累计受扰动面积与占比。"""
    df = prepare_gdfl_dataframe(wri_df)
    regions = [("Global", None, None)] + [(cont, "Continent_Group", cont) for cont in CONTINENT_ORDER_GDFL]

    print("\n" + "=" * 95)
    print(" 📊 【WRI / GDFL 累计受扰动面积与占比 (2001–2025 年汇总)】")
    print("=" * 95)
    print(f"{'Region':<16} | {'Total (Mha)':<12} | {'Agriculture':<16} | {'Forestry':<16} | {'Wildfire':<16} | {'Others':<16}")
    print("-" * 95)

    for title, group_col, group_value in regions:
        sub = df.copy() if group_col is None else df[df[group_col] == group_value].copy()
        totals_ha = {}
        for cat, codes in WRI_MAP_CODES.items():
            val = 0.0
            for yr in WRI_YEARS:
                for code in codes:
                    col = get_csv_col_name(yr, code)
                    if col in sub.columns:
                        val += pd.to_numeric(sub[col], errors="coerce").fillna(0.0).sum()
            totals_ha[cat] = val

        sum_total_ha = sum(totals_ha.values())
        sum_total_mha = sum_total_ha / AREA_SCALE

        cat_str_dict = {}
        for cat in COMMON_ORDER:
            area_mha = totals_ha[cat] / AREA_SCALE
            pct = (totals_ha[cat] / sum_total_ha * 100) if sum_total_ha > 0 else 0.0
            cat_str_dict[cat] = f"{area_mha:.2f} Mha ({pct:.1f}%)"

        print(
            f"{title:<16} | {sum_total_mha:<12.2f} | {cat_str_dict['Agriculture']:<16} | "
            f"{cat_str_dict['Forestry']:<16} | {cat_str_dict['Wildfire']:<16} | {cat_str_dict['Others']:<16}"
        )
    print("=" * 95 + "\n")


def print_specific_trends(wri_df: pd.DataFrame):
    """在终端输出 WRI/GDFL 全球 4 分类与非洲农业的三段式 MK 趋势检验结果。"""
    df = prepare_gdfl_dataframe(wri_df)
    global_ts = aggregate_unified_yearly(df, WRI_YEARS, WRI_MAP_CODES)

    africa_df = df[df["Continent_Group"] == "Africa"]
    africa_agri_rows = []
    for yr in WRI_YEARS:
        agri_area = 0.0
        for code in WRI_MAP_CODES["Agriculture"]:
            col = get_csv_col_name(yr, code)
            if col in africa_df.columns:
                agri_area += pd.to_numeric(africa_df[col], errors="coerce").fillna(0.0).sum()
        africa_agri_rows.append({"Year": yr, "Agriculture": agri_area})
    africa_agri_ts = pd.DataFrame(africa_agri_rows)

    def calc_three_period_mk(series, years):
        mask_p1 = years <= 2014
        mask_p2 = years >= 2015
        y_all = series.values
        res_all = run_mk_test_np(y_all)
        res_p1 = run_mk_test_np(y_all[mask_p1])
        res_p2 = run_mk_test_np(y_all[mask_p2])
        return {
            "2001-2025": (res_all[2], res_all[1]),
            "2001-2014": (res_p1[2], res_p1[1]),
            "2015-2025": (res_p2[2], res_p2[1]),
        }

    def fmt_pval(p):
        return "NaN" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")

    def fmt_slope(s):
        return "NaN" if pd.isna(s) else f"{s:.2f}"

    print("\n" + "=" * 95)
    print(" 📊 【WRI / GDFL 数据集中趋势检验结果 (MK Test & Sen's Slope)】")
    print("=" * 95)
    print(f"{'Scope / Driver':<28} | {'2001–2025 Slope (P-val)':<20} | {'2001–2014 Slope (P-val)':<20} | {'2015–2025 Slope (P-val)':<20}")
    print("-" * 95)

    years_arr = global_ts["Year"].values
    for cat in COMMON_ORDER:
        res = calc_three_period_mk(global_ts[cat], years_arr)
        str_all = f"{fmt_slope(res['2001-2025'][0])} ({fmt_pval(res['2001-2025'][1])})"
        str_p1 = f"{fmt_slope(res['2001-2014'][0])} ({fmt_pval(res['2001-2014'][1])})"
        str_p2 = f"{fmt_slope(res['2015-2025'][0])} ({fmt_pval(res['2015-2025'][1])})"
        print(f"{f'Global: {cat}':<28} | {str_all:<20} | {str_p1:<20} | {str_p2:<20}")

    print("-" * 95)
    res_af = calc_three_period_mk(africa_agri_ts["Agriculture"], years_arr)
    str_all = f"{fmt_slope(res_af['2001-2025'][0])} ({fmt_pval(res_af['2001-2025'][1])})"
    str_p1 = f"{fmt_slope(res_af['2001-2014'][0])} ({fmt_pval(res_af['2001-2014'][1])})"
    str_p2 = f"{fmt_slope(res_af['2015-2025'][0])} ({fmt_pval(res_af['2015-2025'][1])})"
    print(f"{'Africa: Agriculture':<28} | {str_all:<20} | {str_p1:<20} | {str_p2:<20}")
    print("=" * 95)
    print("注：斜率 (Sen's Slope) 单位为 ha yr⁻¹；括号内为 P 值。")
    print("=" * 95 + "\n")


# ==============================================================================
# 6. 主程序入口 (CLI Main)
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Dataset Forest Disturbance Driver Harmonization & Analysis")
    parser.add_argument(
        "--wri-input",
        "-w",
        type=str,
        default="data/Stats_WRI_BIO.csv",
        help="Path to GDFL / WRI statistics CSV",
    )
    parser.add_argument(
        "--gfd-input",
        "-g",
        type=str,
        default="data/Stats_GFD_BIO.csv",
        help="Path to GHFD / GFD statistics CSV",
    )
    parser.add_argument(
        "--sci-input",
        "-s",
        type=str,
        default="data/Stats_SCI_BIO.csv",
        help="Path to DGFL / SCI statistics CSV",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="results",
        help="Directory to save output figures and Excel tables",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_matplotlib_rc()

    os.makedirs(args.output_dir, exist_ok=True)

    # 声明所有输出文件路径
    out_fig_raw = os.path.join(args.output_dir, "Figure4_MultiDataset_Raw_Categories.png")
    out_fig_uni_ab = os.path.join(args.output_dir, "Figure4_Harmonized_4Categories_AB.png")
    out_fig_uni_cd = os.path.join(args.output_dir, "Figure4_Harmonized_4Categories_CD.png")
    out_fig_region_ts = os.path.join(args.output_dir, "Supplementary_Figure_WRI_Region_Climate_Anthro.png")
    out_excel_region_trends = os.path.join(args.output_dir, "Supplementary_Table_WRI_Region_Trends.xlsx")
    out_fig_iucn = os.path.join(args.output_dir, "Supplementary_Figure_WRI_IUCN_Harmonized.png")
    out_fig_size = os.path.join(args.output_dir, "Supplementary_Figure_WRI_SizeClass_Harmonized.png")
    out_fig_biome = os.path.join(args.output_dir, "Supplementary_Figure_WRI_Biome_Harmonized.png")
    out_fig_supp8_wri = os.path.join(args.output_dir, "Supplementary_Figure_WRI_Continents_Harmonized.png")
    out_fig_supp8_ghfd = os.path.join(args.output_dir, "Supplementary_Figure_GFD_Continents_Harmonized.png")

    print("=" * 80)
    print("步骤 1: 读取三套数据集并执行预处理...")
    print("=" * 80)
    wri_df = prepare_dataset(args.wri_input)
    gfd_df = prepare_dataset(args.gfd_input)
    sci_df = prepare_dataset(args.sci_input)

    # 1. 终端打印统计指标
    print_wri_four_categories_area(wri_df)
    print_specific_trends(wri_df)

    # 2. 绘制 GDFL 区域时序图与导出 MK 趋势检验 Excel
    print("\n" + "=" * 80)
    print("步骤 2: 绘制 GDFL 大洲气候与人为时序并导出趋势检验...")
    print("=" * 80)
    plot_gdfl_region_climate_anthro_figure(wri_df, out_fig_region_ts, out_excel_region_trends)

    # 3. 绘制 GDFL 子分组堆叠图 (IUCN, Size, Biome)
    print("\n" + "=" * 80)
    print("步骤 3: 绘制 GDFL 子分组堆叠图 (IUCN, Size, Biome)...")
    print("=" * 80)
    df_gdfl = prepare_gdfl_dataframe(wri_df)
    iucn_group_items = [
        ("Strict PA (IUCN I–II)", "IUCN_Group", "Strict PA (IUCN I–II)"),
        ("Multi-use PA (IUCN III–VI)", "IUCN_Group", "Multi-use PA (IUCN III–VI)"),
    ]
    size_group_items = [
        ("LPA (≥1000 ha)", "Size_Class", "LPA (≥1000 ha)"),
        ("SPA (<1000 ha)", "Size_Class", "SPA (<1000 ha)"),
    ]
    biome_group_items = [
        ("Tropical/subtropical", "Biome_Group", "Tropical/subtropical"),
        ("Temperate", "Biome_Group", "Temperate"),
        ("Boreal", "Biome_Group", "Boreal"),
        ("Mediterranean", "Biome_Group", "Mediterranean"),
        ("Other", "Biome_Group", "Other"),
    ]
    plot_gdfl_subgroup_2row_figure(df_gdfl, iucn_group_items, out_fig_iucn)
    plot_gdfl_subgroup_2row_figure(df_gdfl, size_group_items, out_fig_size)
    plot_gdfl_biome_5row_figure(df_gdfl, biome_group_items, out_fig_biome)

    # 4. 绘制大洲四分类附图 (WRI & GFD)
    print("\n" + "=" * 80)
    print("步骤 4: 绘制大洲四分类附图 (WRI & GFD)...")
    print("=" * 80)
    plot_continent_supp8(df_gdfl, WRI_MAP_CODES, WRI_YEARS, "WRI", out_fig_supp8_wri)
    df_ghfd = prepare_ghfd_dataframe(gfd_df)
    plot_continent_supp8(df_ghfd, GFD_MAP_CODES, GFD_YEARS, "GHFD", out_fig_supp8_ghfd)

    # 5. 生成原始细分类对比图 (Raw Categories Composite)
    print("\n" + "=" * 80)
    print("步骤 5: 生成原始细分类对比图 (Figure 4 Raw)...")
    print("=" * 80)
    wri_yearly = aggregate_global_yearly(wri_df, WRI_YEARS, WRI_ORDER)
    gfd_yearly = aggregate_global_yearly(gfd_df, GFD_YEARS, GFD_ORDER)
    sci_yearly = aggregate_global_yearly(sci_df, SCI_YEARS, SCI_ORDER)

    wri_totals = aggregate_global_total(wri_df, WRI_YEARS, WRI_ORDER)
    gfd_totals = aggregate_global_total(gfd_df, GFD_YEARS, GFD_ORDER)
    sci_totals = aggregate_global_total(sci_df, SCI_YEARS, SCI_ORDER)

    fig1 = plt.figure(figsize=(14.5 * CM_TO_INCH, 13 * CM_TO_INCH))
    fig1.subplots_adjust(left=0.07, right=0.98, top=0.96, bottom=0.22)
    gs1 = gridspec.GridSpec(2, 2, figure=fig1, wspace=0.22, hspace=0.30)

    ax1 = fig1.add_subplot(gs1[0, 0])
    plot_stacked_total_three(ax1, sci_totals, gfd_totals, wri_totals)
    add_panel_label(ax1, "a")

    ax2 = fig1.add_subplot(gs1[0, 1])
    plot_stacked_yearly_panel_with_fire(ax2, wri_yearly, WRI_ORDER, WRI_COLORS, "GDFL annual driver composition", WRI_YEARS, WRI_FIRE_KEY)
    add_panel_label(ax2, "b")

    ax3 = fig1.add_subplot(gs1[1, 0])
    plot_stacked_yearly_panel_with_fire(ax3, gfd_yearly, GFD_ORDER, GFD_COLORS, "GHFD annual driver composition", GFD_YEARS, GFD_FIRE_KEY)
    add_panel_label(ax3, "c")

    ax4 = fig1.add_subplot(gs1[1, 1])
    plot_stacked_yearly_panel_with_fire(ax4, sci_yearly, SCI_ORDER, SCI_COLORS, "DGFL annual driver composition", SCI_YEARS, SCI_FIRE_KEY)
    add_panel_label(ax4, "d")

    add_bottom_legends_raw(fig1)
    plt.savefig(out_fig_raw, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig1)
    print(f"✅ 原始多分类对比图已保存至: {out_fig_raw}")

    # 6. 生成统一四分类图 (Harmonized 4 Categories AB & CD)
    print("\n" + "=" * 80)
    print("步骤 6: 生成统一四分类对比图 (Figure 4 AB & CD)...")
    print("=" * 80)
    wri_yearly_uni = aggregate_unified_yearly(wri_df, WRI_YEARS, WRI_MAP_CODES)
    gfd_yearly_uni = aggregate_unified_yearly(gfd_df, GFD_YEARS, GFD_MAP_CODES)
    sci_yearly_uni = aggregate_unified_yearly(sci_df, SCI_YEARS, SCI_MAP_CODES)

    wri_totals_uni = aggregate_unified_total(wri_df, WRI_YEARS, WRI_MAP_CODES)
    gfd_totals_uni = aggregate_unified_total(gfd_df, GFD_YEARS, GFD_MAP_CODES)
    sci_totals_uni = aggregate_unified_total(sci_df, SCI_YEARS, SCI_MAP_CODES)

    # AB 图
    fig_ab = plt.figure(figsize=(16 * CM_TO_INCH, 7 * CM_TO_INCH))
    fig_ab.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.25)
    gs_ab = gridspec.GridSpec(1, 2, figure=fig_ab, wspace=0.22)

    ax1_uni = fig_ab.add_subplot(gs_ab[0, 0])
    plot_stacked_total_unified(ax1_uni, sci_totals_uni, gfd_totals_uni, wri_totals_uni)
    add_panel_label(ax1_uni, "a")

    ax2_uni = fig_ab.add_subplot(gs_ab[0, 1])
    plot_stacked_yearly_panel_unified(ax2_uni, wri_yearly_uni, "GDFL annual driver composition", WRI_YEARS)
    add_panel_label(ax2_uni, "b")

    add_unified_legends(fig_ab)
    plt.savefig(out_fig_uni_ab, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig_ab)
    print(f"✅ 统一四分类图 AB 已保存至: {out_fig_uni_ab}")

    # CD 图
    fig_cd = plt.figure(figsize=(16 * CM_TO_INCH, 7 * CM_TO_INCH))
    fig_cd.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.25)
    gs_cd = gridspec.GridSpec(1, 2, figure=fig_cd, wspace=0.22)

    ax3_uni = fig_cd.add_subplot(gs_cd[0, 0])
    plot_stacked_yearly_panel_unified(ax3_uni, gfd_yearly_uni, "GHFD annual driver composition", GFD_YEARS)
    add_panel_label(ax3_uni, "a")

    ax4_uni = fig_cd.add_subplot(gs_cd[0, 1])
    plot_stacked_yearly_panel_unified(ax4_uni, sci_yearly_uni, "DGFL annual driver composition", SCI_YEARS)
    add_panel_label(ax4_uni, "b")

    add_unified_legends(fig_cd)
    plt.savefig(out_fig_uni_cd, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig_cd)
    print(f"✅ 统一四分类图 CD 已保存至: {out_fig_uni_cd}")

    print("\n" + "=" * 80)
    print("🎉 多数据集对比与分类归因绘图任务已全部圆满完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
