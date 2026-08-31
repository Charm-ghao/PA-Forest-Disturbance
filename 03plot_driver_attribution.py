#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Protected Area Forest Disturbance Driver Attribution & Spatiotemporal Evolution.

This script analyzes climate-related vs. anthropogenic disturbance drivers across:
1. Global spatial patterns & Hovmöller latitudinal evolution (Figure 3).
2. Continental breakdown (100% stacked bar chart).
3. Subgroup dynamics: IUCN categories, PA Size classes, and Biomes.
4. Comprehensive Mann-Kendall trend tests exported to a 4-sheet Excel workbook.
"""

import argparse
import os
import string
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

try:
    import pymannkendall as mk
except ImportError:
    print("🚨 缺少 pymannkendall 库！请在终端运行: pip install pymannkendall")
    raise

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 全局配置、色彩与渐变色工具 (Configuration & Palettes)
# ==============================================================================

def get_truncated_cmap(cmap_name: str, min_val: float = 0.05, max_val: float = 0.80, n: int = 256):
    """截取渐变色指定比例区间，避开过浅或过深颜色。"""
    cmap = plt.get_cmap(cmap_name)
    return mcolors.LinearSegmentedColormap.from_list(
        f"trunc({cmap.name},{min_val:.2f},{max_val:.2f})",
        cmap(np.linspace(min_val, max_val, n)),
    )


# 核心色彩配置
COLOR_CONFIG = {
    "CMAP_CLIMATE": get_truncated_cmap("PRGn", min_val=0.10, max_val=0.80),
    "C_CLIM_BAR": "#c27e79",
    "C_ANTHRO": "#D0D0D0",
    "C_LINE_RANGE": "#68A691",
    "C_LINE_MEAN": "#9a6200",
    "C_GLOBAL": "#333333",
}

# 趋势线样式
LW_GLOBAL_TREND = 1.4
LW_SEGMENT_TREND = 0.8
LS_SEGMENT = "--"
LS_GLOBAL = "-."
ALPHA_GLOBAL_TREND = 0.60
ALPHA_SEGMENT_TREND = 0.70

CM_TO_INCH = 1 / 2.54


# ==============================================================================
# 2. 基础环境与绘图辅助函数 (Styling & Plotting Helpers)
# ==============================================================================

def setup_matplotlib_rc():
    """配置符合学术期刊规范的全局 Matplotlib 参数。"""
    plt.rcParams.update(
        {
            "mathtext.default": "regular",
            "font.family": "Arial",
            "font.size": 5.5,
            "axes.labelsize": 6.0,
            "axes.titlesize": 6.5,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "legend.fontsize": 5.2,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
        }
    )


def scale_size_global(area: np.ndarray) -> np.ndarray:
    """根据保护区面积计算地图散点大小。"""
    return np.clip(np.sqrt(area / 100.0) * 0.02, 0.05, 8.0)


def plot_global_trend(ax: plt.Axes, x: Sequence, y: Sequence, color: str):
    """绘制全周期 (2001–2025) 显著趋势拟合线 (p < 0.05)。"""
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
    """绘制分段 (2001–2014 与 2015–2025) 显著趋势拟合线 (p < 0.05)。"""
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


def run_mk_test_np(y_array: np.ndarray) -> Tuple[str, float, float]:
    """计算单个数值数组的 Mann-Kendall 检验及 Sen's Slope。"""
    valid = ~np.isnan(y_array)
    if valid.sum() < 4:
        return "No Data", np.nan, np.nan
    res = mk.original_test(y_array[valid])
    return res.trend, res.p, res.slope


# ==============================================================================
# 3. 数据处理与分类归因 (Data Processing & Drivers Mapping)
# ==============================================================================

def clean_iucn_cat(x) -> str:
    if pd.isna(x):
        return "Unknown"
    return str(x).strip().replace(" ", "")


def classify_iucn_group(x) -> str:
    xu = str(x).upper()
    if xu in ["IA", "IB", "I", "II"]:
        return "Strict PA\n(IUCN I–II)"
    elif xu in ["III", "IV", "V", "VI"]:
        return "Multi-use PA\n(IUCN III–VI)"
    return "Unknown"


def classify_biome(x) -> str:
    valid_bios = ["Temperate", "Boreal", "Mediterranean", "Tropical/subtropical"]
    x_str = str(x).strip()
    return x_str if x_str in valid_bios else "Other"


def load_and_process_driver_data(
    csv_path: str,
    years: Sequence[int] = range(2001, 2026),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取驱动数据并计算气候驱动与人为驱动的逐年和总累计面积。"""
    df = pd.read_csv(csv_path)
    df["Continent"] = df["Continent"].replace({"Australia": "Oceania"})

    df["Total_Clim"] = 0.0
    df["Total_Anth"] = 0.0

    for y in years:
        wri_1 = pd.to_numeric(df.get(f"{y}_WRI_1", 0), errors="coerce").fillna(0.0)
        wri_2 = pd.to_numeric(df.get(f"{y}_WRI_2", 0), errors="coerce").fillna(0.0)
        wri_3 = pd.to_numeric(df.get(f"{y}_WRI_3", 0), errors="coerce").fillna(0.0)
        wri_4 = pd.to_numeric(df.get(f"{y}_WRI_4", 0), errors="coerce").fillna(0.0)
        wri_5 = pd.to_numeric(df.get(f"{y}_WRI_5", 0), errors="coerce").fillna(0.0)
        wri_6 = pd.to_numeric(df.get(f"{y}_WRI_6", 0), errors="coerce").fillna(0.0)
        wri_7 = pd.to_numeric(df.get(f"{y}_WRI_7", 0), errors="coerce").fillna(0.0)

        # 气候驱动 (WRI 5 + 7) 与 人为驱动 (WRI 1 + 2 + 3 + 4 + 6)
        clim_y = wri_5 + wri_7
        anth_y = wri_1 + wri_2 + wri_3 + wri_4 + wri_6

        df[f"{y}_Clim"] = clim_y
        df[f"{y}_Anth"] = anth_y
        df[f"{y}_Attributed"] = clim_y + anth_y

        df["Total_Clim"] += clim_y
        df["Total_Anth"] += anth_y

    df["Total_Attributed"] = df["Total_Clim"] + df["Total_Anth"]

    df_zero = df[df["Total_Attributed"] <= 0].copy().sort_values(by="GIS_AREA", ascending=False)
    df_valid = df[df["Total_Attributed"] > 0].copy()
    df_valid["Climate_Share"] = (df_valid["Total_Clim"] / df_valid["Total_Attributed"]) * 100

    # 衍生分组
    df_valid["Size_Class"] = np.where(df_valid["GIS_AREA"] < 1000, "SPA (<1000 ha)", "LPA (≥1000 ha)")
    df_valid["IUCN_clean"] = df_valid.get(
        "IUCN_CAT", pd.Series(["Unknown"] * len(df_valid), index=df_valid.index)
    ).apply(clean_iucn_cat)
    df_valid["IUCN_Group"] = df_valid["IUCN_clean"].apply(classify_iucn_group)
    df_valid["Biome_Group"] = df_valid.get(
        "BIO_GRP", pd.Series(["Other"] * len(df_valid), index=df_valid.index)
    ).apply(classify_biome)

    return df, df_valid, df_zero


def compute_hovmoller_data(
    df_valid: pd.DataFrame,
    years: Sequence[int],
    lat_bin_size: int = 3,
    lat_min: int = -60,
    lat_max: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """生成 Hovmöller 纬度带网格数据及 Panel d 统计指标。"""
    lat_bins = np.arange(lat_min, lat_max + lat_bin_size, lat_bin_size)
    if lat_bins[-1] < lat_max:
        lat_bins = np.append(lat_bins, lat_max)

    df_valid_local = df_valid.copy()
    df_valid_local["Lat_Bin"] = pd.cut(df_valid_local["Cent_Lat"], bins=lat_bins, include_lowest=True)
    lat_categories = df_valid_local["Lat_Bin"].cat.categories
    n_lat_bins = len(lat_categories)

    hov_data = np.full((n_lat_bins, len(years)), np.nan)

    for i, y in enumerate(years):
        agg = (
            df_valid_local.groupby("Lat_Bin", observed=False)[[f"{y}_Clim", f"{y}_Attributed"]]
            .sum()
            .reindex(lat_categories)
        )
        attributed = agg[f"{y}_Attributed"].to_numpy(dtype=float)
        clim = agg[f"{y}_Clim"].to_numpy(dtype=float)
        hov_data[:, i] = np.where(attributed > 0, clim / attributed * 100, np.nan)

    # Panel d 所需的两条统计线
    range_stat = np.sum(hov_data > 50, axis=0) / hov_data.shape[0] * 100
    mean_stat = np.nanmean(hov_data, axis=0)

    return hov_data, lat_bins, range_stat, mean_stat


def compute_group_driver_share(data: pd.DataFrame, group_col: str, group_order: List[str]) -> pd.DataFrame:
    """计算各子分组的累计气候与人为扰动面积及占比。"""
    rows = []
    for group in group_order:
        sub = data[data[group_col] == group].copy()
        clim = sub["Total_Clim"].sum()
        anth = sub["Total_Anth"].sum()
        attributed = clim + anth
        rows.append(
            {
                group_col: group,
                "Total_Clim": clim,
                "Total_Anth": anth,
                "Total_Attributed": attributed,
                "Clim_Share": clim / attributed * 100 if attributed > 0 else np.nan,
                "Anth_Share": anth / attributed * 100 if attributed > 0 else np.nan,
                "N_PA": len(sub),
            }
        )
    return pd.DataFrame(rows)


def compute_group_driver_timeseries(
    data: pd.DataFrame,
    group_col: str,
    group_order: List[str],
    years: Sequence[int],
) -> pd.DataFrame:
    """计算各子分组的逐年时序面板数据。"""
    rows = []
    for y in years:
        for group in group_order:
            sub = data[data[group_col] == group].copy()
            clim = sub[f"{y}_Clim"].sum()
            anth = sub[f"{y}_Anth"].sum()
            attributed = clim + anth
            rows.append(
                {
                    "Year": y,
                    group_col: group,
                    "Clim_Area": clim,
                    "Anth_Area": anth,
                    "Attributed_Area": attributed,
                    "Clim_Share": clim / attributed * 100 if attributed > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows)


# ==============================================================================
# 4. 图表生成逻辑 (Main Figure 3 & Supplementary Figures)
# ==============================================================================

def plot_figure_3_main(
    df_valid: pd.DataFrame,
    df_zero: pd.DataFrame,
    years: Sequence[int],
    hov_data: np.ndarray,
    lat_bins: np.ndarray,
    range_stat: np.ndarray,
    mean_stat: np.ndarray,
    out_path: str,
):
    """绘制 Figure 3: 全球地图(a)、Hovmöller纬度演变(b)、大洲堆叠柱状图(c)及纬度统计时序(d)。"""
    fig = plt.figure(figsize=(16.0 * CM_TO_INCH, 10 * CM_TO_INCH))

    gs_top = fig.add_gridspec(
        1, 2, left=0.06, right=0.96, bottom=0.55, top=0.96, wspace=0.15, width_ratios=[2.4, 1.0]
    )
    gs_bot = fig.add_gridspec(
        1, 3, left=0.06, right=0.96, bottom=0.10, top=0.48, wspace=0.30, width_ratios=[1.2, 1.2, 1.0]
    )

    # --- Panel a: 全球地图 ---
    land_110m = cfeature.NaturalEarthFeature("physical", "land", "110m", edgecolor="none", facecolor="#F5F5F5", alpha=1.0)
    coast_110m = cfeature.NaturalEarthFeature("physical", "coastline", "110m", edgecolor="#AAAAAA", facecolor="none", linewidth=0.25)
    borders_110m = cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "110m", edgecolor="#CCCCCC", facecolor="none", linewidth=0.25)

    ax_map = fig.add_subplot(gs_top[0, 0], projection=ccrs.PlateCarree())
    ax_map.add_feature(land_110m, zorder=0)
    ax_map.add_feature(borders_110m, zorder=1)
    ax_map.add_feature(coast_110m, zorder=1)
    ax_map.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    ax_map.spines["geo"].set_linewidth(0.3)

    gl = ax_map.gridlines(draw_labels=False, linewidth=0.5, color="gray", alpha=0.2, linestyle="--")
    gl.xlines = False
    gl.ylocator = mticker.FixedLocator([-60, -30, 0, 30, 60])

    ax_map.set_yticks([-60, -30, 0, 30, 60], crs=ccrs.PlateCarree())
    ax_map.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"])
    ax_map.tick_params(
        axis="y",
        left=True,
        right=False,
        direction="in",
        length=2.0,
        width=0.5,
        labelsize=5.2,
        labelcolor="#333333",
        pad=2,
    )
    ax_map.tick_params(axis="x", bottom=False, labelbottom=False)

    df_valid_plot = df_valid.sort_values(by="Climate_Share", ascending=True).copy()
    sizes_zero = scale_size_global(df_zero["GIS_AREA"].values)
    ax_map.scatter(
        df_zero["Cent_Lon"],
        df_zero["Cent_Lat"],
        s=sizes_zero,
        c="#EAEAEA",
        alpha=0.35,
        edgecolors="none",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )

    sizes_valid = scale_size_global(df_valid_plot["GIS_AREA"].values)
    sc = ax_map.scatter(
        df_valid_plot["Cent_Lon"],
        df_valid_plot["Cent_Lat"],
        c=df_valid_plot["Climate_Share"],
        cmap=COLOR_CONFIG["CMAP_CLIMATE"],
        vmin=0,
        vmax=100,
        s=sizes_valid,
        alpha=0.7,
        edgecolors="none",
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax_map.text(-0.10, 0.98, "a", transform=ax_map.transAxes, fontsize=10.0, va="bottom", ha="right")
    ax_map.set_aspect("auto")

    # --- Panel b: Hovmöller 纬度演变 ---
    ax_hov = fig.add_subplot(gs_top[0, 1])
    years_arr = np.asarray(years)
    years_edges = np.append(years_arr, years_arr[-1] + 1)
    X, Y = np.meshgrid(years_edges, lat_bins)

    mesh = ax_hov.pcolormesh(
        X, Y, hov_data, cmap=COLOR_CONFIG["CMAP_CLIMATE"], vmin=0, vmax=100, shading="flat"
    )
    ax_hov.set_yticks([-60, -30, 0, 30, 60])
    ax_hov.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"])
    ax_hov.set_xticks(np.arange(2005, 2026, 5))
    ax_hov.text(-0.08, 0.98, "b", transform=ax_hov.transAxes, fontsize=10.0, va="bottom", ha="right")

    # --- Panel c: 大洲 100% 堆叠条形图 ---
    ax_bar = fig.add_subplot(gs_bot[0, 0])
    cont_stats = df_valid.groupby("Continent")[["Total_Clim", "Total_Anth", "Total_Attributed"]].sum()
    global_stats = df_valid[["Total_Clim", "Total_Anth", "Total_Attributed"]].sum()
    global_stats.name = "Global"
    cont_stats = pd.concat([cont_stats, global_stats.to_frame().T])
    cont_stats["Clim_Share"] = cont_stats["Total_Clim"] / cont_stats["Total_Attributed"] * 100
    cont_stats["Anth_Share"] = cont_stats["Total_Anth"] / cont_stats["Total_Attributed"] * 100
    cont_stats_sorted = cont_stats.drop("Global").sort_values("Clim_Share", ascending=True)
    cont_stats_sorted = pd.concat([cont_stats_sorted, cont_stats.loc[["Global"]]])

    y_pos = np.arange(len(cont_stats_sorted))
    ax_bar.barh(y_pos, cont_stats_sorted["Clim_Share"], color=COLOR_CONFIG["C_CLIM_BAR"], height=0.6)
    ax_bar.barh(
        y_pos,
        cont_stats_sorted["Anth_Share"],
        left=cont_stats_sorted["Clim_Share"],
        color=COLOR_CONFIG["C_ANTHRO"],
        height=0.6,
    )

    for i, clim_val in enumerate(cont_stats_sorted["Clim_Share"]):
        if clim_val > 5:
            ax_bar.text(clim_val / 2, i, f"{clim_val:.0f}%", va="center", ha="center", fontsize=5.2, color="white")

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(list(cont_stats_sorted.index), fontsize=5.2)
    ax_bar.get_yticklabels()[-1].set_fontweight("bold")
    ax_bar.set_xlabel("Share of disturbed area (%)", fontsize=5.5)
    ax_bar.set_xlim(0, 100)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.tick_params(axis="x", labelsize=5.2)
    ax_bar.tick_params(axis="y", length=0, labelsize=5.2)
    ax_bar.text(-0.24, 0.98, "c", transform=ax_bar.transAxes, fontsize=10.0, va="bottom", ha="right")

    # --- Panel d: 纬度统计时序 ---
    ax_ts = fig.add_subplot(gs_bot[0, 1])
    c_line_range = COLOR_CONFIG["C_LINE_RANGE"]
    c_line_mean = COLOR_CONFIG["C_LINE_MEAN"]

    ax_ts.plot(years_arr, range_stat, color=c_line_range, linewidth=1.5, linestyle="-", label="Latitudinal range (>50% bins)")
    ax_ts.plot(years_arr, mean_stat, color=c_line_mean, linewidth=1.5, linestyle="-", label="Latitudinal mean")

    plot_segment_trend(ax_ts, years_arr, range_stat, c_line_range)
    plot_global_trend(ax_ts, years_arr, range_stat, c_line_range)

    plot_segment_trend(ax_ts, years_arr, mean_stat, c_line_mean)
    plot_global_trend(ax_ts, years_arr, mean_stat, c_line_mean)

    ax_ts.axhline(y=50, color="gray", linestyle="--", linewidth=0.5, alpha=0.6)
    ax_ts.axvline(x=2015, color="gray", linestyle="--", linewidth=0.5, alpha=0.6, zorder=1)
    ax_ts.set_ylim(25, 65)
    ax_ts.set_ylabel("Proportion (%)", fontsize=5.5)
    ax_ts.set_xticks(np.arange(2005, 2026, 5))
    ax_ts.tick_params(axis="x", labelsize=5.2)
    ax_ts.tick_params(axis="y", labelsize=5.2)
    ax_ts.spines["top"].set_visible(False)
    ax_ts.spines["right"].set_visible(False)
    ax_ts.text(-0.12, 0.98, "d", transform=ax_ts.transAxes, fontsize=10.0, va="bottom", ha="right")

    # --- 图例与 Colorbar 布局 (右下专属列) ---
    ax_leg = fig.add_subplot(gs_bot[0, 2])
    ax_leg.axis("off")

    cax = inset_axes(
        ax_leg,
        width="100%",
        height="100%",
        loc="upper left",
        bbox_to_anchor=(-0.21, 0.90, 0.70, 0.04),
        bbox_transform=ax_leg.transAxes,
    )
    cbar_shared = plt.colorbar(mesh, cax=cax, orientation="horizontal")
    cbar_shared.set_ticks([0, 25, 50, 75, 100])
    cbar_shared.ax.set_title("Panel a and b:", loc="left", fontweight="bold", fontsize=6.5, pad=4)
    cbar_shared.set_label("Share of climate-related disturbance (%)", fontsize=6.0, labelpad=3, loc="left")
    cbar_shared.ax.tick_params(
        top=True, bottom=True, color="white", labelcolor="#333333", labelsize=5.2, length=2, width=0.5, direction="in"
    )

    legend_drivers = [
        Rectangle((0, 0), 1, 1, facecolor=COLOR_CONFIG["C_CLIM_BAR"], label="Climate-related"),
        Rectangle((0, 0), 1, 1, facecolor=COLOR_CONFIG["C_ANTHRO"], label="Anthropogenic"),
    ]
    legend_trends = [
        Line2D([0], [0], color=c_line_range, lw=1.5, label="Proportion of latitudinal bins\nwith >50% climate-related share"),
        Line2D([0], [0], color=c_line_mean, lw=1.5, label="Mean climate-related share\nacross all latitudinal bins"),
        Line2D([0], [0], color="#333333", lw=LW_GLOBAL_TREND, linestyle=LS_GLOBAL, label="Long-term trend (2001–2025, p < 0.05)"),
        Line2D([0], [0], color="#333333", lw=LW_SEGMENT_TREND, linestyle=LS_SEGMENT, label="Piecewise trend (p < 0.05)"),
    ]

    leg1 = ax_leg.legend(
        handles=legend_drivers,
        loc="upper left",
        bbox_to_anchor=(-0.25, 0.70),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.8,
        title="Panel c:",
        title_fontproperties={"weight": "bold", "size": 6.5},
        alignment="left",
    )
    ax_leg.add_artist(leg1)

    ax_leg.legend(
        handles=legend_trends,
        loc="upper left",
        bbox_to_anchor=(-0.25, 0.50),
        ncol=1,
        frameon=False,
        fontsize=6.0,
        labelspacing=0.8,
        title="Panel d:",
        title_fontproperties={"weight": "bold", "size": 6.5},
        alignment="left",
    )

    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Figure 3 主图已保存至: {out_path}")


def plot_subgroup_figure(
    stats_df: pd.DataFrame,
    ts_df: pd.DataFrame,
    group_col: str,
    group_order: List[str],
    group_colors: Dict[str, str],
    years: Sequence[int],
    out_path: str,
    fig_height_cm: float = 4.8,
):
    """绘制分组三联图: a 累计条形图; b 气候驱动面积时序 (Mha); c 人为驱动面积时序 (Mha)。"""
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.0 * CM_TO_INCH, fig_height_cm * CM_TO_INCH),
        gridspec_kw={"wspace": 0.35, "left": 0.08, "right": 0.98, "bottom": 0.20, "top": 0.88},
    )

    # 列 1 (a): 累计占比条形图
    y_pos = np.arange(len(stats_df))
    axes[0].barh(y_pos, stats_df["Clim_Share"], color=COLOR_CONFIG["C_CLIM_BAR"], height=0.55)
    axes[0].barh(
        y_pos,
        stats_df["Anth_Share"],
        left=stats_df["Clim_Share"],
        color=COLOR_CONFIG["C_ANTHRO"],
        height=0.55,
    )
    for i, row in stats_df.iterrows():
        clim_val = row["Clim_Share"]
        if pd.notna(clim_val) and clim_val > 5:
            axes[0].text(clim_val / 2, i, f"{clim_val:.0f}%", va="center", ha="center", fontsize=5.2, color="white")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(stats_df[group_col].tolist(), fontsize=5.2)
    axes[0].set_xlim(0, 112)
    axes[0].set_xlabel("Share of disturbed area (%)", fontsize=5.5)
    axes[0].tick_params(axis="x", labelsize=5.2, length=2, width=0.5, direction="in")
    axes[0].tick_params(axis="y", length=0, labelsize=5.2)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].spines["left"].set_visible(False)
    axes[0].spines["bottom"].set_linewidth(0.5)
    axes[0].text(-0.12, 1.00, "a", transform=axes[0].transAxes, fontsize=10.0, va="bottom", ha="right")

    # 列 2 (b) & 列 3 (c): 面积时序 (Mha)
    panels_cfg = [
        (axes[1], "Clim_Area", "Climate-related disturbance", "b"),
        (axes[2], "Anth_Area", "Anthropogenic disturbance", "c"),
    ]
    years_arr = np.asarray(years)

    for ax, area_col, title_str, panel_tag in panels_cfg:
        for group in group_order:
            sub = ts_df[ts_df[group_col] == group].copy()
            color = group_colors.get(group, "#333333")
            val_mha = sub[area_col].values / 1e6

            ax.plot(sub["Year"].values, val_mha, color=color, linewidth=1.2, label=group, zorder=3)
            plot_segment_trend(ax, sub["Year"].values, val_mha, color)
            plot_global_trend(ax, sub["Year"].values, val_mha, color)

        ax.axvline(x=2015, color="gray", linestyle="--", linewidth=0.5, alpha=0.6)
        ax.set_xlim(years_arr[0], years_arr[-1])
        ax.set_xticks(np.arange(2005, 2026, 5))
        ax.set_xlabel("Year", fontsize=5.5)
        ax.set_ylabel("Disturbance area (Mha)", fontsize=5.5)
        ax.set_title(title_str, fontsize=6.0, pad=4)
        ax.tick_params(axis="both", labelsize=5.2, length=2, width=0.5, direction="in")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.5)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.legend(frameon=False, fontsize=5.0, loc="upper left", handlelength=1.4, labelspacing=0.3)
        ax.text(-0.15, 1.02, panel_tag, transform=ax.transAxes, fontsize=10.0, va="bottom", ha="right")

    # 底部公共图例
    legend_handles_group = [
        Rectangle((0, 0), 1, 1, facecolor=COLOR_CONFIG["C_CLIM_BAR"], label="Climate-related"),
        Rectangle((0, 0), 1, 1, facecolor=COLOR_CONFIG["C_ANTHRO"], label="Anthropogenic"),
        Line2D([0], [0], color="#333333", lw=LW_GLOBAL_TREND, linestyle=LS_GLOBAL, label="Long-term trend (2001–2025, p < 0.05)"),
        Line2D([0], [0], color="#333333", lw=LW_SEGMENT_TREND, linestyle=LS_SEGMENT, label="Piecewise trend (p < 0.05)"),
    ]
    fig.legend(
        handles=legend_handles_group,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=4,
        frameon=False,
        fontsize=5.5,
        handlelength=2.5,
        columnspacing=1.0,
    )

    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ 附图已保存至: {out_path}")


# ==============================================================================
# 5. Mann-Kendall 趋势检验与 Excel 导出 (Trend Tests & Excel Export)
# ==============================================================================

def calc_group_trends_df(
    ts_df: pd.DataFrame,
    group_col: str,
    group_order: List[str],
    years: Sequence[int],
) -> pd.DataFrame:
    """计算子分组各项指标的 2001-2025, 2001-2014, 2015-2025 MK趋势检验结果。"""
    metrics = {
        "Clim_Area": "Climate-related Area (ha)",
        "Anth_Area": "Anthropogenic Area (ha)",
        "Clim_Share": "Climate-related Share (%)",
    }
    results = []

    for group in group_order:
        sub = ts_df[ts_df[group_col] == group].sort_values("Year")
        for metric_col, metric_name in metrics.items():
            y_all = sub[metric_col].values
            y_p1 = sub[sub["Year"] <= 2014][metric_col].values
            y_p2 = sub[sub["Year"] >= 2015][metric_col].values

            trend_all, pval_all, slope_all = run_mk_test_np(y_all)
            trend_p1, pval_p1, slope_p1 = run_mk_test_np(y_p1)
            trend_p2, pval_p2, slope_p2 = run_mk_test_np(y_p2)

            results.append(
                {
                    "Category": group.replace("\n", " "),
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

    df_res = pd.DataFrame(results)
    for col in ["P-value (2001-2025)", "P-value (2001-2014)", "P-value (2015-2025)"]:
        df_res[col] = df_res[col].apply(
            lambda x: "<0.001" if isinstance(x, (int, float)) and x < 0.001 else (f"{x:.3f}" if pd.notnull(x) else "NaN")
        )
    for col in ["Sen Slope (2001-2025)", "Sen Slope (2001-2014)", "Sen Slope (2015-2025)"]:
        df_res[col] = df_res[col].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "NaN")

    return df_res


def export_all_trends_to_excel(
    years: Sequence[int],
    range_stat: np.ndarray,
    mean_stat: np.ndarray,
    iucn_ts: pd.DataFrame,
    iucn_order: List[str],
    size_ts: pd.DataFrame,
    size_order: List[str],
    biome_ts: pd.DataFrame,
    biome_order: List[str],
    lat_bin_size: int,
    out_excel_path: str,
):
    """汇总 4 张图对应的全部 MK 趋势检验并导出到 4 个 Sheet 的 Excel。"""
    years_arr = np.asarray(years)
    mask_p1 = years_arr <= 2014
    mask_p2 = years_arr >= 2015

    # 1. Fig 3d (原 Fig 4d) 纬度统计线
    metrics_d = {
        "Latitudinal range (>50% bins)": range_stat,
        "Latitudinal mean": mean_stat,
    }
    results_fig3d = []
    for metric_name, y_data in metrics_d.items():
        trend_all, pval_all, slope_all = run_mk_test_np(y_data)
        trend_p1, pval_p1, slope_p1 = run_mk_test_np(y_data[mask_p1])
        trend_p2, pval_p2, slope_p2 = run_mk_test_np(y_data[mask_p2])

        results_fig3d.append(
            {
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

    df_fig3d_trends = pd.DataFrame(results_fig3d)
    for col in ["P-value (2001-2025)", "P-value (2001-2014)", "P-value (2015-2025)"]:
        df_fig3d_trends[col] = df_fig3d_trends[col].apply(
            lambda x: "<0.001" if isinstance(x, (int, float)) and x < 0.001 else (f"{x:.3f}" if pd.notnull(x) else "NaN")
        )
    for col in ["Sen Slope (2001-2025)", "Sen Slope (2001-2014)", "Sen Slope (2015-2025)"]:
        df_fig3d_trends[col] = df_fig3d_trends[col].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "NaN")

    # 2. 子分组趋势表
    df_iucn_trends = calc_group_trends_df(iucn_ts, "IUCN_Group", iucn_order, years)
    df_size_trends = calc_group_trends_df(size_ts, "Size_Class", size_order, years)
    df_biome_trends = calc_group_trends_df(biome_ts, "Biome_Group", biome_order, years)

    sheet1_name = f"Fig3d_Lat_{lat_bin_size}bin"

    with pd.ExcelWriter(out_excel_path, engine="openpyxl") as writer:
        df_fig3d_trends.to_excel(writer, sheet_name=sheet1_name, index=False)
        df_iucn_trends.to_excel(writer, sheet_name="IUCN_Group_Trends", index=False)
        df_size_trends.to_excel(writer, sheet_name="Size_Class_Trends", index=False)
        df_biome_trends.to_excel(writer, sheet_name="Biome_Group_Trends", index=False)

        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            for col_cells in worksheet.columns:
                length = max(len(str(cell.value)) for cell in col_cells)
                worksheet.column_dimensions[col_cells[0].column_letter].width = length + 3

    print(f"✓ 4 张图的 MK 趋势检验已导出至 Excel: {out_excel_path}")


# ==============================================================================
# 6. 主程序入口 (CLI Main)
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Protected Area Disturbance Driver Attribution Analysis")
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="data/Stats_WRI_BIO.csv",
        help="Path to the input WRI driver statistics CSV file",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="results",
        help="Directory to save output figures and tables",
    )
    parser.add_argument(
        "--lat-bin-size",
        "-b",
        type=int,
        default=3,
        help="Latitude bin resolution in degrees for Hovmoller plot (e.g. 1, 3, 5)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_matplotlib_rc()

    os.makedirs(args.output_dir, exist_ok=True)
    out_fig_main = os.path.join(args.output_dir, f"Figure3_Climate_Disturbance_WRI_{args.lat_bin_size}bin.png")
    out_fig_iucn = os.path.join(args.output_dir, "Supplementary_Figure_Driver_IUCN.png")
    out_fig_size = os.path.join(args.output_dir, "Supplementary_Figure_Driver_SizeClass.png")
    out_fig_biome = os.path.join(args.output_dir, "Supplementary_Figure_Driver_Biome.png")
    out_excel_trends = os.path.join(args.output_dir, "Supplementary_Table_Driver_MK_Trends.xlsx")

    years = np.arange(2001, 2026)

    print("=" * 80)
    print("步骤 1: 读取驱动因素数据并执行归因计算...")
    print("=" * 80)
    df, df_valid, df_zero = load_and_process_driver_data(args.input, years)
    print(f">> 纳入分析的有效归因保护区数量: {len(df_valid):,}")

    print("\n" + "=" * 80)
    print("步骤 2: 计算 Hovmöller 矩阵与纬度统计指标...")
    print("=" * 80)
    hov_data, lat_bins, range_stat, mean_stat = compute_hovmoller_data(
        df_valid, years, lat_bin_size=args.lat_bin_size
    )

    print("\n" + "=" * 80)
    print("步骤 3: 绘制 Figure 3 主图 (地图 + Hovmöller + 大洲堆叠 + 纬度时序)...")
    print("=" * 80)
    plot_figure_3_main(
        df_valid, df_zero, years, hov_data, lat_bins, range_stat, mean_stat, out_fig_main
    )

    print("\n" + "=" * 80)
    print("步骤 4: 绘制 IUCN、Size Class 和 Biome 附图...")
    print("=" * 80)
    # 1. IUCN
    iucn_order = ["Strict PA\n(IUCN I–II)", "Multi-use PA\n(IUCN III–VI)"]
    iucn_valid = df_valid[df_valid["IUCN_Group"].isin(iucn_order)].copy()
    iucn_stats = compute_group_driver_share(iucn_valid, "IUCN_Group", iucn_order)
    iucn_ts = compute_group_driver_timeseries(iucn_valid, "IUCN_Group", iucn_order, years)
    iucn_colors = {
        "Strict PA\n(IUCN I–II)": "#E6550D",
        "Multi-use PA\n(IUCN III–VI)": "#1F78B4",
    }
    plot_subgroup_figure(iucn_stats, iucn_ts, "IUCN_Group", iucn_order, iucn_colors, years, out_fig_iucn, fig_height_cm=4.8)

    # 2. Size Class
    size_order = ["LPA (≥1000 ha)", "SPA (<1000 ha)"]
    size_stats = compute_group_driver_share(df_valid, "Size_Class", size_order)
    size_ts = compute_group_driver_timeseries(df_valid, "Size_Class", size_order, years)
    size_colors = {"LPA (≥1000 ha)": "#E6550D", "SPA (<1000 ha)": "#1F78B4"}
    plot_subgroup_figure(size_stats, size_ts, "Size_Class", size_order, size_colors, years, out_fig_size, fig_height_cm=4.8)

    # 3. Biome
    biome_order = ["Temperate", "Boreal", "Mediterranean", "Tropical/subtropical", "Other"]
    biome_stats = compute_group_driver_share(df_valid, "Biome_Group", biome_order)
    biome_ts = compute_group_driver_timeseries(df_valid, "Biome_Group", biome_order, years)
    biome_colors = {
        "Temperate": "#2CA02C",
        "Boreal": "#1F77B4",
        "Mediterranean": "#FF7F0E",
        "Tropical/subtropical": "#D62728",
        "Other": "#7F7F7F",
    }
    plot_subgroup_figure(biome_stats, biome_ts, "Biome_Group", biome_order, biome_colors, years, out_fig_biome, fig_height_cm=5.0)

    print("\n" + "=" * 80)
    print("步骤 5: 执行全周期与分段 MK 趋势检验并导出 Excel...")
    print("=" * 80)
    export_all_trends_to_excel(
        years,
        range_stat,
        mean_stat,
        iucn_ts,
        iucn_order,
        size_ts,
        size_order,
        biome_ts,
        biome_order,
        args.lat_bin_size,
        out_excel_trends,
    )

    print("\n" + "=" * 80)
    print("🎉 驱动归因分析与全套绘图任务已圆满完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
