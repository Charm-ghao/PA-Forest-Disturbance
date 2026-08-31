#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Global Protected Area Forest Disturbance Visualization and Analysis.

This script processes global forest loss and disturbance patch metrics in
Protected Areas (PAs) from 2001 to 2025.
"""

import argparse
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 全局配置与色彩常量 (Configuration & Palettes)
# ==============================================================================

DEFAULT_CONTINENT_ORDER = [
    "Africa",
    "South America",
    "Asia",
    "Oceania",
    "North America",
    "Europe",
]

# 地图渐变色
CMAP_RATE = "OrRd"       # 扰动率 (Oranges-Reds)
CMAP_PATCH = "Blues"     # 面积加权斑块面积 (Blues)
CMAP_MAX = "Purples"     # 最大斑块面积 (Purples)
CMAP_COUNT = "PuBuGn"    # 斑块数量 (Purple-Blue-Green)

# 统计图表填充色
COLOR_FILL_RATE = "#F08080"   # 柔和灰红
COLOR_FILL_PATCH = "#4292C6"  # 晴空蓝
COLOR_FILL_MAX = "#8DA0CB"    # 灰蓝
COLOR_FILL_COUNT = "#31A354"  # 森林绿

# 哑铃图专用色
COLOR_SHARE_AREA_BASE = "#A6A6A6"   # 基准灰
COLOR_SHARE_AREA_DIST = "#D95F02"   # 陶土砖红 (扰动面积)
COLOR_SHARE_COUNT_DIST = "#377EB8"  # 经典钢蓝 (扰动保护区数量)

CM_TO_INCH = 1 / 2.54


# ==============================================================================
# 2. 基础绘图环境与工具函数 (Styling & Plotting Helpers)
# ==============================================================================

def setup_matplotlib_rc():
    """配置符合学术期刊规范的全局 Matplotlib 参数。"""
    plt.rcParams["mathtext.default"] = "regular"
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 5.5
    plt.rcParams["axes.labelsize"] = 6.0
    plt.rcParams["axes.titlesize"] = 6.0
    plt.rcParams["xtick.labelsize"] = 5.2
    plt.rcParams["ytick.labelsize"] = 5.2
    plt.rcParams["legend.fontsize"] = 5.2
    plt.rcParams["figure.titlesize"] = 6.5
    plt.rcParams["xtick.major.size"] = 2
    plt.rcParams["ytick.major.size"] = 2
    plt.rcParams["xtick.direction"] = "out"
    plt.rcParams["ytick.direction"] = "out"


def scale_point_size(area: np.ndarray) -> np.ndarray:
    """根据保护区面积计算地图散点大小。"""
    return np.clip(np.sqrt(area / 100.0) * 0.02, 0.02, 5.0)


def log_axis_formatter(x: float, pos: int) -> str:
    """对数坐标轴自定义刻度文本格式化工具。"""
    if x < 0.01:
        return "0"
    if x < 1.0:
        return f"{x:.2f}"
    if x < 10.0:
        return f"{x:.1f}"
    return f"{int(x)}"


def get_map_features():
    """获取地图图层要素（陆地、海岸线、国界）。"""
    land = cfeature.NaturalEarthFeature(
        "physical", "land", "110m", edgecolor="none", facecolor="#FFFFFF", alpha=1.0
    )
    coast = cfeature.NaturalEarthFeature(
        "physical", "coastline", "110m", edgecolor="#666666", facecolor="none", linewidth=0.25
    )
    borders = cfeature.NaturalEarthFeature(
        "cultural", "admin_0_boundary_lines_land", "110m", edgecolor="#AAAAAA", facecolor="none", linewidth=0.25
    )
    return land, coast, borders


def draw_horizontal_stat_lines(
    ax: plt.Axes,
    data_list: Sequence[np.ndarray],
    positions: Sequence[float],
    fill_color: str,
    stat_type: str = "mean",
    edge_color: str = "#666666",
    fmt_str: str = "{:.2f}",
    text_fontsize: float = 4.8,
):
    """绘制 5%-95% 须线及中心统计值点（均值或中位数）。"""
    for i, vals in enumerate(data_list):
        arr = np.asarray(vals, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            continue

        p5 = np.nanpercentile(arr, 5)
        p95 = np.nanpercentile(arr, 95)
        val_stat = np.nanmean(arr) if stat_type == "mean" else np.nanmedian(arr)

        # 1. 绘制 5%~95% 范围横线
        ax.hlines(y=positions[i], xmin=p5, xmax=p95, color=edge_color, linewidth=0.8, zorder=1)

        # 2. 绘制统计值标记 (均值用竖线 '|'，中位数用菱形 'D')
        if stat_type == "mean":
            ax.plot(val_stat, positions[i], marker="|", markersize=6, markeredgewidth=1.8, color=fill_color, zorder=5)
        else:
            ax.plot(val_stat, positions[i], marker="D", markersize=3.5, color=fill_color, markeredgecolor=fill_color, zorder=5)

        # 3. 标注数值
        ax.annotate(
            fmt_str.format(val_stat),
            xy=(val_stat, positions[i]),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=text_fontsize,
            color="#333333",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=0.3),
            zorder=6,
        )


def render_map_axis(
    ax: plt.Axes,
    fig: plt.Figure,
    df_zero: pd.DataFrame,
    df_active: pd.DataFrame,
    value_col: str,
    title: str,
    cmap: str,
    vmax_percentile: float = 96.0,
    cbar_format: Optional[FuncFormatter] = None,
):
    """绘制标准化的全球空间散点分布地图及嵌入式色标。"""
    land, coast, borders = get_map_features()
    ax.set_title(title, fontsize=6.0, pad=4, color="#333333", loc="center")
    ax.add_feature(land, zorder=0)
    ax.add_feature(coast, zorder=0)
    ax.add_feature(borders, zorder=0)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    ax.spines["geo"].set_linewidth(0.0)

    # 绘制无扰动或背景点
    sizes_zero = scale_point_size(df_zero["GIS_AREA"].values)
    ax.scatter(
        df_zero["Cent_Lon"],
        df_zero["Cent_Lat"],
        s=sizes_zero,
        c="#EAEAEA",
        alpha=0.3,
        edgecolors="none",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    # 绘制有扰动点
    df_sorted = df_active.sort_values(by=value_col, ascending=True)
    sizes_active = scale_point_size(df_sorted["GIS_AREA"].values)
    vmax = np.percentile(df_sorted[value_col], vmax_percentile)

    sc = ax.scatter(
        df_sorted["Cent_Lon"],
        df_sorted["Cent_Lat"],
        s=sizes_active,
        c=df_sorted[value_col],
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        alpha=0.75,
        edgecolors="none",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )

    # 添加左下角嵌入色标
    ax_cbar = inset_axes(
        ax,
        width="15%",
        height="5%",
        loc="lower left",
        bbox_to_anchor=(0.05, 0.2, 1, 1),
        bbox_transform=ax.transAxes,
    )
    cb = fig.colorbar(sc, cax=ax_cbar, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.5, length=2, pad=2, width=0.5)
    cb.outline.set_linewidth(0.0)
    if cbar_format is not None:
        cb.ax.xaxis.set_major_formatter(cbar_format)


# ==============================================================================
# 3. 数据处理与汇总计算 (Data Processing)
# ==============================================================================

def load_and_preprocess_data(csv_path: str, years: int = 25) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取保护区数据并清洗、计算年均扰动率及子集。"""
    df = pd.read_csv(csv_path)
    df["Continent"] = df["Continent"].replace({"Australia": "Oceania"})

    numeric_cols = [
        "Cent_Lon",
        "Cent_Lat",
        "GIS_AREA",
        "ForestArea_ha",
        "TotalLossArea_2001_2025",
        "PatchMean_ha_2001_2025",
        "PatchAWMean_ha_2001_2025",
        "PatchMax_ha_2001_2025",
        "PatchCount_2001_2025",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df = df.dropna(subset=["Cent_Lon", "Cent_Lat"])

    # 计算扰动率 (% yr^-1)
    df["Disturbance_Rate"] = np.where(
        df["ForestArea_ha"] > 0,
        ((df["TotalLossArea_2001_2025"] / df["ForestArea_ha"]) / years) * 100,
        0.0,
    )
    df.loc[df["Disturbance_Rate"] > 100, "Disturbance_Rate"] = 100.0

    valid_continents = set(DEFAULT_CONTINENT_ORDER)
    df["Continent_Group"] = df["Continent"].fillna("Unknown")
    df.loc[~df["Continent_Group"].isin(valid_continents), "Continent_Group"] = "Other"

    # 分离活跃保护区与无扰动背景保护区
    df_active = df[(df["TotalLossArea_2001_2025"] > 0) & (df["PatchAWMean_ha_2001_2025"] > 0)].copy()
    df_zero = df[(df["TotalLossArea_2001_2025"] <= 0) | (df["PatchAWMean_ha_2001_2025"] <= 0)].copy()
    df_zero = df_zero.sort_values(by="GIS_AREA", ascending=False)

    return df, df_active, df_zero


def calculate_continent_summary(df: pd.DataFrame, continent_order: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按大洲聚合森林面积、扰动面积及保护区数量份额。"""
    df_cont = df[df["ForestArea_ha"] > 0].copy()
    df_cont["Has_Disturbance"] = (df_cont["TotalLossArea_2001_2025"] > 0).astype(int)

    count_col = "SITE_ID" if "SITE_ID" in df_cont.columns else "Continent_Group"
    continent_summary = (
        df_cont.groupby("Continent_Group")
        .agg(
            Total_PA_Count=(count_col, "count"),
            Disturbed_PA_Count=("Has_Disturbance", "sum"),
            Total_ForestArea_ha=("ForestArea_ha", "sum"),
            Total_DisturbedArea_ha=("TotalLossArea_2001_2025", "sum"),
        )
        .reset_index()
    )
    continent_summary = continent_summary[continent_summary["Continent_Group"].isin(continent_order)].copy()

    continent_summary["ForestAreaShare_%"] = (
        continent_summary["Total_ForestArea_ha"] / continent_summary["Total_ForestArea_ha"].sum() * 100
    )
    continent_summary["DisturbedAreaShare_%"] = (
        continent_summary["Total_DisturbedArea_ha"] / continent_summary["Total_DisturbedArea_ha"].sum() * 100
    )
    continent_summary["PACountShare_%"] = (
        continent_summary["Total_PA_Count"] / continent_summary["Total_PA_Count"].sum() * 100
    )
    continent_summary["DisturbedPACountShare_%"] = (
        continent_summary["Disturbed_PA_Count"] / continent_summary["Disturbed_PA_Count"].sum() * 100
    )

    continent_summary["Continent_Group"] = pd.Categorical(
        continent_summary["Continent_Group"], categories=continent_order, ordered=True
    )
    continent_summary = continent_summary.sort_values("Continent_Group").reset_index(drop=True)

    return df_cont, continent_summary


# ==============================================================================
# 4. 图表生成逻辑 (Figure 1 & Figure 2)
# ==============================================================================

def plot_figure_1(
    df_active: pd.DataFrame,
    df_zero: pd.DataFrame,
    df_cont: pd.DataFrame,
    continent_summary: pd.DataFrame,
    continent_order: List[str],
    out_path: str,
):
    """绘制 Figure 1: (a/b 全球扰动率与斑块面积地图; c/d/e 大洲份额及分布统计)。"""
    fig = plt.figure(figsize=(16 * CM_TO_INCH, 9 * CM_TO_INCH))
    gs_top = fig.add_gridspec(1, 2, left=-0.02, right=0.99, bottom=0.40, top=0.99, wspace=0.08)
    gs_bot = fig.add_gridspec(1, 3, left=0.06, right=0.98, bottom=0.06, top=0.43, wspace=0.18, width_ratios=[2.0, 1, 1])

    # --- 图 a: 扰动率地图 ---
    ax_map1 = fig.add_subplot(gs_top[0, 0], projection=ccrs.PlateCarree())
    render_map_axis(
        ax_map1, fig, df_zero, df_active, "Disturbance_Rate", "Disturbance rate (% yr$^{\\mathregular{-1}}$)", CMAP_RATE, 96.0
    )

    # --- 图 b: 面积加权斑块大小地图 ---
    ax_map2 = fig.add_subplot(gs_top[0, 1], projection=ccrs.PlateCarree())
    patch_formatter = ticker.FuncFormatter(lambda x, pos: "0" if x == 0 else f"{x:g}")
    render_map_axis(
        ax_map2,
        fig,
        df_zero,
        df_active,
        "PatchAWMean_ha_2001_2025",
        "Area-weighted mean disturbance patch size (ha)",
        CMAP_PATCH,
        96.0,
        cbar_format=patch_formatter,
    )

    # --- 图 c: 大洲份额哑铃图 ---
    ax_d = fig.add_subplot(gs_bot[0, 0])
    y_base = np.arange(len(continent_order))
    plot_df = continent_summary.set_index("Continent_Group").loc[continent_order].reset_index()

    for i, row in plot_df.iterrows():
        y_area = y_base[i] + 0.16
        ax_d.plot(
            [row["ForestAreaShare_%"], row["DisturbedAreaShare_%"]],
            [y_area, y_area],
            color="#DDDDDD",
            linewidth=1.2,
            zorder=1,
        )
        ax_d.scatter(
            row["ForestAreaShare_%"],
            y_area,
            facecolors="white",
            edgecolors=COLOR_SHARE_AREA_BASE,
            s=16,
            linewidth=0.7,
            zorder=2,
        )
        ax_d.scatter(
            row["DisturbedAreaShare_%"],
            y_area,
            facecolors=COLOR_SHARE_AREA_DIST,
            edgecolors="none",
            s=12,
            zorder=3,
        )

        if row["Continent_Group"] in ["North America", "Asia", "South America"]:
            ax_d.text(
                row["ForestAreaShare_%"],
                y_area + 0.2,
                f"{row['ForestAreaShare_%']:.1f}",
                fontsize=4.5,
                color=COLOR_SHARE_AREA_BASE,
                ha="center",
                va="bottom",
            )
            ax_d.text(
                row["DisturbedAreaShare_%"],
                y_area + 0.2,
                f"{row['DisturbedAreaShare_%']:.1f}",
                fontsize=4.5,
                color=COLOR_SHARE_AREA_DIST,
                ha="center",
                va="bottom",
            )

        y_count = y_base[i] - 0.16
        ax_d.plot(
            [row["PACountShare_%"], row["DisturbedPACountShare_%"]],
            [y_count, y_count],
            color="#DDDDDD",
            linewidth=1.2,
            zorder=1,
        )
        ax_d.scatter(
            row["PACountShare_%"],
            y_count,
            facecolors="white",
            edgecolors=COLOR_SHARE_AREA_BASE,
            s=16,
            linewidth=0.7,
            zorder=2,
        )
        ax_d.scatter(
            row["DisturbedPACountShare_%"],
            y_count,
            facecolors=COLOR_SHARE_COUNT_DIST,
            edgecolors="none",
            s=12,
            zorder=3,
        )

    ax_d.set_yticks(y_base)
    ax_d.set_yticklabels(continent_order, fontsize=5.5)
    max_share = np.nanmax(
        [
            plot_df["ForestAreaShare_%"].max(),
            plot_df["DisturbedAreaShare_%"].max(),
            plot_df["PACountShare_%"].max(),
            plot_df["DisturbedPACountShare_%"].max(),
        ]
    )
    ax_d.set_xlim(0, max_share * 1.18)
    ax_d.set_xlabel("Share of global total\n(%)", fontsize=5.5, labelpad=2, linespacing=1.2, color="#333333")
    ax_d.tick_params(axis="x", which="major", labelsize=5.2, length=2, width=0.5, direction="in")
    ax_d.tick_params(axis="y", which="major", left=True, right=False, length=2, width=0.5, direction="in", pad=2)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.spines["left"].set_linewidth(0.5)
    ax_d.spines["bottom"].set_linewidth(0.5)

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor=COLOR_SHARE_AREA_BASE,
            markersize=4.5,
            markeredgewidth=0.7,
            label="Share of PAs",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_SHARE_AREA_DIST,
            markeredgecolor="none",
            markersize=4.0,
            label="Share of disturbed area",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_SHARE_COUNT_DIST,
            markeredgecolor="none",
            markersize=4.0,
            label="Share of disturbed PAs",
        ),
    ]
    ax_d.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.35),
        frameon=False,
        fontsize=5.2,
        handletextpad=0.4,
        borderpad=0.2,
        labelspacing=0.5,
        labelcolor="#444444",
    )

    # --- 图 d: 扰动率统计 (Mean) ---
    ax_e = fig.add_subplot(gs_bot[0, 1])
    box_data_rate = [
        df_cont.loc[df_cont["Continent_Group"] == cont, "Disturbance_Rate"].dropna().values for cont in continent_order
    ]
    draw_horizontal_stat_lines(ax_e, box_data_rate, y_base, COLOR_FILL_RATE, stat_type="mean", fmt_str="{:.2f}")
    ax_e.set_xscale("linear")
    ax_e.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    ax_e.set_xlabel("Disturbance rate\n(% yr$^{-1}$)", fontsize=5.5, labelpad=2, linespacing=1.2, color="#333333")

    # --- 图 e: 斑块面积统计 (Median) ---
    ax_f = fig.add_subplot(gs_bot[0, 2])
    box_data_patch = [
        df_cont.loc[
            (df_cont["Continent_Group"] == cont) & (df_cont["PatchAWMean_ha_2001_2025"] > 0),
            "PatchAWMean_ha_2001_2025",
        ]
        .dropna()
        .values
        for cont in continent_order
    ]
    draw_horizontal_stat_lines(ax_f, box_data_patch, y_base, COLOR_FILL_PATCH, stat_type="median", fmt_str="{:.2f}")
    ax_f.set_xscale("log")
    ax_f.xaxis.set_major_formatter(FuncFormatter(log_axis_formatter))
    ax_f.set_xlabel(
        "Area-weighted mean\ndisturbance patch size (ha)", fontsize=5.5, labelpad=2, linespacing=1.2, color="#333333"
    )

    # 统一下半部分坐标轴设置
    shared_ylim = (-0.6, len(continent_order) - 0.4)
    ax_d.set_ylim(shared_ylim)
    for ax in [ax_e, ax_f]:
        ax.set_ylim(shared_ylim)
        ax.set_yticks(y_base)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", which="major", left=True, right=False, length=2, width=0.5, direction="in")
        ax.tick_params(axis="x", which="major", labelsize=5.2, length=2, width=0.5, direction="in")
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.5)
        ax.spines["bottom"].set_linewidth(0.5)

    # 添加子图字母标识
    for ax, label in zip([ax_map1, ax_map2], ["a", "b"]):
        ax.tick_params(left=False, right=False, top=False, bottom=False, labelleft=False, labelbottom=False)
        ax.text(0.00, 1.00, label, transform=ax.transAxes, fontsize=10.0, va="bottom", ha="left")
    for ax, label in zip([ax_d, ax_e, ax_f], ["c", "d", "e"]):
        ax.text(-0.20 if label == "c" else -0.15, 1.03, label, transform=ax.transAxes, fontsize=10.0, va="bottom", ha="left")

    plt.figure(fig.number)
    plt.subplots_adjust(left=0.04, right=0.985)
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Figure 1 已成功保存至: {out_path}")


def plot_figure_2(
    df_active: pd.DataFrame,
    df_zero: pd.DataFrame,
    df_cont: pd.DataFrame,
    continent_order: List[str],
    out_path: str,
):
    """绘制 Figure 2: (a/b 最大斑块与斑块数量地图; c/d 对应大洲统计)。"""
    fig = plt.figure(figsize=(16 * CM_TO_INCH, 9 * CM_TO_INCH))
    gs_top = fig.add_gridspec(1, 2, left=-0.02, right=0.98, bottom=0.40, top=0.99, wspace=0.08)
    gs_bot = fig.add_gridspec(1, 2, left=0.06, right=0.97, bottom=0.06, top=0.42, wspace=0.12)

    # --- 图 a: 最大斑块面积地图 ---
    ax_map3 = fig.add_subplot(gs_top[0, 0], projection=ccrs.PlateCarree())
    render_map_axis(
        ax_map3, fig, df_zero, df_active, "PatchMax_ha_2001_2025", "Maximum disturbance patch size (ha)", CMAP_MAX, 99.0
    )

    # --- 图 b: 斑块数量地图 ---
    ax_map4 = fig.add_subplot(gs_top[0, 1], projection=ccrs.PlateCarree())
    render_map_axis(
        ax_map4, fig, df_zero, df_active, "PatchCount_2001_2025", "Disturbance patch count", CMAP_COUNT, 99.0
    )

    # --- 图 c: 最大斑块面积统计 (Median) ---
    ax_e2 = fig.add_subplot(gs_bot[0, 0])
    y_base = np.arange(len(continent_order))
    box_data_max = [
        df_cont.loc[
            (df_cont["Continent_Group"] == cont) & (df_cont["PatchMax_ha_2001_2025"] > 0),
            "PatchMax_ha_2001_2025",
        ]
        .dropna()
        .values
        for cont in continent_order
    ]
    draw_horizontal_stat_lines(ax_e2, box_data_max, y_base, COLOR_FILL_MAX, stat_type="median", fmt_str="{:.2f}")
    ax_e2.set_xscale("log")
    ax_e2.xaxis.set_major_formatter(FuncFormatter(log_axis_formatter))
    ax_e2.set_xlabel("Maximum disturbance\npatch size (ha)", fontsize=5.5, labelpad=2, linespacing=1.0, color="#333333")

    # --- 图 d: 斑块数量统计 (Median) ---
    ax_f2 = fig.add_subplot(gs_bot[0, 1])
    box_data_count = [
        df_cont.loc[
            (df_cont["Continent_Group"] == cont) & (df_cont["PatchCount_2001_2025"] > 0),
            "PatchCount_2001_2025",
        ]
        .dropna()
        .values
        for cont in continent_order
    ]
    draw_horizontal_stat_lines(ax_f2, box_data_count, y_base, COLOR_FILL_COUNT, stat_type="median", fmt_str="{:.0f}")
    ax_f2.set_xscale("log")
    ax_f2.xaxis.set_major_formatter(FuncFormatter(log_axis_formatter))
    ax_f2.set_xlabel("Disturbance patch count", fontsize=5.5, labelpad=2, linespacing=1.2, color="#333333")

    # 统一坐标轴设置
    shared_ylim = (-0.6, len(continent_order) - 0.4)
    for ax in [ax_e2, ax_f2]:
        ax.set_ylim(shared_ylim)
        ax.set_yticks(y_base)
        ax.tick_params(axis="x", which="major", labelsize=5.2, length=2, width=0.5, direction="in")
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.5)
        ax.spines["bottom"].set_linewidth(0.5)

    ax_e2.set_yticklabels(continent_order, fontsize=5.5)
    ax_e2.tick_params(axis="y", which="major", left=True, right=False, length=2, width=0.5, direction="in", pad=2)
    ax_f2.set_yticklabels([])
    ax_f2.tick_params(axis="y", which="major", left=True, right=False, length=2, width=0.5, direction="in")

    # 添加子图字母标识
    for ax, label in zip([ax_map3, ax_map4], ["a", "b"]):
        ax.tick_params(left=False, right=False, top=False, bottom=False, labelleft=False, labelbottom=False)
        ax.text(0.00, 1.00, label, transform=ax.transAxes, fontsize=10.0, va="bottom", ha="left")
    for ax, label in zip([ax_e2, ax_f2], ["c", "d"]):
        ax.text(-0.185 if label == "c" else -0.09, 1.00, label, transform=ax.transAxes, fontsize=10.0, va="bottom", ha="left")

    plt.figure(fig.number)
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Figure 2 已成功保存至: {out_path}")


# ==============================================================================
# 5. 核心统计数据导出 (Excel Export)
# ==============================================================================

def export_statistics_excel(
    df_cont: pd.DataFrame,
    continent_summary: pd.DataFrame,
    continent_order: List[str],
    out_excel_path: str,
):
    """汇总全局与各大洲核心指标，分 Sheet 导出至 Excel。"""
    excel_sheets: Dict[str, pd.DataFrame] = {}

    # 1. Summary_Stats (总览表)
    global_total_pa = len(df_cont)
    global_disturbed_pa = df_cont["Has_Disturbance"].sum()
    global_forest_area = df_cont["ForestArea_ha"].sum()
    global_disturbed_area = df_cont["TotalLossArea_2001_2025"].sum()

    summary_records = [
        {
            "Region": "Global",
            "Total_PA_Count": global_total_pa,
            "Disturbed_PA_Count": global_disturbed_pa,
            "Total_ForestArea_ha": global_forest_area,
            "Total_DisturbedArea_ha": global_disturbed_area,
            "Disturbed_PA_Ratio_%": (global_disturbed_pa / global_total_pa * 100) if global_total_pa > 0 else 0,
            "Disturbed_Area_Ratio_%": (global_disturbed_area / global_forest_area * 100) if global_forest_area > 0 else 0,
        }
    ]

    for _, row in continent_summary.iterrows():
        total_pa = row["Total_PA_Count"]
        disturbed_pa = row["Disturbed_PA_Count"]
        total_forest = row["Total_ForestArea_ha"]
        disturbed_area = row["Total_DisturbedArea_ha"]
        summary_records.append(
            {
                "Region": row["Continent_Group"],
                "Total_PA_Count": total_pa,
                "Disturbed_PA_Count": disturbed_pa,
                "Total_ForestArea_ha": total_forest,
                "Total_DisturbedArea_ha": disturbed_area,
                "Disturbed_PA_Ratio_%": (disturbed_pa / total_pa * 100) if total_pa > 0 else 0,
                "Disturbed_Area_Ratio_%": (disturbed_area / total_forest * 100) if total_forest > 0 else 0,
            }
        )
    excel_sheets["Summary_Stats"] = pd.DataFrame(summary_records)

    # 2. Fig1c_Continent_Share (大洲份额表)
    fig1c_records = []
    for _, row in continent_summary.iterrows():
        fig1c_records.append(
            {
                "Region": row["Continent_Group"],
                "Sample_Count": row["Total_PA_Count"],
                "Baseline_PA_Share_%": row["ForestAreaShare_%"],
                "Disturbed_Area_Share_%": row["DisturbedAreaShare_%"],
                "Disturbed_PA_Share_%": row["DisturbedPACountShare_%"],
            }
        )
    excel_sheets["Fig1c_Continent_Share"] = pd.DataFrame(fig1c_records)

    # 3. 各分项子图分布指标
    metrics_config = [
        ("Disturbance_Rate", "Fig1d_Disturbance_Rate", df_cont),
        ("PatchAWMean_ha_2001_2025", "Fig1e_AW_Patch_Size", df_cont[df_cont["PatchAWMean_ha_2001_2025"] > 0]),
        ("PatchMax_ha_2001_2025", "Fig2c_Max_Patch_Size", df_cont[df_cont["PatchMax_ha_2001_2025"] > 0]),
        ("PatchCount_2001_2025", "Fig2d_Patch_Count", df_cont[df_cont["PatchCount_2001_2025"] > 0]),
    ]
    regions_to_calc = ["Global"] + continent_order

    for col_name, sheet_name, data_subset in metrics_config:
        sheet_records = []
        for region in regions_to_calc:
            if region == "Global":
                vals = data_subset[col_name].dropna().values
            else:
                vals = data_subset[data_subset["Continent_Group"] == region][col_name].dropna().values

            if len(vals) > 0:
                sheet_records.append(
                    {
                        "Region": region,
                        "Sample_Count": len(vals),
                        "Median": np.nanmedian(vals),
                        "Mean": np.nanmean(vals),
                        "Percentile_5%": np.nanpercentile(vals, 5),
                        "Percentile_95%": np.nanpercentile(vals, 95),
                    }
                )
            else:
                sheet_records.append(
                    {
                        "Region": region,
                        "Sample_Count": 0,
                        "Median": 0.0,
                        "Mean": 0.0,
                        "Percentile_5%": 0.0,
                        "Percentile_95%": 0.0,
                    }
                )
        excel_sheets[sheet_name] = pd.DataFrame(sheet_records)

    # 写入 Excel
    with pd.ExcelWriter(out_excel_path, engine="openpyxl") as writer:
        for s_name, s_df in excel_sheets.items():
            s_df.to_excel(writer, sheet_name=s_name, index=False)
    print(f"✓ 统计指标已导出至 Excel: {out_excel_path}")


# ==============================================================================
# 6. 主程序入口 (CLI Main)
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Global Protected Area Forest Disturbance Visualization")
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="data/01WDPA_Global_Forest_Loss_MMU_整体斑块特征_BIO.csv",
        help="Path to the input CSV data file",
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
    out_fig1 = os.path.join(args.output_dir, "Figure1_Global_Disturbance_Overview.png")
    out_fig2 = os.path.join(args.output_dir, "Figure2_Patch_Metrics.png")
    out_excel = os.path.join(args.output_dir, "Statistics_Summary.xlsx")

    print("=" * 80)
    print("步骤 1: 正在读取数据并计算指标...")
    print("=" * 80)
    df, df_active, df_zero = load_and_preprocess_data(args.input)
    df_cont, continent_summary = calculate_continent_summary(df, DEFAULT_CONTINENT_ORDER)
    print(f"有效保护区记录数: {len(df):,}")

    print("\n" + "=" * 80)
    print("步骤 2: 正在生成 Figure 1 (扰动率 & 面积加权斑块大小)...")
    print("=" * 80)
    plot_figure_1(df_active, df_zero, df_cont, continent_summary, DEFAULT_CONTINENT_ORDER, out_fig1)

    print("\n" + "=" * 80)
    print("步骤 3: 正在生成 Figure 2 (最大斑块大小 & 斑块数量)...")
    print("=" * 80)
    plot_figure_2(df_active, df_zero, df_cont, DEFAULT_CONTINENT_ORDER, out_fig2)

    print("\n" + "=" * 80)
    print("步骤 4: 正在导出多 Sheet 统计表至 Excel...")
    print("=" * 80)
    export_statistics_excel(df_cont, continent_summary, DEFAULT_CONTINENT_ORDER, out_excel)

    print("\n" + "=" * 80)
    print("🎉 全部处理与绘图任务已完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
