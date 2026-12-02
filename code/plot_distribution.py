# -*- coding: utf-8 -*-
"""
论文插图专用绘图脚本（与 RRT 主程序解耦，只读 results/rrt_50_runs.csv）

输出：
    results/rrt_time_boxplot.png      箱线图 + 散点（抖动叠加）
    results/rrt_time_histogram.png    规划耗时直方图

所有坐标轴与标题使用英文，300 dpi，可直接插入 IEEE 双栏论文。
运行：python code/plot_distribution.py
"""

import csv
import os
import random

import matplotlib.pyplot as plt
import numpy as np

# ---------------- 路径与全局样式 ----------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
DATA_CSV = os.path.join(PROJECT_DIR, "results", "rrt_500_runs.csv")
OUT_BOX = os.path.join(PROJECT_DIR, "results", "rrt_time_boxplot.png")
OUT_HIST = os.path.join(PROJECT_DIR, "results", "rrt_time_histogram.png")

plt.rcParams.update({
    "font.family": "DejaVu Sans",      # 全英文图，用标准无衬线字体，避免中文缺字
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.grid": True,
    "grid.color": "#CCCCCC",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.6,
})


def load_runs(path):
    """读取明细 CSV，返回 (成功样本耗时列表, 失败样本耗时列表)，单位毫秒。"""
    if not os.path.isfile(path):
        raise FileNotFoundError("未找到 %s，请先运行 rrt_with_vision.py 生成明细。" % path)

    times_ok, times_fail = [], []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t_ms = float(row["规划耗时_s"]) * 1000.0     # 秒 -> 毫秒，论文习惯用 ms
            if row["是否成功"].strip() == "成功":
                times_ok.append(t_ms)
            else:
                times_fail.append(t_ms)
    return times_ok, times_fail


def plot_boxplot(times_ok, times_fail, path):
    """箱线图 + 抖动散点：既看整体分布，也看每一个独立实验点。"""
    all_times = times_ok + times_fail
    mean_v = float(np.mean(all_times))
    median_v = float(np.median(all_times))

    fig, ax = plt.subplots(figsize=(7.2, 6.4))

    # 1) 箱线图（垂直放置，单个箱子在 x=1）
    ax.boxplot(
        all_times, positions=[1], widths=0.32, patch_artist=True, showfliers=False,
        boxprops=dict(facecolor="#BFD4EA", edgecolor="#2F4B7C", linewidth=1.4),
        whiskerprops=dict(color="#2F4B7C", linewidth=1.4),
        capprops=dict(color="#2F4B7C", linewidth=1.4),
        medianprops=dict(color="#1B9E77", linewidth=2.2),
    )
    # 注：箱线图自身的中位线已画出，下方另用虚线标注均值/中位数数值

    # 2) 抖动散点 —— 每一次实验一个点（大数据量下降低透明度与尺寸，避免糊成一团）
    rng = random.Random(2026)                       # 固定抖动位置，图可复现
    jitter = lambda n: [1 + rng.uniform(-0.07, 0.07) for _ in range(n)]
    ax.scatter(jitter(len(times_ok)), times_ok, s=20, color="#4C82B8",
               edgecolors="none", alpha=0.3, zorder=3,
               label="Successful trial (n=%d)" % len(times_ok))
    if times_fail:
        ax.scatter(jitter(len(times_fail)), times_fail, s=80, marker="X",
                   color="#D9534F", edgecolor="black", linewidth=0.7, alpha=0.9, zorder=4,
                   label="Timeout / failure (n=%d)" % len(times_fail))

    # 3) 均值与中位数参考线 + 文字标注
    ax.axhline(mean_v, color="#D9534F", linestyle="--", linewidth=1.6, zorder=2)
    ax.axhline(median_v, color="#1B9E77", linestyle=":", linewidth=1.8, zorder=2)
    ax.text(1.36, mean_v, "Mean = %.2f ms" % mean_v, color="#D9534F",
            fontsize=12, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D9534F", alpha=0.85))
    ax.text(1.36, median_v, "Median = %.2f ms" % median_v, color="#1B9E77",
            fontsize=12, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1B9E77", alpha=0.85))

    # 4) 轴、标题、图例
    ax.set_xlim(0.60, 1.95)
    ax.set_xticks([1])
    ax.set_xticklabels(["%d trials" % len(all_times)])
    ax.set_ylabel("Planning Time (ms)")
    ax.set_title("RRT Planning Time Distribution (%d Trials)" % len(all_times))
    ax.set_ylim(0, max(all_times) * 1.16)     # 留出顶部空间，避免离群点被图例遮住
    ax.legend(loc="upper right", framealpha=0.95)
    fig.tight_layout()

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Boxplot saved: %s" % path)


def plot_histogram(times_ok, times_fail, path):
    """直方图：展示分布形状与长尾。成功/超时用不同颜色区分。"""
    all_times = times_ok + times_fail
    mean_v = float(np.mean(all_times))
    median_v = float(np.median(all_times))

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    bins = np.linspace(0, max(all_times) * 1.06, 24)
    ax.hist(times_ok, bins=bins, color="#4C82B8", edgecolor="white", alpha=0.9,
            label="Successful trial (n=%d)" % len(times_ok))
    if times_fail:
        ax.hist(times_fail, bins=bins, color="#D9534F", edgecolor="black", alpha=0.85,
                label="Timeout / failure (n=%d)" % len(times_fail))

    ax.axvline(mean_v, color="#D9534F", linestyle="--", linewidth=1.6,
               label="Mean = %.2f ms" % mean_v)
    ax.axvline(median_v, color="#1B9E77", linestyle=":", linewidth=1.8,
               label="Median = %.2f ms" % median_v)

    ax.set_xlabel("Planning Time (ms)")
    ax.set_ylabel("Frequency")
    ax.set_title("RRT Planning Time Distribution (%d Trials)" % len(all_times))
    ax.legend(loc="upper right", framealpha=0.95)
    fig.tight_layout()

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Histogram saved: %s" % path)


def main():
    times_ok, times_fail = load_runs(DATA_CSV)
    all_times = times_ok + times_fail
    if not all_times:
        raise ValueError("%s 中没有可用的实验数据。" % DATA_CSV)

    print("Trials        : %d (success %d, failure %d)"
          % (len(all_times), len(times_ok), len(times_fail)))
    print("Success rate  : %.1f %%" % (len(times_ok) / len(all_times) * 100.0))
    print("Mean / Median : %.2f / %.2f ms" % (np.mean(all_times), np.median(all_times)))
    print("P95 / Max     : %.2f / %.2f ms"
          % (np.percentile(all_times, 95), max(all_times)))

    plot_boxplot(times_ok, times_fail, OUT_BOX)
    plot_histogram(times_ok, times_fail, OUT_HIST)


if __name__ == "__main__":
    main()
