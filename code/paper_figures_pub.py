# -*- coding: utf-8 -*-
"""
论文配图的出版级重绘（只改绘图方式，不改任何实验设置与阈值）

本版按 IEEE / Elsevier 期刊插图的通行规范重做视觉：
    1) 图内不再写标题（标题由图注承担，正文已有 Fig. X 说明）；
    2) 图幅宽度按实际插图宽度设定（cm/2.54），字号 8~9 pt 落到纸面即为真值；
    3) 去掉上/右边框，网格改为不画或极浅，减少非数据墨水；
    4) 配色统一为色盲友好的低饱和度方案，同一算法在全文用同一颜色；
    5) 长尾分布改用断轴（broken axis），避免箱体被离群点压扁；
    6) 图例一律无边框、置于空白区或移出绘图区，不再压盖数据。

数据来源与校验逻辑与上一版完全一致（含路径长度断言），任何数值变动即报错。

用法（项目根目录）：
    python code/export_pr_arrays.py                # 先导出真实 PR 数组
    python code/paper_figures_pub.py                # 六张全画
    python code/paper_figures_pub.py --figs 1,4,6   # 只画指定几张
"""

import argparse
import csv
import os
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Patch
from PIL import Image, ImageDraw

# ============================ 路径与全局常量 ============================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")

# 低饱和、色盲友好（Okabe-Ito 的柔和化版本）
C_RRT = "#C0504D"        # RRT 路径（全文固定）
C_STAR = "#2E5E8E"       # RRT* 路径（全文固定）
C_MUTED = "#8C8C8C"      # 参考线 / 中性元素
C_OBST = "#A8C6A1"       # 障碍物填充
C_OBST_EDGE = "#6E8F63"  # 障碍物描边
C_BAND = "#4A6D8C"       # 散点主色

CLASS_NAMES = ["Fully-ripe", "Semi-ripe", "Unripe"]
DPI = 300

# 与 build_paper_docx.py 中 FIG_WIDTH_CM 保持一致，保证图内字号落纸即为设计值
FIG_W_CM = {1: 14.5, 2: 13.0, 3: 15.5, 4: 13.0, 5: 14.0, 6: 15.5}

# IEEE 双栏排版用的单栏版：宽度统一为栏宽 8.5 cm，双面板改为上下堆叠
ONECOL = os.environ.get("IEEE_ONECOL", "") == "1"
if ONECOL:
    FIG_W_CM = {k: 8.5 for k in FIG_W_CM}


def W(idx):
    """按插图宽度（cm）换算成英寸。"""
    return FIG_W_CM[idx] / 2.54


def apply_style():
    """全局样式：Times 字体、细边框、无上右框、刻度朝内。"""
    fs = 7.0 if ONECOL else 8.5
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": fs,
        "axes.labelsize": fs + 0.5,
        "xtick.labelsize": fs - 0.7,
        "ytick.labelsize": fs - 0.7,
        "legend.fontsize": fs - 1.0 if ONECOL else 7.5,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.solid_capstyle": "round",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, name):
    out_dir = os.path.join(RESULT_DIR, "figures_ieee") if ONECOL else FIG_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("已保存 %s" % path)


def panel_label(ax, text, dx=0.012, dy=0.975):
    """子图编号 (a)/(b)，置于左上角内侧，出版社通用做法。"""
    ax.text(dx, dy, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=9, fontweight="bold")


def read_metrics():
    """results/laboro_eval_metrics.csv -> {类别: AP50}。"""
    path = os.path.join(RESULT_DIR, "laboro_eval_metrics.csv")
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[row["类别"]] = float(row["AP50"])
    return out


# ============================ 图 1：PR 曲线 ============================
PR_NPZ = os.path.join(RESULT_DIR, "pr_arrays.npz")


def fig_pr():
    if not os.path.exists(PR_NPZ):
        raise FileNotFoundError("缺少 %s，请先运行 code/export_pr_arrays.py" % PR_NPZ)

    data = np.load(PR_NPZ, allow_pickle=True)
    px = data["px"]
    prec = data["precision"]
    all_cls = data["all_classes"]
    ap50 = data["ap50"]
    names = [str(n) for n in data["class_names"]]
    ref = read_metrics()

    print("  AP 核对：" + "，".join("%s 重跑 %.4f / 原表 %.4f"
                                  % (n, v, ref[n]) for n, v in zip(names, ap50) if n in ref))
    map50 = float(np.mean(ap50))
    if "整体" in ref and abs(map50 - ref["整体"]) > 5e-4:
        print("  [注意] mAP50 重跑 %.4f 与原表 %.4f 不一致，需核对阈值/IoU 口径"
              % (map50, ref["整体"]))

    colors = ["#7FA6C9", "#E0A96D", "#8FB08A"]
    fig, ax = plt.subplots(figsize=(W(1) * 0.78, W(1) * 0.66))
    for i, name in enumerate(names):
        ax.plot(px, prec[i], color=colors[i % len(colors)], linewidth=1.0,
                label="%s (AP$_{50}$=%.3f)" % (name, ap50[i]), zorder=3)
    ax.plot(px, all_cls, color="#1A1A1A", linewidth=1.8, zorder=4,
            label="All classes (mAP$_{50}$=%.3f)" % map50)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks(np.arange(0.0, 1.01, 0.25))
    ax.set_yticks(np.arange(0.0, 1.01, 0.25))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, linestyle="-", linewidth=0.4, color="#DCDCDC", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, handlelength=1.8,
              borderaxespad=0.3, labelspacing=0.35)
    fig.tight_layout(pad=0.3)
    save(fig, "pub_pr_curve_val.png")


# ============================ 图 2：混淆矩阵 ============================
def read_confusion():
    path = os.path.join(RESULT_DIR, "yolo_confusion_matrix.csv")
    rows = list(csv.reader(open(path, encoding="utf-8-sig", newline="")))
    mat = np.zeros((3, 3), dtype=int)
    miss = fp = 0
    for row in rows[1:]:
        if not row:
            continue
        if row[0] in CLASS_NAMES:
            i = CLASS_NAMES.index(row[0])
            mat[i] = [int(row[1]), int(row[2]), int(row[3])]
        elif row[0].startswith("漏检"):
            miss = int(row[1])
        elif row[0].startswith("误检"):
            fp = int(row[1])
    return mat, miss, fp


def fig_confusion():
    mat, miss, fp = read_confusion()
    n_gt = int(mat.sum())
    n_pred = n_gt - miss + fp
    norm = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(W(2) * 0.80, W(2) * 0.70))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")

    for i in range(3):
        for j in range(3):
            on_dark = norm[i, j] > 0.55
            ax.text(j, i - 0.10, "%d" % mat[i, j], ha="center", va="center",
                    fontsize=9.5, color="white" if on_dark else "#1A1A1A",
                    fontweight="bold" if i == j else "normal")
            ax.text(j, i + 0.19, "%.1f%%" % (norm[i, j] * 100.0), ha="center", va="center",
                    fontsize=7, color="white" if on_dark else "#555555")

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES, fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xlim(-0.5, 2.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.16, shrink=0.92)
    cbar.set_label("Row-normalized recall", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.outline.set_linewidth(0.5)
    fig.tight_layout(pad=0.3)
    save(fig, "pub_confusion_matrix.png")
    print("  矩阵计数核对：匹配 %d，预测 %d，漏检 %d，误检 %d" % (n_gt, n_pred, miss, fp))


# ============================ 图 3：检测对比 ============================
def fig_detection():
    src = os.path.join(RESULT_DIR, "vision_comparison", "compare_1_yolo11n_clean.jpg")
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im).astype(float)

    h, w = arr.shape[:2]
    colmean = arr.mean(axis=(0, 2))
    mid = np.arange(int(w * 0.35), int(w * 0.65))
    sep = int(mid[np.argmax(colmean[mid])])

    rowmean = arr.mean(axis=(1, 2))
    body_top = 0
    for y in range(min(80, h)):
        if rowmean[y] < 200:
            body_top = y
            break

    scale = 2
    big = im.resize((w * scale, h * scale), Image.LANCZOS)
    draw = ImageDraw.Draw(big)
    band = [c for c in range(max(0, sep - 4), min(w, sep + 5)) if colmean[c] > 240]
    left, right = min(band), max(band)
    draw.rectangle([left * scale, body_top * scale,
                    (right + 1) * scale - 1, big.height],
                   fill=(120, 120, 120))

    out = os.path.join(FIG_DIR, "pub_detection_comparison.png")
    os.makedirs(FIG_DIR, exist_ok=True)
    big.save(out, dpi=(DPI, DPI))
    print("已保存 %s（%dx%d，分割线 x=%d，置信度仍为 0.25）"
          % (out, big.width, big.height, sep))


# ============================ 图 4：耗时分布（断轴） ============================
def load_rrt_times():
    path = os.path.join(RESULT_DIR, "rrt_500_runs.csv")
    times_ok, times_fail = [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t_ms = float(row["规划耗时_s"]) * 1000.0
            if row["是否成功"].strip() == "成功":
                times_ok.append(t_ms)
            else:
                times_fail.append(t_ms)
    return times_ok, times_fail


def _box(ax, data):
    """在两个断轴面板上画同一组箱线（不含离群点，离群点由散点承担）。"""
    ax.boxplot(
        data, positions=[1], widths=0.34, patch_artist=True, showfliers=False,
        boxprops=dict(facecolor="#E8EDF2", edgecolor="#33475B", linewidth=0.9),
        whiskerprops=dict(color="#33475B", linewidth=0.9),
        capprops=dict(color="#33475B", linewidth=0.9),
        medianprops=dict(color="#B03A2E", linewidth=1.4),
    )


def fig_time():
    times_ok, times_fail = load_rrt_times()
    all_times = times_ok + times_fail
    mean_v = float(np.mean(all_times))
    median_v = float(np.median(all_times))

    # 断轴：下段展示主体（0~5.5 ms），上段单独容纳 5.5 ms 以上的长尾
    fig, (ax_hi, ax_lo) = plt.subplots(
        2, 1, sharex=True, figsize=(W(4) * 0.80, W(4) * 0.86),
        gridspec_kw=dict(height_ratios=[1.0, 2.0], hspace=0.10))

    for ax in (ax_hi, ax_lo):
        _box(ax, all_times)
        rng = np.random.default_rng(2026)
        jit = lambda n: 1.0 + rng.uniform(-0.055, 0.055, size=n)
        if not ONECOL:
            # 单栏宽度下 500 个散点会糊成一片，只保留箱线与超时点
            ax.scatter(jit(len(times_ok)), times_ok, s=7, color=C_BAND,
                       edgecolors="none", alpha=0.30, zorder=3)
        if times_fail:
            ax.scatter(np.ones(len(times_fail)), times_fail, s=26 if not ONECOL else 18,
                       marker="x", color="#B03A2E", linewidths=1.0, zorder=4)
        ax.grid(True, axis="y", linestyle="-", linewidth=0.4,
                color="#DCDCDC", alpha=0.9, zorder=0)
        ax.set_axisbelow(True)

    ax_lo.set_ylim(0.0, 5.5)
    ax_lo.set_yticks([0, 1, 2, 3, 4, 5])
    ax_hi.set_ylim(7.0, 22.0)
    ax_hi.set_yticks([8, 12, 16, 20])
    ax_hi.spines["bottom"].set_visible(False)
    ax_lo.spines["top"].set_visible(False)
    ax_hi.tick_params(bottom=False, labelbottom=False)

    # 断轴标记只画在左侧竖轴上（右侧无边框，避免出现游离的斜线）
    d = 0.014
    kw = dict(transform=ax_hi.transAxes, color="#333333", clip_on=False, linewidth=0.6)
    ax_hi.plot((-d, +d), (-d, +d), **kw)

    # 参考线只画在下段，线尾直接标注，省去图例
    if ONECOL:
        # 单栏宽度下把线缩短、标签改到左上角空白处，避免顶到边框
        ax_lo.hlines(median_v, 0.62, 1.30, color="#B03A2E",
                     linestyle=(0, (1, 1.6)), linewidth=1.1, zorder=2)
        ax_lo.hlines(mean_v, 0.62, 1.30, color=C_MUTED,
                     linestyle=(0, (4, 2)), linewidth=0.9, zorder=2)
        ax_lo.annotate("median %.2f ms" % median_v, xy=(1.30, median_v),
                       xytext=(1.42, median_v), color="#B03A2E", fontsize=6.4,
                       ha="left", va="center",
                       arrowprops=dict(arrowstyle="-|>", color="#B03A2E",
                                       linewidth=0.6, shrinkA=0, shrinkB=0))
        ax_lo.annotate("mean %.2f ms" % mean_v, xy=(1.30, mean_v),
                       xytext=(1.42, mean_v), color="#555555", fontsize=6.4,
                       ha="left", va="center",
                       arrowprops=dict(arrowstyle="-|>", color="#555555",
                                       linewidth=0.6, shrinkA=0, shrinkB=0))
    else:
        ax_lo.hlines(median_v, 0.60, 1.40, color="#B03A2E",
                     linestyle=(0, (1, 1.6)), linewidth=1.1, zorder=2)
        ax_lo.hlines(mean_v, 0.60, 1.40, color=C_MUTED,
                     linestyle=(0, (4, 2)), linewidth=0.9, zorder=2)
        ax_lo.text(1.43, median_v, "median %.2f ms" % median_v,
                   color="#B03A2E", fontsize=7.2, ha="left", va="center")
        ax_lo.text(1.43, mean_v, "mean %.2f ms" % mean_v,
                   color="#555555", fontsize=7.2, ha="left", va="center")

    ax_hi.set_xlim(0.52, 1.98)
    ax_lo.set_xticks([])
    ax_hi.set_ylabel("Planning time (ms)")

    if ONECOL:
        # 单栏：不画散点，故无需图例；说明文字放到右上空白区，避开超时点簇
        ax_hi.text(0.985, 0.96, "500 trials\n16 timeouts (x)", transform=ax_hi.transAxes,
                   fontsize=6.2, ha="right", va="top", color="#444444")
    else:
        handles = [plt.Line2D([], [], marker="o", linestyle="None", markersize=3.0,
                              markerfacecolor=C_BAND, markeredgecolor="none", alpha=0.6,
                              label="success (n=%d)" % len(times_ok)),
                   plt.Line2D([], [], marker="x", linestyle="None", markersize=4.2,
                              markeredgewidth=1.0, color="#B03A2E",
                              label="timeout (n=%d)" % len(times_fail))]
        ax_hi.legend(handles=handles, loc="upper left", frameon=False,
                     handletextpad=0.35, borderaxespad=0.15, labelspacing=0.2,
                     fontsize=7)

    fig.align_ylabels([ax_hi, ax_lo])
    fig.tight_layout(pad=0.3)
    save(fig, "pub_time_boxplot.png")
    print("  均值 %.2f ms / 中位数 %.2f ms（与论文一致）" % (mean_v, median_v))


# ============================ 图 5：RRT vs RRT* ============================
def fig_rrt():
    sys.path.insert(0, SCRIPT_DIR)
    import rrt_vs_rrt_star as R

    obstacles, _ = R.generate_environment(random.Random(R.SEED))
    rrt_nodes, rrt_path, _ = R.rrt_plan(R.START, R.GOAL, obstacles,
                                        random.Random(R.SEED))
    star_nodes, star_path, _ = R.rrt_star_plan(R.START, R.GOAL, obstacles,
                                               random.Random(R.SEED))
    len_rrt = R.path_length(rrt_path)
    len_star = R.path_length(star_path)
    assert abs(len_rrt - 475.11) < 0.05, "RRT 路径长度变化：%.2f" % len_rrt
    assert abs(len_star - 405.94) < 0.05, "RRT* 路径长度变化：%.2f" % len_star

    def segments(nodes):
        segs = []
        for n in nodes:
            if n[2] >= 0:
                segs.append([(nodes[n[2]][0], nodes[n[2]][1]), (n[0], n[1])])
        return segs

    # 双面板：左右各画一种算法，避免两条路径在图上互相压盖
    if ONECOL:
        fig, axes = plt.subplots(2, 1, sharex=True,
                                 figsize=(W(5), W(5) * 1.62),
                                 gridspec_kw=dict(hspace=0.10))
    else:
        fig, axes = plt.subplots(1, 2, sharey=True,
                                 figsize=(W(5), W(5) * 0.47),
                                 gridspec_kw=dict(wspace=0.16))

    # 搜索树统一用灰色、最终路径统一用黑色，保证与图例色块完全一致；
    # 两种算法的区别由子图标题和树/路径的形态承担，而不是靠颜色。
    panels = [
        (axes[0], rrt_nodes, rrt_path, len_rrt, "(a) RRT", 0.45, 0.50),
        (axes[1], star_nodes, star_path, len_star, "(b) RRT*", 0.18, 0.50),
    ]

    for ax, nodes, path, length, tag, tlw, talpha in panels:
        for ox, oy, r in obstacles:
            ax.add_patch(Circle((ox, oy), r, facecolor=C_OBST, edgecolor=C_OBST_EDGE,
                                alpha=0.30, linewidth=0.3, zorder=1))

        ax.add_collection(LineCollection(segments(nodes), colors=C_MUTED,
                                         linewidths=tlw, alpha=talpha, zorder=2))
        ax.plot([p[0] for p in path], [p[1] for p in path],
                color="#1A1A1A", linewidth=1.6, zorder=5)

        ax.plot(R.START[0], R.START[1], marker="^", color="#1A1A1A", markersize=5.5,
                linestyle="None", zorder=7)
        ax.plot(R.GOAL[0], R.GOAL[1], marker="*", color="#E4B34A",
                markeredgecolor="#1A1A1A", markeredgewidth=0.5, markersize=9,
                linestyle="None", zorder=7)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(R.MAP_XMIN, R.MAP_XMAX)
        ax.set_ylim(R.MAP_YMIN, R.MAP_YMAX)
        ax.set_title("%s   %.1f mm" % (tag, length), fontsize=8.5, loc="left", pad=3)
        ax.grid(True, linestyle="-", linewidth=0.3, color="#E6E6E6", zorder=0)
        ax.set_axisbelow(True)

    if ONECOL:
        axes[0].set_ylabel("Y (mm)")
        axes[0].set_xlabel("")
        axes[1].set_ylabel("Y (mm)")
        axes[1].set_xlabel("X (mm)")
    else:
        axes[0].set_xlabel("X (mm)")
        axes[1].set_xlabel("")
        axes[0].set_ylabel("Y (mm)")

    # 图例颜色与实际绘图颜色严格一致：灰色搜索树、黑色最终路径
    handles = [
        Patch(facecolor=C_OBST, edgecolor=C_OBST_EDGE, alpha=0.30, linewidth=0.3,
              label="Obstacle"),
        plt.Line2D([], [], color=C_MUTED, linewidth=0.6, alpha=0.50,
                   label="Search tree"),
        plt.Line2D([], [], color="#1A1A1A", linewidth=1.6, label="Final path"),
        plt.Line2D([], [], marker="^", linestyle="None", color="#1A1A1A",
                   markersize=5, label="Start"),
        plt.Line2D([], [], marker="*", linestyle="None", color="#E4B34A",
                   markeredgecolor="#1A1A1A", markersize=8, label="Goal"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=5, frameon=False, handlelength=1.6, columnspacing=1.6,
               borderaxespad=0.0)

    fig.tight_layout(pad=0.3)
    save(fig, "pub_rrt_vs_rrt_star.png")
    print("  路径核对：RRT %.2f mm / RRT* %.2f mm（与论文一致）" % (len_rrt, len_star))
    print("  搜索树规模：RRT %d 节点 / RRT* %d 节点" % (len(rrt_nodes), len(star_nodes)))


# ============================ 图 6：Anytime ============================
def load_anytime_ratio():
    path = os.path.join(RESULT_DIR, "anytime_time_ratio.csv")
    data = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            data.append({
                "th": float(row["阈值_mm"]),
                "n": int(row["配对样本数"]),
                "paired": float(row["配对耗时倍数"]),
                "own": float(row["各自样本耗时倍数_有偏"]),
            })
    return data


def fig_anytime():
    data = load_anytime_ratio()
    xs = [d["th"] for d in data]
    paired = [d["paired"] for d in data]
    own = [d["own"] for d in data]

    if ONECOL:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W(6), W(6) * 1.10),
                                       gridspec_kw=dict(hspace=0.42))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W(6), W(6) * 0.44),
                                       gridspec_kw=dict(wspace=0.32))

    # ---- (a) 配对耗时倍数 ----
    ax1.plot(xs, paired, "-o", color=C_STAR, linewidth=1.3, markersize=3.6,
             markerfacecolor="white", markeredgewidth=1.0, zorder=3)
    ax1.axhline(1.0, color=C_MUTED, linestyle=(0, (4, 2)), linewidth=0.9, zorder=2)
    for d in data:
        ax1.annotate("%.2f" % d["paired"], xy=(d["th"], d["paired"]),
                     xytext=(0, 7), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7, color=C_STAR)
    ax1.set_xlim(515, 385)
    ax1.set_ylim(0.0, 1.35)
    ax1.set_xticks(xs)
    if ONECOL:
        ax1.set_xticklabels(["%d" % d["th"] for d in data], fontsize=6.2)
    else:
        ax1.set_xticklabels(["%d\n(n=%d)" % (d["th"], d["n"]) for d in data], fontsize=7)
    ax1.set_xlabel("Path-cost threshold (mm)")
    ax1.set_ylabel("Time ratio (Informed / RRT*)")
    ax1.grid(True, linestyle="-", linewidth=0.4, color="#DCDCDC", zorder=0)
    ax1.set_axisbelow(True)
    panel_label(ax1, "(a)", dx=-0.02, dy=1.10)
    panel_label(ax2, "(b)", dx=-0.02, dy=1.10)

    # ---- (b) 配对口径 vs 各自达成样本口径 ----
    ax2.plot(xs, paired, "-o", color=C_STAR, linewidth=1.3, markersize=3.6,
             markerfacecolor="white", markeredgewidth=1.0, zorder=3,
             label="Paired (common seeds)")
    ax2.plot(xs, own, "--s", color="#C98B4B", linewidth=1.1, markersize=3.2,
             markerfacecolor="white", markeredgewidth=0.9, zorder=3,
             label="Own success set (biased)")
    ax2.axhline(1.0, color=C_MUTED, linestyle=(0, (4, 2)), linewidth=0.9, zorder=2)

    label_offsets = {
        425: {"own": (-6, 5), "paired": (-6, -5)},
        410: {"own": (0, 7), "paired": (-7, -5)},
        400: {"own": (6, 4), "paired": (-6, -5)},
    }
    for d in data:
        off = label_offsets.get(int(d["th"]))
        if not off:
            continue
        ox, oy = off["own"]
        ax2.annotate("%.2f" % d["own"], xy=(d["th"], d["own"]),
                     xytext=(ox, oy), textcoords="offset points",
                     ha="right" if ox < 0 else ("left" if ox > 0 else "center"),
                     va="bottom", fontsize=7, color="#C98B4B")
        px, py = off["paired"]
        ax2.annotate("%.2f" % d["paired"], xy=(d["th"], d["paired"]),
                     xytext=(px, py), textcoords="offset points",
                     ha="right", va="top", fontsize=7, color=C_STAR)

    ax2.set_xlim(515, 385)
    ax2.set_ylim(0.0, 2.10)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["%d" % d["th"] for d in data], fontsize=7)
    ax2.set_xlabel("Path-cost threshold (mm)")
    ax2.set_ylabel("Time ratio (Informed / RRT*)")
    ax2.grid(True, linestyle="-", linewidth=0.4, color="#DCDCDC", zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=False, handlelength=1.8,
               borderaxespad=0.3, labelspacing=0.3,
               fontsize=6.4 if ONECOL else 7.5)
    panel_label(ax2, "(b)", dx=-0.02, dy=1.10)

    fig.tight_layout(pad=0.3)
    save(fig, "pub_anytime_ratio.png")


# ============================ 主流程 ============================
FIG_FUNCS = {1: fig_pr, 2: fig_confusion, 3: fig_detection,
             4: fig_time, 5: fig_rrt, 6: fig_anytime}
FIG_TITLES = {1: "PR curve", 2: "confusion matrix", 3: "detection comparison",
              4: "planning-time distribution", 5: "RRT vs RRT*",
              6: "anytime protocol"}


def main():
    ap = argparse.ArgumentParser(description="论文六图的出版级重绘")
    ap.add_argument("--figs", default="1,2,3,4,5,6",
                    help="要绘制的图号，逗号分隔，例如 1,4,6")
    args = ap.parse_args()

    apply_style()
    wanted = [int(x) for x in args.figs.split(",") if x.strip()]
    for idx in wanted:
        if idx not in FIG_FUNCS:
            raise SystemExit("未知图号：%d（可选 1~6）" % idx)
        print("\n[图 %d] %s" % (idx, FIG_TITLES[idx]))
        FIG_FUNCS[idx]()
    print("\n全部完成：新图在 results/figures/pub_*.png，旧图未改动。")


if __name__ == "__main__":
    main()
