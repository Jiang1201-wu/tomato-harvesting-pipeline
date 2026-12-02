# -*- coding: utf-8 -*-
"""
图 10 修订版：Anytime 协议的配对口径图（新文件，保留原图）

问题：
    原 anytime_threshold.png 画的是"各算法自己达成样本"的中位数。
    两种算法的达成集合不同（RRT* 只在"首解恰好达标"的顺利局成功），
    这种中位数存在样本选择偏差，导致 400 mm 处 Informed 反而显得更慢。

修订：
    (a)(b) 只统计同一随机种子下两种算法都达成的样本（配对口径）；
    (c) 保留全样本达成率（未达成的运行计入分母），这才是可靠性的正确度量。
    图内注明配对样本数 n，并说明未达成样本被排除及选择偏差。

数据来源：
    results/anytime_trials.csv（由 anytime_informed_rrt.py 生成，本脚本不重跑实验）

输出：
    results/figures/anytime_threshold_paired.png

运行：python code/anytime_paired_figure.py
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")          # 后台出图，不弹窗
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")

ALGO_STAR = "RRT*"
ALGO_INFORMED = "Informed-RRT*"
THRESHOLDS = [500.0, 450.0, 425.0, 410.0, 400.0]


def median(values):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def load_records():
    path = os.path.join(RESULT_DIR, "anytime_trials.csv")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {}
    for r in rows:
        key = (r["算法"], float(r["阈值_mm"]))
        records.setdefault(key, []).append(r)
    return records


def build_stats(records):
    """按阈值汇总：全样本达成率 + 双方都达成时的配对中位数。"""
    stats = []
    for th in THRESHOLDS:
        star_rows = records.get((ALGO_STAR, th), [])
        inf_rows = records.get((ALGO_INFORMED, th), [])

        star_hit = {r["随机种子"]: r for r in star_rows if r["是否达到"] == "是"}
        inf_hit = {r["随机种子"]: r for r in inf_rows if r["是否达到"] == "是"}
        common = sorted(set(star_hit) & set(inf_hit), key=int)

        s_it = [int(star_hit[s]["首次达成迭代"]) for s in common]
        i_it = [int(inf_hit[s]["首次达成迭代"]) for s in common]
        s_ms = [float(star_hit[s]["首次达成耗时_ms"]) for s in common]
        i_ms = [float(inf_hit[s]["首次达成耗时_ms"]) for s in common]

        stats.append({
            "threshold": th,
            "n_star": len(star_rows), "n_inf": len(inf_rows),
            "reach_star": len(star_hit) / len(star_rows) * 100.0,
            "reach_inf": len(inf_hit) / len(inf_rows) * 100.0,
            "n_paired": len(common),
            "star_iter": median(s_it), "inf_iter": median(i_it),
            "star_ms": median(s_ms), "inf_ms": median(i_ms),
            "win": sum(1 for a, b in zip(s_it, i_it) if b < a),
            "tie": sum(1 for a, b in zip(s_it, i_it) if b == a),
            "loss": sum(1 for a, b in zip(s_it, i_it) if b > a),
            "pairs": [(s, star_hit[s], inf_hit[s]) for s in common],
        })
    return stats


def plot(stats, path):
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
    ax1, ax2, ax3 = axes
    colors = {ALGO_STAR: "#4C82B8", ALGO_INFORMED: "#C0392B"}
    markers = {ALGO_STAR: "o", ALGO_INFORMED: "s"}

    # ---- (a) 配对耗时 ----
    for algo, key in ((ALGO_STAR, "star_ms"), (ALGO_INFORMED, "inf_ms")):
        pts = [(s["threshold"], s[key]) for s in stats if s["n_paired"] > 0]
        ax1.plot([p[0] for p in pts], [p[1] for p in pts],
                 marker=markers[algo], color=colors[algo], linewidth=2.2,
                 markersize=7, label=algo)
    ax1.set_xlabel("Target path cost threshold (mm)")
    ax1.set_ylabel("Paired median time (ms)")
    ax1.set_title("(a) Time, paired seeds only", fontsize=12)
    ax1.invert_xaxis()
    ax1.set_ylim(0, max(s["star_ms"] for s in stats if s["n_paired"] > 0) * 1.18)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=9, loc="upper right")

    # ---- (b) 配对迭代 ----
    for algo, key in ((ALGO_STAR, "star_iter"), (ALGO_INFORMED, "inf_iter")):
        pts = [(s["threshold"], s[key]) for s in stats if s["n_paired"] > 0]
        ax2.plot([p[0] for p in pts], [p[1] for p in pts],
                 marker=markers[algo], color=colors[algo], linewidth=2.2,
                 markersize=7, label=algo)
    ax2.set_xlabel("Target path cost threshold (mm)")
    ax2.set_ylabel("Paired median iterations")
    ax2.set_title("(b) Iterations, paired seeds only", fontsize=12)
    ax2.invert_xaxis()
    ax2.set_ylim(0, max(s["star_iter"] for s in stats if s["n_paired"] > 0) * 1.18)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9, loc="upper right")

    # 在每个阈值处标出配对样本量，放在 Informed 点下方
    for s in stats:
        if s["n_paired"] == 0:
            continue
        ax2.annotate("n=%d" % s["n_paired"], (s["threshold"], s["inf_iter"]),
                     textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8, color=colors[ALGO_INFORMED])

    # ---- (c) 全样本达成率 ----
    for algo, key in ((ALGO_STAR, "reach_star"), (ALGO_INFORMED, "reach_inf")):
        pts = [(s["threshold"], s[key]) for s in stats]
        ax3.plot([p[0] for p in pts], [p[1] for p in pts],
                 marker=markers[algo], color=colors[algo], linewidth=2.2,
                 markersize=7, label=algo)
    ax3.set_xlabel("Target path cost threshold (mm)")
    ax3.set_ylabel("Reach rate within 2000 iterations (%)")
    ax3.set_title("(c) Reach rate, all runs", fontsize=12)
    ax3.set_ylim(0, 105)
    ax3.invert_xaxis()
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=9, loc="lower left")

    fig.suptitle("Anytime Protocol on the 50-Obstacle Map: Paired Comparison "
                 "(20 runs per algorithm)", fontsize=13)
    # 图注放在坐标区下方，避免与面板标题、曲线重叠；bbox_inches="tight" 会把它纳入画面
    fig.text(0.5, -0.035,
             "Panels (a)(b): paired medians use only the seeds where both algorithms reached the threshold "
             "(non-reached runs excluded); n is marked in panel (b).\n"
             "Per-algorithm medians over their own success sets are selection-biased and are not plotted here. "
             "Panel (c) uses all 20 runs per algorithm.",
             ha="center", va="top", fontsize=9, style="italic")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("配对口径图已保存：%s" % path)


def main():
    records = load_records()
    stats = build_stats(records)

    print("=" * 78)
    print("Anytime 配对口径核对（数据来源：results/anytime_trials.csv）")
    print("=" * 78)
    print("%-8s %8s %12s %14s %14s %10s"
          % ("阈值", "配对n", "RRT*耗时", "Informed耗时", "RRT*迭代", "Informed迭代"))
    print("-" * 78)
    for s in stats:
        if s["n_paired"] == 0:
            print("%-8.0f %8d %12s %14s %14s %10s"
                  % (s["threshold"], 0, "—", "—", "—", "—"))
            continue
        print("%-8.0f %8d %10.2fms %12.2fms %12.0f %10.0f"
              % (s["threshold"], s["n_paired"], s["star_ms"], s["inf_ms"],
                 s["star_iter"], s["inf_iter"]))

    target = [s for s in stats if s["threshold"] == 400.0][0]
    print("\n400 mm 阈值的逐种子原始记录（共同达成 %d 个）：" % target["n_paired"])
    print("%-10s %14s %16s %10s" % ("种子", "RRT*迭代/ms", "Informed迭代/ms", "结果"))
    for seed, a, b in target["pairs"]:
        faster = "Informed 更快" if int(b["首次达成迭代"]) < int(a["首次达成迭代"]) else (
            "并列" if int(b["首次达成迭代"]) == int(a["首次达成迭代"]) else "Informed 更慢")
        print("%-10s %7s/%-6.1f %7s/%-8.1f %10s"
              % (seed, a["首次达成迭代"], float(a["首次达成耗时_ms"]),
                 b["首次达成迭代"], float(b["首次达成耗时_ms"]), faster))
    print("\n结论：400 mm 下 Informed 在 %d/%d 个共同种子中更快，配对中位耗时 %.2f ms vs %.2f ms（%.2fx）"
          % (target["win"], target["n_paired"], target["inf_ms"], target["star_ms"],
             target["inf_ms"] / target["star_ms"]))
    print("      各自达成样本的中位数（旧图）为 %.2f ms vs %.2f ms，存在选择偏差，已弃用。"
          % (median([float(r["首次达成耗时_ms"]) for r in records[(ALGO_INFORMED, 400.0)]
                     if r["是否达到"] == "是"]),
             median([float(r["首次达成耗时_ms"]) for r in records[(ALGO_STAR, 400.0)]
                     if r["是否达到"] == "是"])))

    plot(stats, os.path.join(FIG_DIR, "anytime_threshold_paired.png"))


if __name__ == "__main__":
    main()
