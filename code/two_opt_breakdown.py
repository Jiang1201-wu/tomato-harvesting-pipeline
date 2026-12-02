# -*- coding: utf-8 -*-
"""
2-opt 结果拆解：贪心最优场景数 / 2-opt 最优场景数 / 2-opt 实际改进场景数

背景：
    上一组 2-opt 实验只报了"总路径 -2.41%、19/100 场景更优"。
    论文里还需要把三个容易混淆的数字分开写：
        A. 最近邻贪心本身就已达到欧氏最优的场景数；
        B. 施加 2-opt 之后达到欧氏最优的场景数；
        C. 2-opt 相对贪心实际产生改进（代价严格下降）的场景数。
    "最优"以暴力枚举（3~5 个目标，最多 120 种排列）为基准，仅针对欧氏距离；
    这与用 RRT 实测的 -2.41% 是两个不同口径，不能混用。

输出（新文件，不覆盖已有结果）：
    results/two_opt_breakdown_trials.csv    逐场景明细
    results/two_opt_breakdown_summary.csv   计数汇总
    results/figures/two_opt_breakdown.png   三类场景数柱状图

运行：python code/two_opt_breakdown.py
"""

import csv
import itertools
import os
import sys

import matplotlib

matplotlib.use("Agg")          # 后台出图，不弹窗
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")
sys.path.insert(0, SCRIPT_DIR)

from multi_target_harvest import START, greedy_order  # noqa: E402
from two_opt_sequence import (  # noqa: E402
    replay_scenes, build_euclid_matrix, tour_cost, two_opt,
)

TOL = 1e-6      # 浮点比较容差


def brute_force_best(mat):
    """暴力枚举全部访问顺序，返回欧氏最优代价（基座固定在首位）。"""
    n = len(mat)
    best = float("inf")
    for perm in itertools.permutations(range(1, n)):
        c = tour_cost([0] + list(perm), mat)
        if c < best:
            best = c
    return best


def main():
    print("=" * 78)
    print("2-opt 结果拆解：贪心最优 / 2-opt 最优 / 实际改进（以暴力枚举为基准）")
    print("=" * 78)

    scenes, resampled = replay_scenes()
    print("场景复现完成：%d 个（地图重采样 %d 次）" % (len(scenes), resampled))

    rows = []
    for k, sc in enumerate(scenes, 1):
        targets = sc["targets"]
        nodes = [START] + list(targets)
        mat = build_euclid_matrix(nodes)

        # 贪心顺序 -> 节点下标
        g_pts = greedy_order(START, targets)
        index_of = {(round(t[0], 9), round(t[1], 9)): i + 1 for i, t in enumerate(targets)}
        g_idx = [0] + [index_of[(round(p[0], 9), round(p[1], 9))] for p in g_pts]

        g_cost = tour_cost(g_idx, mat)
        opt_idx, opt_cost, passes = two_opt(g_idx, mat)
        best_cost = brute_force_best(mat)

        greedy_optimal = g_cost <= best_cost + TOL
        twoopt_optimal = opt_cost <= best_cost + TOL
        improved = opt_cost < g_cost - TOL

        rows.append({
            "trial": k, "n": len(targets),
            "greedy": g_cost, "twoopt": opt_cost, "optimal": best_cost,
            "greedy_optimal": greedy_optimal,
            "twoopt_optimal": twoopt_optimal,
            "improved": improved,
            "greedy_gap": (g_cost - best_cost) / best_cost * 100.0,
            "twoopt_gap": (opt_cost - best_cost) / best_cost * 100.0,
            "passes": passes,
        })

    # ---------- 计数 ----------
    total = len(rows)
    greedy_opt = sum(1 for r in rows if r["greedy_optimal"])
    twoopt_opt = sum(1 for r in rows if r["twoopt_optimal"])
    improved = sum(1 for r in rows if r["improved"])
    improved_and_optimal = sum(1 for r in rows if r["improved"] and r["twoopt_optimal"])
    improved_still_sub = sum(1 for r in rows if r["improved"] and not r["twoopt_optimal"])
    still_subopt = total - twoopt_opt
    greedy_subopt = total - greedy_opt

    mean_g = sum(r["greedy"] for r in rows) / total
    mean_o = sum(r["twoopt"] for r in rows) / total
    mean_b = sum(r["optimal"] for r in rows) / total
    mean_gap_g = sum(r["greedy_gap"] for r in rows) / total
    mean_gap_o = sum(r["twoopt_gap"] for r in rows) / total

    # ---------- 逐场景 CSV ----------
    trial_path = os.path.join(RESULT_DIR, "two_opt_breakdown_trials.csv")
    with open(trial_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["场景编号", "目标数", "贪心欧氏代价_mm", "2opt欧氏代价_mm",
                         "暴力最优_mm", "贪心是否已最优", "2opt是否最优",
                         "2opt是否改进", "贪心相对最优差距_%", "2opt相对最优差距_%",
                         "2opt轮数"])
        for r in rows:
            writer.writerow([r["trial"], r["n"], "%.2f" % r["greedy"],
                             "%.2f" % r["twoopt"], "%.2f" % r["optimal"],
                             "是" if r["greedy_optimal"] else "否",
                             "是" if r["twoopt_optimal"] else "否",
                             "是" if r["improved"] else "否",
                             "%.3f" % r["greedy_gap"], "%.3f" % r["twoopt_gap"],
                             r["passes"]])
    print("逐场景明细已保存：%s" % trial_path)

    # ---------- 汇总 CSV ----------
    sum_path = os.path.join(RESULT_DIR, "two_opt_breakdown_summary.csv")
    with open(sum_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["指标", "数值", "占比_%"])
        writer.writerow(["场景总数", total, "100.0"])
        writer.writerow(["贪心本身已达欧氏最优", greedy_opt, "%.1f" % (greedy_opt / total * 100.0)])
        writer.writerow(["贪心未达最优", greedy_subopt, "%.1f" % (greedy_subopt / total * 100.0)])
        writer.writerow(["2-opt后达到欧氏最优", twoopt_opt, "%.1f" % (twoopt_opt / total * 100.0)])
        writer.writerow(["2-opt后仍非最优", still_subopt, "%.1f" % (still_subopt / total * 100.0)])
        writer.writerow(["2-opt实际产生改进", improved, "%.1f" % (improved / total * 100.0)])
        writer.writerow(["其中改进后达到最优", improved_and_optimal,
                         "%.1f" % (improved_and_optimal / total * 100.0)])
        writer.writerow(["其中改进后仍非最优", improved_still_sub,
                         "%.1f" % (improved_still_sub / total * 100.0)])
        writer.writerow(["贪心平均欧氏代价_mm", "%.2f" % mean_g, ""])
        writer.writerow(["2-opt平均欧氏代价_mm", "%.2f" % mean_o, ""])
        writer.writerow(["暴力最优平均代价_mm", "%.2f" % mean_b, ""])
        writer.writerow(["贪心相对最优平均差距_%", "%.3f" % mean_gap_g, ""])
        writer.writerow(["2-opt相对最优平均差距_%", "%.3f" % mean_gap_o, ""])
    print("计数汇总已保存：%s" % sum_path)

    # ---------- 终端 ----------
    print("\n================== 欧氏距离口径下的计数 ==================")
    print("场景总数                    : %d" % total)
    print("A. 贪心本身已达最优          : %d / %d（%.1f%%）"
          % (greedy_opt, total, greedy_opt / total * 100.0))
    print("B. 2-opt 之后达到最优        : %d / %d（%.1f%%）"
          % (twoopt_opt, total, twoopt_opt / total * 100.0))
    print("C. 2-opt 实际产生改进        : %d / %d（%.1f%%）"
          % (improved, total, improved / total * 100.0))
    print("   C 中改进后达到最优        : %d" % improved_and_optimal)
    print("   C 中改进后仍非最优        : %d" % improved_still_sub)
    print("   B 之后仍非最优            : %d" % still_subopt)
    print("-" * 58)
    print("平均欧氏代价：贪心 %.2f mm，2-opt %.2f mm，最优 %.2f mm"
          % (mean_g, mean_o, mean_b))
    print("平均相对最优差距：贪心 %.3f%%，2-opt %.3f%%" % (mean_gap_g, mean_gap_o))
    print("==========================================================")
    print("注意：以上均为欧氏距离口径；论文中 -2.41%% 是 RRT 实测口径，两者不可混用。")

    # ---------- 图 ----------
    plot_counts([("Greedy already\noptimal", greedy_opt),
                 ("2-opt reaches\noptimum", twoopt_opt),
                 ("2-opt actually\nimproves", improved)],
                total, os.path.join(FIG_DIR, "two_opt_breakdown.png"))


def plot_counts(items, total, path):
    """三类场景数柱状图（占全部场景的百分比同时标注）。"""
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "font.size": 7.0, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "in", "ytick.direction": "in",
        "grid.linewidth": 0.4, "grid.color": "#DCDCDC",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })

    labels = [x[0] for x in items]
    values = [x[1] for x in items]
    colors = ["#2E7D5B", "#4C82B8", "#E8A33D"]

    fig, ax = plt.subplots(figsize=(3.35, 2.5))
    x = list(range(len(items)))
    ax.bar(x, values, 0.55, color=colors, edgecolor="black", linewidth=0.8)
    for i, v in enumerate(values):
        ax.text(i, v + 0.8, "%d (%d%%)" % (v, round(v / total * 100)),
                ha="center", va="bottom", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Number of scenes (out of %d)" % total)
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("拆解图已保存：%s" % path)


if __name__ == "__main__":
    main()
