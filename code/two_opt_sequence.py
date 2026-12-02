# -*- coding: utf-8 -*-
"""
2-opt 序列优化实验（论文 G 节扩展，纯 Python 仿真）

目的：
    G 节已有"输入顺序 vs 最近邻贪心"的对比。贪心只是启发式，不是全局最优，
    本实验在同一批 100 个多目标场景上做 2-opt 边交换，量化序列优化还剩多少空间。

做法：
    1. 完整复现 multi_target_harvest.py 的 100 个场景（同一随机种子与重采样逻辑），
       因此最近邻贪心基线与 1338.6 mm 完全一致；
    2. 以目标间欧氏距离为边代价（0 号节点为基座），对贪心顺序做 2-opt 局部搜索：
       反复尝试反转一段子路径，只要有改进就接受，直到一轮无改进；
    3. 把优化后的顺序交给与基线完全相同的"逐段 RRT 单次规划"执行，
       统计总路径长度、总规划时间、单目标平均到达时间；
    4. 到达时间 = 规划时间 + 路径长度 / 末端速度（与 G 节一致，100 mm/s）。

输出（新文件，不覆盖已有结果）：
    results/two_opt_trials.csv
    results/two_opt_summary.csv
    results/figures/two_opt_comparison.png
    results/figures/two_opt_routes.png

运行：python code/two_opt_sequence.py
"""

import csv
import os
import random
import sys

import matplotlib

matplotlib.use("Agg")          # 后台出图，不弹窗
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")
sys.path.insert(0, SCRIPT_DIR)

# 复用 G 节脚本：场景生成、贪心顺序、逐段 RRT 规划，保证与已有实验同口径
from multi_target_harvest import (  # noqa: E402
    SEED, START, TRIALS, SPEED,
    generate_map, greedy_order, run_sequence, dist, mean, std,
)

STRATEGY_GREEDY = "最近邻贪心"
STRATEGY_2OPT = "2-opt 优化"
MAX_PASSES = 50               # 2-opt 最大轮数（目标只有 3~5 个，通常几轮即收敛）


# ============================ 1. 2-opt 局部搜索 ============================
def build_euclid_matrix(nodes):
    """节点 0 为基座，1..n 为目标；返回两两欧氏距离矩阵。"""
    n = len(nodes)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                mat[i][j] = dist(nodes[i], nodes[j])
    return mat


def tour_cost(seq, mat):
    """按访问顺序累加边代价（开放路径，基座固定在首位）。"""
    return sum(mat[seq[i]][seq[i + 1]] for i in range(len(seq) - 1))


def two_opt(order, mat, max_passes=MAX_PASSES):
    """
    2-opt：反转 order[i+1 .. j] 这一段，若总代价下降就接受。
    起点固定在第 0 位，不参与反转；返回 (最优顺序, 欧氏代价, 迭代轮数)。
    """
    best = list(order)
    best_cost = tour_cost(best, mat)
    passes = 0
    while passes < max_passes:
        passes += 1
        improved = False
        for i in range(len(best) - 2):
            for j in range(i + 2, len(best)):
                cand = best[:i + 1] + best[i + 1:j + 1][::-1] + best[j + 1:]
                c = tour_cost(cand, mat)
                if c + 1e-9 < best_cost:
                    best, best_cost = cand, c
                    improved = True
        if not improved:
            break
    return best, best_cost, passes


# ============================ 2. 场景复现 ============================
def replay_scenes():
    """
    按 multi_target_harvest.main 的完全相同规则复现 100 个场景：
    同种子生成地图、同重采样逻辑跳过失败场景、同种子逐段规划贪心路线。
    """
    scenes = []
    attempt = 0
    resampled = 0
    while len(scenes) < TRIALS:
        attempt += 1
        scene = generate_map(random.Random(SEED + 7919 * attempt))
        if scene is None:
            resampled += 1
            continue
        obstacles, targets = scene
        seed = SEED + 5000 + attempt
        g = run_sequence(greedy_order(START, targets), obstacles, random.Random(seed))
        o = run_sequence(targets, obstacles, random.Random(seed))
        if g is None or o is None:
            resampled += 1
            continue
        scenes.append({
            "attempt": attempt,
            "seed": seed,
            "obstacles": obstacles,
            "targets": targets,
            "greedy": g,
        })
    return scenes, resampled


# ============================ 3. 导出 ============================
def save_trials_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["试验编号", "目标数",
                         "贪心_总路径_mm", "2opt_总路径_mm", "路径缩短率_%",
                         "贪心_单目标平均到达_s", "2opt_单目标平均到达_s",
                         "贪心_欧氏序长_mm", "2opt_欧氏序长_mm", "欧氏缩短率_%",
                         "2opt更短", "2opt轮数"])
        for r in rows:
            writer.writerow([r["trial"], r["n"],
                             "%.2f" % r["g_len"], "%.2f" % r["opt_len"],
                             "%.2f" % r["gain"], "%.4f" % r["g_avg"],
                             "%.4f" % r["opt_avg"], "%.2f" % r["g_euclid"],
                             "%.2f" % r["opt_euclid"], "%.2f" % r["euclid_gain"],
                             "是" if r["opt_len"] < r["g_len"] else "否", r["passes"]])
    print("逐次明细已保存：%s" % path)


def save_summary_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["策略", "总路径长度均值_mm", "总路径长度标准差_mm",
                         "总规划时间均值_s", "单目标平均到达时间_s",
                         "单目标平均到达时间标准差_s"])
        for r in rows:
            writer.writerow([r["strategy"], "%.2f" % r["mean_len"], "%.2f" % r["std_len"],
                             "%.6f" % r["mean_plan"], "%.4f" % r["mean_avg"],
                             "%.4f" % r["std_avg"]])
    print("汇总已保存：%s" % path)


# ============================ 4. 绘图（英文标注，IEEE 风格） ============================
def plot_comparison(greedy_records, opt_records, path):
    """左：总路径长度；右：单目标平均到达时间。"""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    g_len = [r["total_len"] for r in greedy_records]
    o_len = [r["total_len"] for r in opt_records]
    g_avg = [r["avg_arrival"] for r in greedy_records]
    o_avg = [r["avg_arrival"] for r in opt_records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    width = 0.36
    x = [0, 1]

    ax1.bar([i - width / 2 for i in x], [mean(g_len), mean(o_len)], width,
            yerr=[std(g_len), std(o_len)], capsize=5,
            color=["#E8A33D", "#2E7D5B"], edgecolor="black", linewidth=0.8)
    for i, vals in enumerate((g_len, o_len)):
        ax1.text(i, mean(vals) + std(vals) + 30, "%.1f" % mean(vals),
                 ha="center", va="bottom", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Nearest-neighbor greedy", "2-opt optimized"], fontsize=10)
    ax1.set_ylabel("Total path length (mm)")
    ax1.set_title("(a) Total path length")
    ax1.set_ylim(0, max(mean(g_len) + std(g_len), mean(o_len) + std(o_len)) * 1.15)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax2.bar([i - width / 2 for i in x], [mean(g_avg), mean(o_avg)], width,
            yerr=[std(g_avg), std(o_avg)], capsize=5,
            color=["#E8A33D", "#2E7D5B"], edgecolor="black", linewidth=0.8)
    for i, vals in enumerate((g_avg, o_avg)):
        ax2.text(i, mean(vals) + std(vals) + 0.06, "%.2f" % mean(vals),
                 ha="center", va="bottom", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Nearest-neighbor greedy", "2-opt optimized"], fontsize=10)
    ax2.set_ylabel("Average arrival time per target (s)")
    ax2.set_title("(b) Average arrival time (speed = %.0f mm/s)" % SPEED)
    ax2.set_ylim(0, max(mean(g_avg) + std(g_avg), mean(o_avg) + std(o_avg)) * 1.16)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    len_gain = (mean(g_len) - mean(o_len)) / mean(g_len) * 100.0
    avg_gain = (mean(g_avg) - mean(o_avg)) / mean(g_avg) * 100.0
    fig.suptitle("2-opt Sequence Optimization over %d Random Scenes: "
                 "length -%.1f%%, arrival time -%.1f%%"
                 % (len(g_len), len_gain, avg_gain), fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("对比图已保存：%s" % path)


def plot_routes(obstacles, targets, greedy_order_pts, opt_order, greedy_len, opt_len, path):
    """
    单场景示例：用直箭头表示访问次序（长度由逐段 RRT 实测，见标题），
    避免把 RRT 的绕行折线画在一起导致互相遮挡。
    """
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.4))
    panels = [
        (axes[0], greedy_order_pts, "#E8A33D",
         "(a) Nearest-neighbor greedy (%.1f mm)" % greedy_len),
        (axes[1], opt_order, "#2E7D5B",
         "(b) 2-opt optimized (%.1f mm)" % opt_len),
    ]

    for ax, order, color, title in panels:
        for i, (ox, oy, r) in enumerate(obstacles):
            ax.add_patch(plt.Circle((ox, oy), r, facecolor="green", edgecolor="darkgreen",
                                    alpha=0.22, linewidth=0.9,
                                    label="Foliage obstacle" if i == 0 else None))

        # 访问次序：起点 -> 第 1 个目标 -> ... -> 第 n 个目标
        pts = [START] + list(order)
        for a, b in zip(pts[:-1], pts[1:]):
            ax.annotate("", xy=b, xytext=a,
                        arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.0,
                                        shrinkA=9, shrinkB=9, mutation_scale=18),
                        zorder=6)

        ranks = {(round(p[0], 9), round(p[1], 9)): k + 1 for k, p in enumerate(order)}
        for idx, t in enumerate(targets, 1):
            ax.plot(t[0], t[1], marker="o", color="#5B8C2A", markersize=11,
                    markeredgecolor="black", linestyle="None", zorder=8)
            visit = ranks[(round(t[0], 9), round(t[1], 9))]
            ax.text(t[0] + 14, t[1] + 14, "T%d (#%d)" % (idx, visit),
                    fontsize=10, zorder=9)

        start_handle, = ax.plot(START[0], START[1], marker="^", color="black", markersize=13,
                                linestyle="None", label="Start", zorder=9)
        obstacle_proxy = Patch(facecolor="green", edgecolor="darkgreen", alpha=0.25,
                               label="Foliage obstacle")
        ax.legend(handles=[obstacle_proxy, start_handle], loc="lower right",
                  fontsize=9, framealpha=0.95)

        ax.set_xlim(-30, 830)
        ax.set_ylim(-30, 630)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_title(title, fontsize=12)
        ax.grid(True, linestyle="--", color="#CCCCCC", alpha=0.6)

    fig.suptitle("Harvesting Visit Order: Greedy vs 2-opt (%d Targets, Same Scene)"
                 % len(targets), fontsize=13)
    fig.text(0.5, 0.01,
             "Arrows indicate visit order only; reported lengths are measured by the same RRT planner.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("路线示例图已保存：%s" % path)


# ============================ 5. 主流程 ============================
def main():
    print("=" * 78)
    print("2-opt 序列优化实验：复现 %d 个多目标场景并做 2-opt 局部搜索" % TRIALS)
    print("=" * 78)

    scenes, resampled = replay_scenes()
    print("场景复现完成：%d 个（地图重采样 %d 次）" % (len(scenes), resampled))

    rows = []
    greedy_records = []
    opt_records = []
    candidates = []

    for idx, sc in enumerate(scenes, 1):
        obstacles, targets, g = sc["obstacles"], sc["targets"], sc["greedy"]

        # 节点 0 = 基座，1..n = 目标（保持 generate_map 的原始顺序）
        nodes = [START] + list(targets)
        mat = build_euclid_matrix(nodes)

        # 贪心顺序映射成节点下标（贪心在坐标层面选点）
        greedy_order_pts = greedy_order(START, targets)
        index_of = {(round(t[0], 9), round(t[1], 9)): k + 1 for k, t in enumerate(targets)}
        greedy_idx = [0] + [index_of[(round(p[0], 9), round(p[1], 9))] for p in greedy_order_pts]

        opt_idx, opt_euclid, passes = two_opt(greedy_idx, mat)
        opt_order = [targets[k - 1] for k in opt_idx[1:]]

        # 用与基线完全相同的逐段 RRT 规划协议执行优化后的顺序
        opt = run_sequence(opt_order, obstacles, random.Random(sc["seed"]))
        if opt is None:
            continue

        g_len, o_len = g["total_len"], opt["total_len"]
        rows.append({
            "trial": sc["attempt"], "n": len(targets),
            "g_len": g_len, "opt_len": o_len,
            "gain": (g_len - o_len) / g_len * 100.0,
            "g_avg": g["avg_arrival"], "opt_avg": opt["avg_arrival"],
            "g_euclid": tour_cost(greedy_idx, mat), "opt_euclid": opt_euclid,
            "euclid_gain": (tour_cost(greedy_idx, mat) - opt_euclid) / tour_cost(greedy_idx, mat) * 100.0,
            "passes": passes,
        })
        greedy_records.append(g)
        opt_records.append(opt)
        candidates.append((obstacles, targets, greedy_order_pts, opt_order,
                           g_len, o_len, rows[-1]["gain"]))

        if idx % 20 == 0:
            print("  已完成 %d / %d 个场景" % (idx, len(scenes)))

    # ---------- 汇总 ----------
    def build_row(strategy, records):
        return {
            "strategy": strategy,
            "mean_len": mean([r["total_len"] for r in records]),
            "std_len": std([r["total_len"] for r in records]),
            "mean_plan": mean([r["total_plan"] for r in records]),
            "mean_avg": mean([r["avg_arrival"] for r in records]),
            "std_avg": std([r["avg_arrival"] for r in records]),
        }

    summary = [build_row(STRATEGY_GREEDY, greedy_records),
               build_row(STRATEGY_2OPT, opt_records)]
    save_trials_csv(rows, os.path.join(RESULT_DIR, "two_opt_trials.csv"))
    save_summary_csv(summary, os.path.join(RESULT_DIR, "two_opt_summary.csv"))

    # ---------- 终端汇总 ----------
    g_len, o_len = summary[0]["mean_len"], summary[1]["mean_len"]
    g_plan, o_plan = summary[0]["mean_plan"], summary[1]["mean_plan"]
    g_avg, o_avg = summary[0]["mean_avg"], summary[1]["mean_avg"]
    wins = sum(1 for r in rows if r["opt_len"] < r["g_len"])
    mean_euclid_gain = mean([r["euclid_gain"] for r in rows])
    mean_passes = mean([r["passes"] for r in rows])

    print("\n================== 2-opt vs 最近邻贪心（%d 个场景）==================" % len(rows))
    print("%-18s %16s %16s" % ("指标", STRATEGY_GREEDY, STRATEGY_2OPT))
    print("%-18s %16.2f %16.2f" % ("总路径长度(mm)", g_len, o_len))
    print("%-18s %16.6f %16.6f" % ("总规划时间(s)", g_plan, o_plan))
    print("%-18s %16.4f %16.4f" % ("单目标平均到达(s)", g_avg, o_avg))
    print("-" * 54)
    print("总路径缩短            : %.2f %%" % ((g_len - o_len) / g_len * 100.0))
    print("单目标到达时间缩短    : %.2f %%" % ((g_avg - o_avg) / g_avg * 100.0))
    print("欧氏序列长度缩短      : %.2f %%（2-opt 直接优化的目标本身）" % mean_euclid_gain)
    print("2-opt 优于贪心的场景  : %d / %d（%.1f%%）"
          % (wins, len(rows), wins / len(rows) * 100.0))
    print("2-opt 平均收敛轮数    : %.2f" % mean_passes)
    print("============================================================")

    # ---------- 图 ----------
    plot_comparison(greedy_records, opt_records,
                    os.path.join(FIG_DIR, "two_opt_comparison.png"))
    # 示例取"缩短率最接近平均值"的场景，避免挑极端个例
    mean_gain = mean([r["gain"] for r in rows])
    example = min(candidates, key=lambda e: abs(e[6] - mean_gain))
    plot_routes(example[0], example[1], example[2], example[3], example[4], example[5],
                os.path.join(FIG_DIR, "two_opt_routes.png"))

if __name__ == "__main__":
    main()
