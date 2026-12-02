# -*- coding: utf-8 -*-
"""
Informed-RRT* 对照实验（论文 E 节扩展，纯 Python 仿真）

目的：
    E 节现有对比是标准 RRT（快但路径长）与 RRT*（路径短但很慢）。
    本实验在完全相同的地图上加入 Informed-RRT*：
    先像普通 RRT* 一样找到初始可行解，之后只在"以起点和终点为焦点、
    当前最优路径长度为长轴"的椭圆内采样，用有限的时间预算做定向优化，
    回答"是否存在介于两者之间的工程折中"。

参数（与 E 节 / rrt_vs_rrt_star.py 完全一致）：
    50 个圆形障碍物、步长 10 mm、迭代上限 2000、
    目标偏置 10%、重连半径 30 mm、地图与随机种子均复用 E 节设置。

口径：
    1) 同口径单次运行：三种算法使用同一张地图、同一随机种子（SEED=7），
       与论文 E 节的 475.1 mm / 405.9 mm 直接对齐；
    2) 重复运行：固定地图、换 20 个采样种子，给出耗时的中位数与波动，
       避免单次计时的偶然性（路径长度会随种子变化，故另列中位数）。

输出（新文件，不覆盖已有结果）：
    results/informed_single_run.csv     同口径单次运行明细
    results/informed_repeats.csv        20 次重复的逐次明细
    results/informed_summary.csv        汇总（中位数、均值、耗时倍数）
    results/figures/informed_rrt_star_comparison.png
    results/figures/informed_rrt_star_paths.png

运行：python code/informed_rrt_star.py
"""

import csv
import math
import os
import random
import sys
import time

import matplotlib

matplotlib.use("Agg")          # 后台出图，不弹窗
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")
sys.path.insert(0, SCRIPT_DIR)

# 复用 E 节脚本：地图生成、RRT、RRT* 与全部参数，保证同口径
from rrt_vs_rrt_star import (  # noqa: E402
    SEED, START, GOAL, MAP_XMIN, MAP_XMAX, MAP_YMIN, MAP_YMAX,
    STEP, MAX_ITER, GOAL_BIAS, REWIRE_RADIUS,
    dist, point_free, segment_free, steer, nearest_index, path_length,
    generate_environment, rrt_plan, rrt_star_plan,
)

REPEATS = 20                   # 重复运行次数（固定地图，换采样种子）

ALGO_RRT = "RRT"
ALGO_STAR = "RRT*"
ALGO_INFORMED = "Informed-RRT*"
ALGOS = [ALGO_RRT, ALGO_STAR, ALGO_INFORMED]


# ============================ 1. 椭圆约束采样 ============================
def informed_sample(c_best, rng):
    """
    在椭圆内均匀采样（Gammell 等人的标准做法）：
        椭圆以 START、GOAL 为焦点，长轴 = 当前最优代价 c_best，
        短轴 = sqrt(c_best² - c_min²)，c_min 为起终点直线距离。
    尚未找到可行解时退化为全图均匀采样。
    """
    c_min = dist(START, GOAL)
    if not math.isfinite(c_best) or c_best <= c_min:
        return (rng.uniform(MAP_XMIN, MAP_XMAX), rng.uniform(MAP_YMIN, MAP_YMAX))

    a = c_best / 2.0                                    # 半长轴
    b = math.sqrt(max(c_best * c_best - c_min * c_min, 0.0)) / 2.0   # 半短轴
    cx = (START[0] + GOAL[0]) / 2.0
    cy = (START[1] + GOAL[1]) / 2.0

    # 单位圆内均匀采样，再拉伸到椭圆，最后旋转到起终点连线方向
    theta = rng.uniform(0.0, 2.0 * math.pi)
    rr = math.sqrt(rng.random())
    ex = rr * math.cos(theta) * a
    ey = rr * math.sin(theta) * b
    ang = math.atan2(GOAL[1] - START[1], GOAL[0] - START[0])
    ca, sa = math.cos(ang), math.sin(ang)
    return (cx + ex * ca - ey * sa, cy + ex * sa + ey * ca)


# ============================ 2. Informed-RRT* ============================
def informed_rrt_star(obstacles, rng):
    """
    先按标准 RRT* 扩展，一旦找到初始解就把采样限制在当前最优椭圆内，
    继续 Choose Parent / Rewire，直到迭代上限。
    nodes 元素：(x, y, parent_index, cost)。
    返回 (nodes, path, iterations, best_cost)。
    """
    nodes = [(START[0], START[1], -1, 0.0)]
    c_best = float("inf")
    best_idx = -1

    for it in range(1, MAX_ITER + 1):
        # ---------- 采样：有解后改用椭圆约束 ----------
        if rng.random() < GOAL_BIAS:
            q_rand = GOAL
        else:
            q_rand = informed_sample(c_best, rng)

        i_near = nearest_index(nodes, q_rand)
        q_new = steer((nodes[i_near][0], nodes[i_near][1]), q_rand, STEP)

        if dist((nodes[i_near][0], nodes[i_near][1]), q_new) < 1e-9:
            continue
        if not point_free(q_new, obstacles):
            continue
        if not segment_free((nodes[i_near][0], nodes[i_near][1]), q_new, obstacles):
            continue

        # ---------- Choose Parent ----------
        parent = i_near
        best_cost = nodes[i_near][3] + dist((nodes[i_near][0], nodes[i_near][1]), q_new)
        for i, n in enumerate(nodes):
            if math.hypot(n[0] - q_new[0], n[1] - q_new[1]) > REWIRE_RADIUS:
                continue
            c = n[3] + dist((n[0], n[1]), q_new)
            if c < best_cost and segment_free((n[0], n[1]), q_new, obstacles):
                parent, best_cost = i, c

        nodes.append((q_new[0], q_new[1], parent, best_cost))
        new_idx = len(nodes) - 1

        # ---------- Rewire ----------
        for i, n in enumerate(nodes[:-1]):
            if math.hypot(n[0] - q_new[0], n[1] - q_new[1]) > REWIRE_RADIUS:
                continue
            if n[2] == new_idx:
                continue
            c = best_cost + dist(q_new, (n[0], n[1]))
            if c < n[3] and segment_free(q_new, (n[0], n[1]), obstacles):
                nodes[i] = (n[0], n[1], new_idx, c)

        # ---------- 有新解就收窄椭圆 ----------
        d_goal = dist(q_new, GOAL)
        if d_goal <= REWIRE_RADIUS and segment_free(q_new, GOAL, obstacles):
            total = best_cost + d_goal
            if total < c_best:
                c_best, best_idx = total, new_idx

    # ---------- 结束后在全树中选最优目标连接（与 E 节 RRT* 口径一致） ----------
    best_total, best_idx = float("inf"), -1
    for i, n in enumerate(nodes):
        d = math.hypot(n[0] - GOAL[0], n[1] - GOAL[1])
        if d <= REWIRE_RADIUS and segment_free((n[0], n[1]), GOAL, obstacles):
            total = n[3] + d
            if total < best_total:
                best_total, best_idx = total, i

    if best_idx < 0:
        return nodes, None, MAX_ITER, float("inf")

    nodes.append((GOAL[0], GOAL[1], best_idx, best_total))

    path = []
    idx = len(nodes) - 1
    while idx != -1:
        path.append((nodes[idx][0], nodes[idx][1]))
        idx = nodes[idx][2]
    return nodes, path[::-1], MAX_ITER, best_total


# ============================ 3. 运行与统计 ============================
def run_once(algo, obstacles, seed):
    """按算法名跑一次，返回路径长度、节点数、耗时等。"""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    if algo == ALGO_RRT:
        nodes, path, iters = rrt_plan(START, GOAL, obstacles, rng)
        best_cost = path_length(path) if path else float("inf")
    elif algo == ALGO_STAR:
        nodes, path, iters = rrt_star_plan(START, GOAL, obstacles, rng)
        best_cost = path_length(path) if path else float("inf")
    else:
        nodes, path, iters, best_cost = informed_rrt_star(obstacles, rng)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "algo": algo,
        "seed": seed,
        "success": path is not None,
        "length": path_length(path) if path else None,
        "nodes": len(nodes),
        "time_ms": elapsed_ms,
        "iters": iters,
        "path": path,
    }


def med(values):
    """中位数（用于耗时这种长尾分布）。"""
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def avg(values):
    return sum(values) / len(values) if values else 0.0


# ============================ 4. 导出 ============================
def save_rows_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["算法", "随机种子", "是否成功", "路径长度_mm",
                         "搜索树节点数", "耗时_ms", "迭代次数"])
        for r in rows:
            writer.writerow([r["algo"], r["seed"], "是" if r["success"] else "否",
                             "%.2f" % r["length"] if r["length"] is not None else "",
                             r["nodes"], "%.2f" % r["time_ms"], r["iters"]])
    print("明细已保存：%s" % path)


def save_summary_csv(summary, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["算法", "样本数", "路径长度中位数_mm", "路径长度均值_mm",
                         "节点数中位数", "耗时中位数_ms", "耗时均值_ms", "耗时标准差_ms",
                         "相对RRT*耗时倍数", "相对RRT耗时倍数"])
        for algo in ALGOS:
            s = summary[algo]
            writer.writerow([algo, s["n"],
                             "%.2f" % s["median_len"], "%.2f" % s["mean_len"],
                             s["median_nodes"], "%.2f" % s["median_time"],
                             "%.2f" % s["mean_time"], "%.2f" % s["std_time"],
                             "%.2f" % s["ratio_star"], "%.2f" % s["ratio_rrt"]])
    print("汇总已保存：%s" % path)


# ============================ 5. 绘图（英文标注，IEEE 风格） ============================
def plot_comparison(single, path):
    """左：路径长度；中：搜索树节点数；右：耗时（对数轴）。"""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    names = ["RRT", "RRT*", "Informed-\nRRT*"]
    colors = ["#E8A33D", "#4C82B8", "#2E7D5B"]
    x = list(range(3))

    lengths = [single[ALGO_RRT]["length"], single[ALGO_STAR]["length"],
               single[ALGO_INFORMED]["length"]]
    nodes = [single[ALGO_RRT]["nodes"], single[ALGO_STAR]["nodes"],
             single[ALGO_INFORMED]["nodes"]]
    times = [single[ALGO_RRT]["time_ms"], single[ALGO_STAR]["time_ms"],
             single[ALGO_INFORMED]["time_ms"]]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    axes[0].bar(x, lengths, 0.55, color=colors, edgecolor="black", linewidth=0.7)
    for i, v in enumerate(lengths):
        axes[0].text(i, v, "%.1f" % v, ha="center", va="bottom", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Path length (mm)")
    axes[0].set_title("(a) Path length")
    axes[0].set_ylim(0, max(lengths) * 1.15)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, nodes, 0.55, color=colors, edgecolor="black", linewidth=0.7)
    for i, v in enumerate(nodes):
        axes[1].text(i, v, "%d" % v, ha="center", va="bottom", fontsize=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("Tree nodes")
    axes[1].set_title("(b) Search tree size")
    axes[1].set_ylim(0, max(nodes) * 1.15)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)

    axes[2].bar(x, times, 0.55, color=colors, edgecolor="black", linewidth=0.7)
    for i, v in enumerate(times):
        axes[2].text(i, v, "%.1f" % v, ha="center", va="bottom", fontsize=10)
    axes[2].set_yscale("log")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names)
    axes[2].set_ylabel("Planning time (ms, log scale)")
    axes[2].set_title("(c) Planning time")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35, which="both")

    fig.suptitle("Informed-RRT* vs RRT / RRT* on the 50-Obstacle Map "
                 "(step 10 mm, 2000 iterations)", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("对比图已保存：%s" % path)


def plot_paths(obstacles, results, path):
    """三条最终路径叠加在障碍物地图上。"""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    for ox, oy, r in obstacles:
        ax.add_patch(Circle((ox, oy), r, facecolor="green", edgecolor="darkgreen",
                            alpha=0.22, linewidth=0.7))

    styles = {
        ALGO_RRT: ("#E8A33D", "--", 2.0),
        ALGO_STAR: ("#4C82B8", "-", 2.2),
        ALGO_INFORMED: ("#C0392B", "-", 2.8),
    }
    route_handles = []
    for algo in ALGOS:
        route = results[algo]["path"]
        if not route:
            continue
        color, style, lw = styles[algo]
        handle, = ax.plot([p[0] for p in route], [p[1] for p in route], style, color=color,
                          linewidth=lw, label="%s (%.1f mm)" % (algo, results[algo]["length"]),
                          zorder=6)
        route_handles.append(handle)

    start_handle, = ax.plot(START[0], START[1], marker="^", color="black", markersize=13,
                            linestyle="None", label="Start", zorder=7)
    goal_handle, = ax.plot(GOAL[0], GOAL[1], marker="*", color="gold", markeredgecolor="black",
                           markersize=18, linestyle="None", label="Goal", zorder=7)

    # 用矩形代理表示障碍物，避免大圆的图例手柄撑破图例框
    obstacle_proxy = Patch(facecolor="green", edgecolor="darkgreen", alpha=0.25,
                           label="Obstacle (foliage)")
    ax.legend(handles=[obstacle_proxy] + route_handles + [start_handle, goal_handle],
              loc="upper right", fontsize=10, framealpha=0.95)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(MAP_XMIN, MAP_XMAX)
    ax.set_ylim(MAP_YMIN, MAP_YMAX)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title("Final Paths on the 50-Obstacle Map", fontsize=14)
    ax.grid(True, linestyle="--", color="#CCCCCC", alpha=0.6)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("路径图已保存：%s" % path)


# ============================ 6. 主流程 ============================
def main():
    obstacles, attempts = generate_environment(random.Random(SEED))
    print("=" * 78)
    print("Informed-RRT* 对照实验（地图与 E 节一致：%d 障碍物，生成尝试 %d 次）"
          % (len(obstacles), attempts))
    print("参数：步长 %.0f mm，迭代上限 %d，目标偏置 %.0f%%，重连半径 %.0f mm"
          % (STEP, MAX_ITER, GOAL_BIAS * 100, REWIRE_RADIUS))
    print("=" * 78)

    # 单次运行同时保留最终路径，供画图使用
    single = {}
    print("\n[1] 同口径单次运行（seed=%d）" % SEED)
    print("%-16s %12s %10s %12s %10s" % ("算法", "路径长度(mm)", "节点数", "耗时(ms)", "迭代次数"))
    for algo in ALGOS:
        rec = run_once(algo, obstacles, SEED)
        single[algo] = rec
        print("%-16s %12s %10d %12.2f %10d"
              % (algo,
                 "%.2f" % rec["length"] if rec["length"] is not None else "失败",
                 rec["nodes"], rec["time_ms"], rec["iters"]))

    # ---------- 2) 重复运行（固定地图，换采样种子） ----------
    print("\n[2] 重复运行 %d 次（固定地图，采样种子不同）" % REPEATS)
    rows = []
    for k in range(1, REPEATS + 1):
        seed = 1000 + k
        for algo in ALGOS:
            rec = run_once(algo, obstacles, seed)
            rows.append(rec)

    summary = {}
    for algo in ALGOS:
        recs = [r for r in rows if r["algo"] == algo and r["success"]]
        if not recs:
            summary[algo] = dict(n=0, median_len=0, mean_len=0, median_nodes=0,
                                 median_time=0, mean_time=0, std_time=0,
                                 ratio_star=0, ratio_rrt=0)
            continue
        lens = [r["length"] for r in recs]
        times = [r["time_ms"] for r in recs]
        summary[algo] = {
            "n": len(recs),
            "median_len": med(lens),
            "mean_len": avg(lens),
            "median_nodes": med([r["nodes"] for r in recs]),
            "median_time": med(times),
            "mean_time": avg(times),
            "std_time": math.sqrt(sum((t - avg(times)) ** 2 for t in times) / len(times)),
        }

    star_time = summary[ALGO_STAR]["median_time"] or 1.0
    rrt_time = summary[ALGO_RRT]["median_time"] or 1.0
    for algo in ALGOS:
        summary[algo]["ratio_star"] = summary[algo]["median_time"] / star_time
        summary[algo]["ratio_rrt"] = summary[algo]["median_time"] / rrt_time

    save_rows_csv(rows, os.path.join(RESULT_DIR, "informed_repeats.csv"))
    save_summary_csv(summary, os.path.join(RESULT_DIR, "informed_summary.csv"))
    save_rows_csv([single[a] for a in ALGOS],
                  os.path.join(RESULT_DIR, "informed_single_run.csv"))

    # ---------- 3) 终端汇总 ----------
    print("%-16s %12s %12s %14s %14s"
          % ("算法", "长度中位数", "节点中位数", "耗时中位数(ms)", "相对RRT*耗时"))
    print("-" * 74)
    for algo in ALGOS:
        s = summary[algo]
        print("%-16s %12.2f %12d %14.2f %13.2fx"
              % (algo, s["median_len"], s["median_nodes"], s["median_time"], s["ratio_star"]))
    print("-" * 74)
    print("说明：单次运行用于与 E 节 475.1 / 405.9 mm 对齐；")
    print("      重复运行给出耗时中位数，避免单次计时偶然性。")

    # ---------- 4) 图 ----------
    plot_comparison(single, os.path.join(FIG_DIR, "informed_rrt_star_comparison.png"))
    plot_paths(obstacles, single, os.path.join(FIG_DIR, "informed_rrt_star_paths.png"))


if __name__ == "__main__":
    main()
