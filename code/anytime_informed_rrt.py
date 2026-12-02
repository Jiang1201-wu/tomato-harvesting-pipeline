# -*- coding: utf-8 -*-
"""
Anytime 协议对比：RRT* vs Informed-RRT*（论文 E 节补充实验）

目的：
    固定 2000 次迭代时，椭圆约束省不下时间。本实验改用 Anytime 口径：
    给定路径代价阈值，记录两种算法"首次达到该代价"所需的迭代次数与耗时。
    这对应实际部署中的"够用即停"，也是 Informed-RRT* 的理论卖点。

协议：
    1. 地图、参数与 E 节完全一致（50 障碍物、步长 10 mm、迭代上限 2000、
       目标偏置 10%、重连半径 30 mm）；
    2. 阈值取 500 / 450 / 425 / 410 / 400 mm，逐次运行同时监测全部阈值；
    3. 每种算法换 10 个采样种子重复，统计各阈值下的达成数与中位数；
    4. "首次达到"按整次迭代结束后的最优代价判定（代价单调不增）。

输出（新文件，不覆盖已有结果）：
    results/anytime_trials.csv     逐次、逐阈值的达成记录
    results/anytime_summary.csv    各阈值的中位数汇总
    results/figures/anytime_threshold.png

运行：python code/anytime_informed_rrt.py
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")
sys.path.insert(0, SCRIPT_DIR)

from rrt_vs_rrt_star import (  # noqa: E402
    SEED, START, GOAL, MAP_XMIN, MAP_XMAX, MAP_YMIN, MAP_YMAX,
    STEP, MAX_ITER, GOAL_BIAS, REWIRE_RADIUS,
    dist, point_free, segment_free, steer, nearest_index,
    generate_environment,
)
from informed_rrt_star import informed_sample  # noqa: E402

THRESHOLDS = [500.0, 450.0, 425.0, 410.0, 400.0]   # 目标路径代价 / mm
RUNS = 20                                          # 每种算法的重复次数（计时有波动，取中位数）

ALGO_STAR = "RRT*"
ALGO_INFORMED = "Informed-RRT*"
ALGOS = [ALGO_STAR, ALGO_INFORMED]


def chain_length(nodes, idx):
    """
    沿 parent 链累加几何边长。
    注意：这里是重连后真实走过的路径长度，与 E 节最终 path_length 口径一致；
    节点里缓存的 cost 在重连后可能偏旧，不能直接当路径长度用。
    """
    total = 0.0
    while idx != -1 and nodes[idx][2] != -1:
        parent = nodes[nodes[idx][2]]
        total += math.hypot(nodes[idx][0] - parent[0], nodes[idx][1] - parent[1])
        idx = nodes[idx][2]
    return total


# ============================ 1. Anytime 运行核心 ============================
def anytime_run(obstacles, rng, thresholds, informed):
    """
    逐次扩展并持续跟踪当前最优解代价：
        - RRT* ：全图均匀采样；
        - Informed-RRT* ：有解后只在椭圆内采样。
    返回 (hits, best_cost, 已用迭代, 总耗时_ms)。
        hits: {threshold: (首次达成迭代, 首次达成耗时_ms)}
    """
    nodes = [(START[0], START[1], -1, 0.0)]
    goal_cands = []                 # 落在目标重连半径内的节点下标
    c_best = float("inf")
    hits = {}

    t0 = time.perf_counter()
    it = 0
    for it in range(1, MAX_ITER + 1):
        # ---------- 采样 ----------
        if rng.random() < GOAL_BIAS:
            q_rand = GOAL
        elif informed and math.isfinite(c_best):
            q_rand = informed_sample(c_best, rng)
        else:
            q_rand = (rng.uniform(MAP_XMIN, MAP_XMAX),
                      rng.uniform(MAP_YMIN, MAP_YMAX))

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

        if (dist(q_new, GOAL) <= REWIRE_RADIUS
                and segment_free(q_new, GOAL, obstacles)):
            goal_cands.append(new_idx)

        # ---------- Rewire ----------
        for i, n in enumerate(nodes[:-1]):
            if math.hypot(n[0] - q_new[0], n[1] - q_new[1]) > REWIRE_RADIUS:
                continue
            if n[2] == new_idx:
                continue
            c = best_cost + dist(q_new, (n[0], n[1]))
            if c < n[3] and segment_free(q_new, (n[0], n[1]), obstacles):
                nodes[i] = (n[0], n[1], new_idx, c)

        # ---------- 刷新当前最优解 ----------
        # 先按 E 节口径选出缓存代价最小的目标连接节点，再用真实几何边长计算路径长度
        if goal_cands:
            idx = min(goal_cands,
                      key=lambda i: nodes[i][3] + math.hypot(nodes[i][0] - GOAL[0],
                                                             nodes[i][1] - GOAL[1]))
            val = (chain_length(nodes, idx)
                   + math.hypot(nodes[idx][0] - GOAL[0], nodes[idx][1] - GOAL[1]))
            if val < c_best:
                c_best = val

        # ---------- 记录首次达成 ----------
        for th in thresholds:
            if th not in hits and c_best <= th + 1e-9:
                hits[th] = (it, (time.perf_counter() - t0) * 1000.0)

        if len(hits) == len(thresholds):
            break

    return hits, c_best, it, (time.perf_counter() - t0) * 1000.0


# ============================ 2. 统计与导出 ============================
def median(values):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def main():
    obstacles, attempts = generate_environment(random.Random(SEED))
    print("=" * 80)
    print("Anytime 协议：RRT* vs Informed-RRT*（同一张 %d 障碍物地图）" % len(obstacles))
    print("阈值 %s mm，每档 %d 次重复" % (THRESHOLDS, RUNS))
    print("=" * 80)

    trials = []          # 逐次记录
    for k in range(1, RUNS + 1):
        seed = 1000 + k
        for algo in ALGOS:
            hits, best_cost, used_iter, used_ms = anytime_run(
                obstacles, random.Random(seed), THRESHOLDS, algo == ALGO_INFORMED)
            for th in THRESHOLDS:
                if th in hits:
                    hit_iter, hit_ms = hits[th]
                    trials.append({"algo": algo, "seed": seed, "threshold": th,
                                   "reached": True, "hit_iter": hit_iter,
                                   "hit_ms": hit_ms, "best_cost": best_cost,
                                   "used_iter": used_iter, "used_ms": used_ms})
                else:
                    trials.append({"algo": algo, "seed": seed, "threshold": th,
                                   "reached": False, "hit_iter": None,
                                   "hit_ms": None, "best_cost": best_cost,
                                   "used_iter": used_iter, "used_ms": used_ms})
        print("  第 %2d / %d 组完成" % (k, RUNS))

    # ---------- 汇总 ----------
    summary = []
    for algo in ALGOS:
        for th in THRESHOLDS:
            rec = [r for r in trials if r["algo"] == algo and r["threshold"] == th]
            reached = [r for r in rec if r["reached"]]
            summary.append({
                "algo": algo, "threshold": th,
                "n": len(rec), "reached": len(reached),
                "median_iter": median([r["hit_iter"] for r in reached]),
                "median_ms": median([r["hit_ms"] for r in reached]),
            })

    # ---------- CSV ----------
    trial_path = os.path.join(RESULT_DIR, "anytime_trials.csv")
    with open(trial_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["算法", "随机种子", "阈值_mm", "是否达到",
                         "首次达成迭代", "首次达成耗时_ms", "最终最优代价_mm",
                         "已用迭代", "总耗时_ms"])
        for r in trials:
            writer.writerow([r["algo"], r["seed"], "%.0f" % r["threshold"],
                             "是" if r["reached"] else "否",
                             r["hit_iter"] if r["hit_iter"] is not None else "",
                             "%.2f" % r["hit_ms"] if r["hit_ms"] is not None else "",
                             "%.2f" % r["best_cost"],
                             r["used_iter"], "%.2f" % r["used_ms"]])
    print("逐次明细已保存：%s" % trial_path)

    sum_path = os.path.join(RESULT_DIR, "anytime_summary.csv")
    with open(sum_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["算法", "阈值_mm", "样本数", "达成数", "达成率_%",
                         "首次达成迭代中位数", "首次达成耗时中位数_ms",
                         "相对RRT*耗时倍数"])
        for algo in ALGOS:
            for th in THRESHOLDS:
                s = next(x for x in summary if x["algo"] == algo and x["threshold"] == th)
                ref = next(x for x in summary
                           if x["algo"] == ALGO_STAR and x["threshold"] == th)
                ratio = ""
                if s["median_ms"] and ref["median_ms"]:
                    ratio = "%.2f" % (s["median_ms"] / ref["median_ms"])
                writer.writerow([algo, "%.0f" % th, s["n"], s["reached"],
                                 "%.0f" % (s["reached"] / s["n"] * 100.0),
                                 s["median_iter"] if s["median_iter"] is not None else "",
                                 "%.2f" % s["median_ms"] if s["median_ms"] is not None else "",
                                 ratio])
    print("汇总已保存：%s" % sum_path)

    # ---------- 配对分析：只比较两种算法在同一随机种子下都达成的运行 ----------
    # 因为"达成集合"不同，直接对各算法自己的达成样本取中位数会有选择偏差，
    # 配对口径能回答"同样一局里谁先达标"。
    paired = []
    for th in THRESHOLDS:
        star = {r["seed"]: r for r in trials
                if r["algo"] == ALGO_STAR and r["threshold"] == th and r["reached"]}
        inf = {r["seed"]: r for r in trials
               if r["algo"] == ALGO_INFORMED and r["threshold"] == th and r["reached"]}
        common = sorted(set(star) & set(inf))
        if not common:
            paired.append({"threshold": th, "n": 0})
            continue
        s_it = [star[s]["hit_iter"] for s in common]
        i_it = [inf[s]["hit_iter"] for s in common]
        s_ms = [star[s]["hit_ms"] for s in common]
        i_ms = [inf[s]["hit_ms"] for s in common]
        diffs = [b - a for a, b in zip(s_it, i_it)]
        paired.append({
            "threshold": th, "n": len(common),
            "star_iter": median(s_it), "inf_iter": median(i_it),
            "star_ms": median(s_ms), "inf_ms": median(i_ms),
            "win": sum(1 for d in diffs if d < 0),
            "tie": sum(1 for d in diffs if d == 0),
            "loss": sum(1 for d in diffs if d > 0),
            "median_iter_diff": median(diffs),
        })

    paired_path = os.path.join(RESULT_DIR, "anytime_paired_summary.csv")
    with open(paired_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["阈值_mm", "共同达成次数", "RRT*迭代中位数", "Informed迭代中位数",
                         "RRT*耗时中位数_ms", "Informed耗时中位数_ms",
                         "Informed更快次数", "并列", "Informed更慢次数", "配对迭代差中位数"])
        for p in paired:
            if p["n"] == 0:
                writer.writerow(["%.0f" % p["threshold"], 0, "", "", "", "", "", "", "", ""])
                continue
            writer.writerow(["%.0f" % p["threshold"], p["n"],
                             "%.0f" % p["star_iter"], "%.0f" % p["inf_iter"],
                             "%.2f" % p["star_ms"], "%.2f" % p["inf_ms"],
                             p["win"], p["tie"], p["loss"],
                             "%.0f" % p["median_iter_diff"]])
    print("配对汇总已保存：%s" % paired_path)

    # ---------- 终端表 ----------
    print("\n================== Anytime 达成情况 ==================")
    print("%-8s %-16s %8s %10s %14s %14s %10s"
          % ("阈值(mm)", "算法", "达成率", "迭代中位数", "耗时中位数(ms)", "相对RRT*耗时", ""))
    print("-" * 86)
    for th in THRESHOLDS:
        for algo in ALGOS:
            s = next(x for x in summary if x["algo"] == algo and x["threshold"] == th)
            ref = next(x for x in summary
                       if x["algo"] == ALGO_STAR and x["threshold"] == th)
            ratio = "—"
            if s["median_ms"] and ref["median_ms"]:
                ratio = "%.2fx" % (s["median_ms"] / ref["median_ms"])
            print("%-8.0f %-16s %7.0f%% %10s %14s %14s"
                  % (th, algo, s["reached"] / s["n"] * 100.0,
                     s["median_iter"] if s["median_iter"] is not None else "—",
                     "%.1f" % s["median_ms"] if s["median_ms"] is not None else "—",
                     ratio))
        print("-" * 86)
    print("注：未达成的运行不计入中位数；达成率反映该阈值在 2000 次迭代内的可达性。")

    print("\n------------ 配对口径（同一随机种子下双方都达成）------------")
    print("%-8s %8s %14s %14s %10s %6s %10s"
          % ("阈值(mm)", "共同次数", "RRT*迭代中位数", "Informed迭代中位数",
             "Informed快", "并列", "Informed慢"))
    print("-" * 76)
    for p in paired:
        if p["n"] == 0:
            print("%-8.0f %8d %14s %14s %10s %6s %10s"
                  % (p["threshold"], 0, "—", "—", "—", "—", "—"))
            continue
        print("%-8.0f %8d %14.0f %14.0f %10d %6d %10d"
              % (p["threshold"], p["n"], p["star_iter"], p["inf_iter"],
                 p["win"], p["tie"], p["loss"]))
    print("=" * 84)

    # ---------- 图 ----------
    plot_curves(summary, os.path.join(FIG_DIR, "anytime_threshold.png"))


def plot_curves(summary, path):
    """三个面板：首次达成耗时、首次达成迭代、达成率。只画有达成样本的阈值点。"""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.6))
    colors = {ALGO_STAR: "#4C82B8", ALGO_INFORMED: "#C0392B"}
    markers = {ALGO_STAR: "o", ALGO_INFORMED: "s"}

    for algo in ALGOS:
        pts_ms, pts_it, pts_rate = [], [], []
        for th in THRESHOLDS:
            s = next(x for x in summary if x["algo"] == algo and x["threshold"] == th)
            pts_rate.append((th, s["reached"] / s["n"] * 100.0))
            if s["median_ms"] is not None:
                pts_ms.append((th, s["median_ms"]))
                pts_it.append((th, s["median_iter"]))
        if pts_ms:
            ax1.plot([p[0] for p in pts_ms], [p[1] for p in pts_ms],
                     marker=markers[algo], color=colors[algo], linewidth=2.0,
                     markersize=7, label=algo)
            ax2.plot([p[0] for p in pts_it], [p[1] for p in pts_it],
                     marker=markers[algo], color=colors[algo], linewidth=2.0,
                     markersize=7, label=algo)
        ax3.plot([p[0] for p in pts_rate], [p[1] for p in pts_rate],
                 marker=markers[algo], color=colors[algo], linewidth=2.0,
                 markersize=7, label=algo)

    ax1.set_xlabel("Target path cost threshold (mm)")
    ax1.set_ylabel("Median time to first reach (ms)")
    ax1.set_title("(a) Time to reach the threshold")
    ax1.invert_xaxis()
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=10)

    ax2.set_xlabel("Target path cost threshold (mm)")
    ax2.set_ylabel("Median iterations to first reach")
    ax2.set_title("(b) Iterations to reach the threshold")
    ax2.invert_xaxis()
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=10)

    ax3.set_xlabel("Target path cost threshold (mm)")
    ax3.set_ylabel("Reach rate within 2000 iterations (%)")
    ax3.set_title("(c) Reliability of reaching the threshold")
    ax3.set_ylim(0, 105)
    ax3.invert_xaxis()
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=10, loc="lower left")

    fig.suptitle("Anytime Protocol on the 50-Obstacle Map (%d runs per algorithm)" % RUNS,
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])   # 给 suptitle 留出空间，避免与子图标题重叠
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("对比图已保存：%s" % path)


if __name__ == "__main__":
    main()
