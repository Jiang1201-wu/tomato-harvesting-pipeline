# -*- coding: utf-8 -*-
"""
多目标连续采摘序列仿真：最近邻贪心 vs 输入顺序拼接（论文新增实验二）

背景：
    现有 RRT 实验只规划到单个目标。真实采摘需要在一趟作业中依次到达多个成熟果实，
    本实验用一个 3~5 目标的仿真场景，比较两种"每段用同一套 RRT 单次规划"的序列策略：
        策略 A（最近邻贪心）：每一步选择距当前位置最近的未采目标；
        策略 B（输入顺序拼接）：按视觉模块给出的目标顺序依次规划。
    两者共用同一张障碍物地图、同一套 RRT 参数、同一随机种子，
    差异只来自"目标选择顺序"，用来量化顺序对系统级效率的影响。

评价指标：
    总路径长度 (mm)、总规划时间 (s)、单目标平均到达时间 (s)。
    到达时间 = 规划时间 + 路径长度 / 末端执行速度（仿真假设 SPEED = 100 mm/s）。

输出（均为新文件，不覆盖已有结果）：
    results/mt_sim_trials.csv                 逐次明细
    results/mt_sim_summary.csv                汇总（论文表格数据）
    results/figures/mt_sim_comparison.png     总路径长度、单目标平均到达时间对比
    results/figures/mt_sim_routes.png         单次试验两种采摘顺序示例

运行：python code/multi_target_harvest.py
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

# ============================ 0. 参数 ============================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")
sys.path.insert(0, SCRIPT_DIR)

# 复用现有 RRT 模块：步长 5 mm、迭代上限 500、800×600 mm 工作空间
from rrt_with_vision import (  # noqa: E402
    STEP, rrt_plan, dist, path_length, mean, std,
)

TRIALS = 100                     # 独立随机场景数
N_TARGET_MIN, N_TARGET_MAX = 3, 5
N_OBSTACLES = 10                 # 每个场景的枝叶障碍物数量
OBST_R_MIN, OBST_R_MAX = 15.0, 40.0
MIN_TARGET_SEP = 120.0           # 目标之间最小间距 / mm
MIN_START_DIST = 200.0           # 目标与基座的最小距离 / mm
TARGET_AREA = (120.0, 760.0, 120.0, 560.0)   # x_min, x_max, y_min, y_max
TARGET_CLEARANCE = 2.0 * STEP    # 目标点离障碍物的最小净空 / mm
SPEED = 100.0                    # 末端执行速度假设 / (mm/s)
SEED = 2026
MAX_MAP_ATTEMPTS = 30            # 地图生成/规划失败时的重采样上限

START = (0.0, 0.0)

STRATEGY_GREEDY = "最近邻贪心"
STRATEGY_ORDER = "输入顺序拼接"


# ============================ 1. 场景生成 ============================
def generate_map(rng):
    """
    随机生成枝叶障碍物 + 3~5 个成熟目标点。
    约束：障碍物互不重叠且不压住基座；目标之间保持最小间距、
    远离基座、且不落在障碍物内部。生成失败返回 None，由调用方重采样。
    """
    obstacles = []
    guard = 0
    while len(obstacles) < N_OBSTACLES and guard < 500:
        guard += 1
        x = rng.uniform(60.0, 780.0)
        y = rng.uniform(60.0, 580.0)
        r = rng.uniform(OBST_R_MIN, OBST_R_MAX)
        if math.hypot(x - START[0], y - START[1]) < r + TARGET_CLEARANCE:
            continue
        if any(math.hypot(x - ox, y - oy) < r + orr + 20.0 for ox, oy, orr in obstacles):
            continue
        obstacles.append((x, y, r))
    if len(obstacles) < N_OBSTACLES:
        return None

    n_targets = rng.randint(N_TARGET_MIN, N_TARGET_MAX)
    x_lo, x_hi, y_lo, y_hi = TARGET_AREA
    targets = []
    guard = 0
    while len(targets) < n_targets and guard < 2000:
        guard += 1
        t = (rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi))
        if math.hypot(t[0] - START[0], t[1] - START[1]) < MIN_START_DIST:
            continue
        if any(math.hypot(t[0] - q[0], t[1] - q[1]) < MIN_TARGET_SEP for q in targets):
            continue
        if any(math.hypot(t[0] - ox, t[1] - oy) < r + TARGET_CLEARANCE for ox, oy, r in obstacles):
            continue
        targets.append(t)
    if len(targets) < n_targets:
        return None

    return obstacles, targets


# ============================ 2. 规划与序列执行 ============================
def plan_leg(start, goal, obstacles, rng, attempts=4):
    """单段 RRT 规划（失败换种子重试），返回 (path, 累计耗时, 是否成功)。"""
    total_dt = 0.0
    for _ in range(attempts):
        t0 = time.perf_counter()
        _nodes, path, _iters = rrt_plan(start, goal, obstacles, rng)
        total_dt += time.perf_counter() - t0
        if path is not None:
            return path, total_dt, True
    return None, total_dt, False


def greedy_order(start, targets):
    """最近邻贪心：每步从当前位置选欧氏距离最近的未采目标。"""
    remaining = list(targets)
    cur = start
    order = []
    while remaining:
        j = min(range(len(remaining)), key=lambda i: dist(cur, remaining[i]))
        nxt = remaining.pop(j)
        order.append(nxt)
        cur = nxt
    return order


def run_sequence(order, obstacles, rng):
    """
    按给定顺序执行连续采摘：每段从上一停点单次 RRT 规划并沿路径走到目标，
    返回总路径长度、总规划时间、总到达时间与拼接后的完整路线；任一段失败返回 None。
    """
    cur = START
    total_len = 0.0
    total_plan = 0.0
    route = [START]                 # 首尾拼接的完整路线，仅用于画图
    for goal in order:
        path, dt, ok = plan_leg(cur, goal, obstacles, rng)
        total_plan += dt
        if not ok:
            return None
        total_len += path_length(path)
        route.extend(path[1:])
        cur = path[-1]

    total_arrival = total_plan + total_len / SPEED
    return {
        "total_len": total_len,
        "total_plan": total_plan,
        "total_arrival": total_arrival,
        "avg_arrival": total_arrival / len(order),
        "route": route,
    }


# ============================ 3. 导出 ============================
def save_trials_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["试验编号", "目标数",
                         "贪心_总路径_mm", "顺序_总路径_mm", "路径缩短率_%",
                         "贪心_总规划时间_s", "顺序_总规划时间_s",
                         "贪心_单目标平均到达时间_s", "顺序_单目标平均到达时间_s",
                         "贪心更短"])
        for r in rows:
            writer.writerow([r["trial"], r["n"], "%.2f" % r["g_len"], "%.2f" % r["o_len"],
                             "%.2f" % r["len_gain"], "%.6f" % r["g_plan"],
                             "%.6f" % r["o_plan"], "%.4f" % r["g_avg"], "%.4f" % r["o_avg"],
                             "是" if r["g_len"] < r["o_len"] else "否"])
    print("逐次明细已保存：%s" % path)


def save_summary_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["策略", "总路径长度均值_mm", "总路径长度标准差_mm",
                         "总规划时间均值_s", "单目标平均到达时间_s", "单目标平均到达时间标准差_s"])
        for r in rows:
            writer.writerow([r["strategy"], "%.2f" % r["mean_len"], "%.2f" % r["std_len"],
                             "%.6f" % r["mean_plan"], "%.4f" % r["mean_avg"],
                             "%.4f" % r["std_avg"]])
    print("汇总表已保存：%s" % path)


# ============================ 4. 绘图（英文标注，IEEE 风格） ============================
def plot_comparison(greedy_rows, order_rows, path):
    """左：总路径长度；右：单目标平均到达时间。"""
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

    g_len = [r["total_len"] for r in greedy_rows]
    o_len = [r["total_len"] for r in order_rows]
    g_avg = [r["avg_arrival"] for r in greedy_rows]
    o_avg = [r["avg_arrival"] for r in order_rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.35, 5.4))
    width = 0.36
    x = [0, 1]

    ax1.bar([i - width / 2 for i in x], [mean(g_len), mean(o_len)], width,
            yerr=[std(g_len), std(o_len)], capsize=5,
            color=["#2E7D5B", "#C0553B"], edgecolor="black", linewidth=0.8)
    for i, vals in enumerate((g_len, o_len)):
        ax1.text(i, mean(vals) + std(vals) + 30, "%.1f" % mean(vals),
                 ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, (max(mean(g_len) + std(g_len), mean(o_len) + std(o_len))) * 1.15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Nearest-neighbor\ngreedy", "Input order"], fontsize=8)
    ax1.set_ylabel("Total path length (mm)")
    ax1.set_title("(a) Total path length")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax2.bar([i - width / 2 for i in x], [mean(g_avg), mean(o_avg)], width,
            yerr=[std(g_avg), std(o_avg)], capsize=5,
            color=["#2E7D5B", "#C0553B"], edgecolor="black", linewidth=0.8)
    for i, vals in enumerate((g_avg, o_avg)):
        ax2.text(i, mean(vals) + std(vals) + 0.06, "%.2f" % mean(vals),
                 ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(0, (max(mean(g_avg) + std(g_avg), mean(o_avg) + std(o_avg))) * 1.16)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Nearest-neighbor\ngreedy", "Input order"], fontsize=8)
    ax2.set_ylabel("Average arrival time per target (s)")
    ax2.set_title("(b) Average arrival time per target")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    len_gain = (mean(o_len) - mean(g_len)) / mean(o_len) * 100.0
    avg_gain = (mean(o_avg) - mean(g_avg)) / mean(o_avg) * 100.0
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("对比图已保存：%s" % path)


def _add_direction_arrows(ax, route, color, n_arrows=5):
    """沿路线等弧长位置画箭头，标明采摘行进方向。"""
    segs = [(route[i], route[i + 1], dist(route[i], route[i + 1]))
            for i in range(len(route) - 1)]
    total = sum(s[2] for s in segs)
    if total <= 0.0:
        return

    marks = [total * (k + 0.5) / n_arrows for k in range(n_arrows)]
    acc = 0.0
    si = 0
    for s in marks:
        while si < len(segs) - 1 and acc + segs[si][2] < s:
            acc += segs[si][2]
            si += 1
        a, b, seg_len = segs[si]
        if seg_len < 1e-9:
            continue
        t = min(max((s - acc) / seg_len, 0.0), 1.0)
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        ux, uy = (b[0] - a[0]) / seg_len, (b[1] - a[1]) / seg_len
        ax.annotate("", xy=(px + ux * 14, py + uy * 14), xytext=(px, py),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                    linewidth=0.8, mutation_scale=15), zorder=7)


def plot_routes(obstacles, targets, greedy_route, order_route, path):
    """单次试验示例：左右两栏分别画两种采摘顺序的路线，避免线条互相遮挡。"""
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

    # 两栏共用同一坐标范围，方便左右对照
    xs = [q[0] for q in greedy_route] + [q[0] for q in order_route]
    ys = [q[1] for q in greedy_route] + [q[1] for q in order_route]
    xs += [t[0] for t in targets] + [ox - r for ox, oy, r in obstacles] + [ox + r for ox, oy, r in obstacles]
    ys += [t[1] for t in targets] + [oy - r for ox, oy, r in obstacles] + [oy + r for ox, oy, r in obstacles]
    x_lim = (min(xs) - 30, max(xs) + 30)
    y_lim = (min(ys) - 30, max(ys) + 30)

    fig, axes = plt.subplots(2, 1, figsize=(3.35, 7.0))
    panels = [
        (axes[0], greedy_route, "#1F5FA8",
         "(a) Nearest-neighbor greedy (%.1f mm)" % path_length(greedy_route)),
        (axes[1], order_route, "#C0392B",
         "(b) Input-order concatenation (%.1f mm)" % path_length(order_route)),
    ]

    for ax, route, color, title in panels:
        for i, (ox, oy, r) in enumerate(obstacles):
            ax.add_patch(plt.Circle((ox, oy), r, facecolor="green", edgecolor="darkgreen",
                                    alpha=0.22, linewidth=0.9,
                                    label="Foliage obstacle" if i == 0 else None))

        ax.plot([p[0] for p in route], [p[1] for p in route], "-",
                color=color, linewidth=2.2, label="Harvesting route")
        _add_direction_arrows(ax, route, color, 5)

        for idx, t in enumerate(targets, 1):
            ax.plot(t[0], t[1], marker="o", color="#5B8C2A", markersize=11,
                    markeredgecolor="black", linestyle="None", zorder=8)
            ax.text(t[0] + 12, t[1] + 12, "T%d" % idx, fontsize=10, zorder=9)

        ax.plot(START[0], START[1], marker="^", color="black", markersize=13,
                linestyle="None", label="Start", zorder=9)

        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_title(title, fontsize=9)
        ax.grid(True, linestyle="--", color="#CCCCCC", alpha=0.6)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              fontsize=5.2, frameon=False, labelspacing=0.15, columnspacing=0.7,
              handletextpad=0.35, borderaxespad=0.1, markerscale=0.45)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("路线示例图已保存：%s" % path)


# ============================ 5. 主流程 ============================
def main():
    rows = []
    greedy_records = []
    order_records = []
    candidates = []           # 每个场景的路线，用于挑一个有代表性的示例
    resampled = 0

    print("=" * 74)
    print("多目标连续采摘序列仿真：%d 个随机场景（每场景 %d~%d 个成熟目标）"
          % (TRIALS, N_TARGET_MIN, N_TARGET_MAX))
    print("=" * 74)

    trial = 0
    attempt = 0
    while trial < TRIALS:
        attempt += 1
        if attempt > MAX_MAP_ATTEMPTS * TRIALS:
            raise RuntimeError("连续 %d 次场景生成/规划失败，请放宽目标间距或障碍物数量。" % attempt)
        rng_env = random.Random(SEED + 7919 * attempt)
        scene = generate_map(rng_env)
        if scene is None:
            resampled += 1
            continue
        obstacles, targets = scene

        # 两种策略使用同一种子，保证 RRT 采样序列可比
        g = run_sequence(greedy_order(START, targets), obstacles, random.Random(SEED + 5000 + attempt))
        o = run_sequence(targets, obstacles, random.Random(SEED + 5000 + attempt))
        if g is None or o is None:
            resampled += 1
            continue
        trial += 1

        len_gain = (o["total_len"] - g["total_len"]) / o["total_len"] * 100.0
        rows.append({
            "trial": trial, "n": len(targets),
            "g_len": g["total_len"], "o_len": o["total_len"], "len_gain": len_gain,
            "g_plan": g["total_plan"], "o_plan": o["total_plan"],
            "g_avg": g["avg_arrival"], "o_avg": o["avg_arrival"],
        })
        greedy_records.append(g)
        order_records.append(o)
        candidates.append((obstacles, targets, g["route"], o["route"], len_gain))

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

    summary_rows = [build_row(STRATEGY_GREEDY, greedy_records),
                    build_row(STRATEGY_ORDER, order_records)]

    save_trials_csv(rows, os.path.join(RESULT_DIR, "mt_sim_trials.csv"))
    save_summary_csv(summary_rows, os.path.join(RESULT_DIR, "mt_sim_summary.csv"))

    # ---------- 终端汇总 ----------
    g_len = summary_rows[0]["mean_len"]
    o_len = summary_rows[1]["mean_len"]
    g_plan = summary_rows[0]["mean_plan"]
    o_plan = summary_rows[1]["mean_plan"]
    g_avg = summary_rows[0]["mean_avg"]
    o_avg = summary_rows[1]["mean_avg"]
    wins = sum(1 for r in rows if r["g_len"] < r["o_len"])
    avg_n = mean([r["n"] for r in rows])

    print("\n================== 序列策略对比（%d 个场景）==================" % len(rows))
    print("平均目标数            : %.2f 个/场景（地图重采样 %d 次）" % (avg_n, resampled))
    print("%-16s %16s %16s" % ("指标", STRATEGY_GREEDY, STRATEGY_ORDER))
    print("%-16s %16.2f %16.2f" % ("总路径长度(mm)", g_len, o_len))
    print("%-16s %16.4f %16.4f" % ("总规划时间(s)", g_plan, o_plan))
    print("%-16s %16.3f %16.3f" % ("单目标平均到达(s)", g_avg, o_avg))
    print("-" * 52)
    print("总路径缩短            : %.2f %%" % ((o_len - g_len) / o_len * 100.0))
    print("单目标到达时间缩短    : %.2f %%" % ((o_avg - g_avg) / o_avg * 100.0))
    print("贪心路径更短的场景数  : %d / %d（%.1f%%）" % (wins, len(rows), wins / len(rows) * 100.0))
    print("============================================================")

    # ---------- 图 ----------
    plot_comparison(greedy_records, order_records,
                    os.path.join(FIG_DIR, "mt_sim_comparison.png"))
    # 路线示例选"缩短率最接近平均值"的场景，避免挑极端个例造成误导
    mean_gain = mean([r["len_gain"] for r in rows])
    example = min(candidates, key=lambda e: abs(e[4] - mean_gain))
    plot_routes(example[0], example[1], example[2], example[3],
                os.path.join(FIG_DIR, "mt_sim_routes.png"))


if __name__ == "__main__":
    main()
