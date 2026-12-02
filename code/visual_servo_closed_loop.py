# -*- coding: utf-8 -*-
"""
闭环视觉伺服 vs 开环执行 仿真对比（论文新增实验一）

目的：
    现有 RRT 实验是"开环单目标"：视觉模块只输出一次目标点，规划器规划一次，
    机械臂按路径盲走到底。真实采摘中检测框中心会抖动、深度估计会有误差，
    本实验在仿真中回答两个问题：
        1) 每走一个步长重新观测一次目标，最终到达误差能降低多少？
        2) 代价是多少次路径修正（重新规划）？

模型与假设：
    1. 真值目标 T 取自 data/tomato_3d_coordinates.csv 中的真实检测坐标；
    2. 观测模型  ô = T + ε，ε 为逐轴独立高斯噪声 N(0, σ²)；
       σ 取 0 / 5 / 15 mm，对应"无噪声 / ±5 mm / ±15 mm"三档
       （以单轴标准差实现，约 95% 的样本落在 ±2σ 内）；
    3. 开环：只用第 1 帧观测规划一次，按路径盲走到 ô1，
       最终误差 = |ô1 − T|，路径修正次数恒为 0；
    4. 闭环：每走一个路径点重新观测一次，用已有全部观测的均值 m 作为目标估计
       （模拟视觉伺服中的多帧时序滤波）；当 m 相对当前规划目标移动超过
       REPLAN_THRESHOLD 时调用 RRT 重新规划，记一次"路径修正"；
    5. 两类策略的终点判据为 |p − m| ≤ STOP_TOL，最终误差统一按真值 T 计算。

输出（均为新文件，不覆盖已有结果）：
    results/cl_sim_trials.csv                 逐次明细
    results/cl_sim_summary.csv                按噪声档 × 策略汇总（论文表格数据）
    results/figures/cl_sim_comparison.png     左：最终误差  右：路径修正次数
    results/figures/cl_sim_trajectory.png     15 mm 噪声下的轨迹示例

运行：python code/visual_servo_closed_loop.py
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
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")
sys.path.insert(0, SCRIPT_DIR)

# 复用现有 RRT 模块，保证规划器、步长、工作空间与论文 D 节完全一致
from rrt_with_vision import (  # noqa: E402
    STEP, rrt_plan, dist, path_length, mean, std, percentile,
)

NOISE_LEVELS = [0.0, 5.0, 15.0]     # 单轴高斯噪声标准差 / mm（0 即无噪声）
TRIALS_PER_CASE = 20                # 每个（目标 × 噪声档）重复次数
TARGET_IDS = [1, 5, 9, 14, 20, 26, 31, 36]   # 均匀覆盖近/中/远距离的 8 个番茄
REPLAN_THRESHOLD = 3.0              # 目标估计移动超过该值才触发重规划 / mm
STOP_TOL = 2.0                      # 闭环终点判据 / mm
MAX_STEPS = 400                     # 单个闭环试验的步数上限（防死循环）
SEED = 2026

MAX_SIGMA = max(NOISE_LEVELS)
# 障碍物生成时给真值终点额外留出 2σ 余量，避免噪声观测点落进障碍物内部
CLEARANCE_MARGIN = 1.5 * STEP + 2.0 * MAX_SIGMA

START = (0.0, 0.0)                  # 机械臂基座，与 rrt_with_vision 一致

STRATEGY_OPEN = "开环"
STRATEGY_CLOSED = "闭环"


# ============================ 1. 数据与观测 ============================
def load_targets(filename="tomato_3d_coordinates.csv"):
    """读取视觉模块的物理坐标，返回 {目标编号: (X_mm, Y_mm)}。"""
    path = os.path.join(DATA_DIR, filename)
    targets = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            targets[int(row["目标编号"])] = (float(row["物理X_mm"]), float(row["物理Y_mm"]))
    return targets


def observe(target, sigma, rng):
    """带高斯噪声的一帧观测：逐轴加 N(0, σ²)。σ=0 时返回真值。"""
    if sigma <= 0.0:
        return target
    return (target[0] + rng.gauss(0.0, sigma),
            target[1] + rng.gauss(0.0, sigma))


# ============================ 2. 障碍物环境 ============================
def build_obstacles(goal, start, rng, margin):
    """
    与 rrt_with_vision.generate_obstacles 相同的生枝叶逻辑，
    只是把终点安全余量从 1.5 个步长放宽到 margin（给观测噪声留空间），
    保证三档噪声面对的是同一张地图，对比公平。
    """
    n = rng.randint(6, 8)
    x_lo = min(start[0], goal[0]) - 60.0
    x_hi = max(start[0], goal[0]) + 120.0
    y_lo = min(start[1], goal[1]) - 60.0
    y_hi = max(start[1], goal[1]) + 120.0

    obstacles = []
    guard = 0
    while len(obstacles) < n and guard < 2000:
        guard += 1
        cx = rng.uniform(x_lo, x_hi)
        cy = rng.uniform(y_lo, y_hi)
        r = rng.uniform(20.0, 45.0)

        if math.hypot(goal[0] - cx, goal[1] - cy) < r + margin:
            continue
        if math.hypot(start[0] - cx, start[1] - cy) < r + STEP:
            continue
        if any(math.hypot(cx - ox, cy - oy) < r + orr + 10.0 for ox, oy, orr in obstacles):
            continue
        obstacles.append((cx, cy, r))
    return obstacles


# ============================ 3. 规划封装 ============================
def plan_with_retry(start, goal, obstacles, rng, attempts=5):
    """调用现有 RRT 规划；失败换采样种子重试，返回 (path, 累计耗时, 是否成功)。"""
    total_dt = 0.0
    for _ in range(attempts):
        t0 = time.perf_counter()
        _nodes, path, _iters = rrt_plan(start, goal, obstacles, rng)
        total_dt += time.perf_counter() - t0
        if path is not None:
            return path, total_dt, True
    return None, total_dt, False


# ============================ 4. 两种执行策略 ============================
def run_open_loop(target, obstacles, sigma, rng, want_path=False):
    """
    开环：只观测一次，规划一次，按路径盲走。
    机械臂最终停在 ô1 上，因此误差完全由首帧观测噪声决定。
    """
    obs = observe(target, sigma, rng)
    path, plan_dt, ok = plan_with_retry(START, obs, obstacles, rng)
    if not ok:
        return None
    end = path[-1]
    rec = {
        "success": True,
        "error": dist(end, target),      # 与真值的偏差
        "corrections": 0,
        "plan_time": plan_dt,
        "exec_length": path_length(path),
        "steps": len(path) - 1,
    }
    if want_path:
        rec["path"] = path
    return rec


def run_closed_loop(target, obstacles, sigma, rng, want_history=False,
                    deadband=REPLAN_THRESHOLD, periodic_interval=None,
                    stop_tol=STOP_TOL, estimator="mean", audit=False):
    """
    闭环重规划：
        每走一个路径点 → 观测一帧 → 用累计均值更新目标估计 m
        → m 相对当前规划目标移动超过死区就重规划（记一次修正）
        → 继续沿当前路径走，直到 |p − m| ≤ stop_tol。

    periodic_interval 不为 None 时改用周期基线：不判断死区，
    每走 fixed 个路径节点强制重规划一次，用于 M1 对照。

    返回逐次指标；失败时返回 None。
    """
    p = START
    history = [p] if want_history else None
    obs_sum_x = obs_sum_y = 0.0
    n_obs = 0

    path = None
    planned_goal = None
    idx = 0
    corrections = 0
    plan_time = 0.0
    exec_length = 0.0
    steps = 0
    nodes_since_replan = 0
    replan_failures = 0

    while steps < MAX_STEPS:
        steps += 1

        # ---------- 1) 重新观测，更新目标估计（多帧均值） ----------
        obs = observe(target, sigma, rng)
        obs_sum_x += obs[0]
        obs_sum_y += obs[1]
        n_obs += 1
        estimate = obs if estimator == "last" else (obs_sum_x / n_obs, obs_sum_y / n_obs)

        # ---------- 2) 估计显著变化才重规划 ----------
        if path is None:
            path, dt, ok = plan_with_retry(p, estimate, obstacles, rng)
            plan_time += dt
            if not ok:
                return None
            planned_goal = estimate
            idx = 0
            nodes_since_replan = 0
        elif periodic_interval is not None:
            # 周期基线：无视死区，固定节点数强制重规划
            if nodes_since_replan >= periodic_interval:
                new_path, dt, ok = plan_with_retry(p, estimate, obstacles, rng)
                plan_time += dt
                if ok:
                    path, planned_goal, idx = new_path, estimate, 0
                    corrections += 1
                    nodes_since_replan = 0
                else:
                    replan_failures += 1
        elif dist(estimate, planned_goal) > deadband:
            new_path, dt, ok = plan_with_retry(p, estimate, obstacles, rng)
            plan_time += dt
            if ok:
                path, planned_goal, idx = new_path, estimate, 0
                corrections += 1
                nodes_since_replan = 0
            else:
                replan_failures += 1

        # ---------- 3) 沿当前路径前进一个路径点 ----------
        if idx + 1 < len(path):
            prev = p
            idx += 1
            p = path[idx]
            exec_length += dist(prev, p)
            nodes_since_replan += 1
            if want_history:
                history.append(p)
            continue

        # ---------- 4) 当前路径走完：够近就结束，否则再规划一次 ----------
        if dist(p, estimate) <= stop_tol:
            break
        new_path, dt, ok = plan_with_retry(p, estimate, obstacles, rng)
        plan_time += dt
        if not ok:
            replan_failures += 1
            break
        path, planned_goal, idx = new_path, estimate, 0
        corrections += 1
        nodes_since_replan = 0

    rec = {
        "success": True,
        "error": dist(p, target),
        "corrections": corrections,
        "plan_time": plan_time,
        "exec_length": exec_length,
        "steps": steps,
    }
    if audit:
        rec["replan_failures"] = replan_failures
    if want_history:
        rec["history"] = history
    return rec


# ============================ 5. 统计与导出 ============================
def summarize(records, total_cases):
    """把同一（噪声档, 策略）的逐次结果聚合成一行论文数据。"""
    errors = [r["error"] for r in records]
    corr = [r["corrections"] for r in records]
    times = [r["plan_time"] for r in records]
    lengths = [r["exec_length"] for r in records]
    return {
        "n": len(records),
        "success_rate": len(records) / total_cases * 100.0 if total_cases else 0.0,
        "mean_error": mean(errors),
        "std_error": std(errors),
        "p95_error": percentile(errors, 0.95),
        "mean_corr": mean(corr),
        "mean_plan": mean(times),
        "mean_len": mean(lengths),
    }


def save_trials_csv(rows, path):
    """逐次明细，utf-8-sig 便于 Excel 直接打开。"""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["序号", "目标编号", "噪声档_mm", "策略", "最终误差_mm",
                         "路径修正次数", "规划总耗时_s", "执行路径长度_mm", "观测步数"])
        for i, r in enumerate(rows, 1):
            writer.writerow([i, r["target_id"], r["sigma"], r["strategy"],
                             "%.3f" % r["error"], r["corrections"],
                             "%.6f" % r["plan_time"], "%.2f" % r["exec_length"], r["steps"]])
    print("逐次明细已保存：%s" % path)


def save_summary_csv(summary_rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["噪声档_mm", "策略", "样本数", "成功率_%", "平均最终误差_mm",
                         "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                         "平均规划耗时_s", "平均执行路径长度_mm"])
        for row in summary_rows:
            writer.writerow([row["sigma"], row["strategy"], row["n"],
                             "%.1f" % row["success_rate"],
                             "%.3f" % row["mean_error"], "%.3f" % row["std_error"],
                             "%.3f" % row["p95_error"], "%.2f" % row["mean_corr"],
                             "%.6f" % row["mean_plan"], "%.2f" % row["mean_len"]])
    print("汇总表已保存：%s" % path)


# ============================ 6. 绘图（英文标注，IEEE 风格） ============================
def plot_comparison(summary, path):
    """左：最终到达误差（均值 ± 标准差）；右：路径修正次数。"""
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

    sigmas = NOISE_LEVELS
    labels = ["0", "5", "15"]
    x = list(range(len(sigmas)))
    width = 0.36

    open_err = [summary[(s, STRATEGY_OPEN)]["mean_error"] for s in sigmas]
    open_std = [summary[(s, STRATEGY_OPEN)]["std_error"] for s in sigmas]
    closed_err = [summary[(s, STRATEGY_CLOSED)]["mean_error"] for s in sigmas]
    closed_std = [summary[(s, STRATEGY_CLOSED)]["std_error"] for s in sigmas]
    open_corr = [summary[(s, STRATEGY_OPEN)]["mean_corr"] for s in sigmas]
    closed_corr = [summary[(s, STRATEGY_CLOSED)]["mean_corr"] for s in sigmas]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.35, 3.3))

    # ---- 左：最终误差 ----
    ax1.bar([i - width / 2 for i in x], open_err, width, yerr=open_std, capsize=4,
            color="#E8A33D", edgecolor="#8A5A12", label="Open loop")
    ax1.bar([i + width / 2 for i in x], closed_err, width, yerr=closed_std, capsize=4,
            color="#4C82B8", edgecolor="#1F4E79", label="Closed loop")
    for i, (oe, ce) in enumerate(zip(open_err, closed_err)):
        ax1.text(i - width / 2, oe + open_std[i] + 0.3, "%.2f" % oe,
                 ha="center", va="bottom", fontsize=9)
        ax1.text(i + width / 2, ce + closed_std[i] + 0.3, "%.2f" % ce,
                 ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, max(o + s for o, s in zip(open_err, open_std)) * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("")
    ax1.set_ylabel("Final positioning error (mm)")
    ax1.set_title("(a) Final error to true target")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    # 图例只放在 (b) 面板：两面板配色相同，放两遍会压住 (a) 的 ±15 数据

    # ---- 右：路径修正次数 ----
    ax2.bar([i - width / 2 for i in x], open_corr, width,
            color="#E8A33D", edgecolor="#8A5A12", label="Open loop")
    ax2.bar([i + width / 2 for i in x], closed_corr, width,
            color="#4C82B8", edgecolor="#1F4E79", label="Closed loop")
    for i, cc in enumerate(closed_corr):
        ax2.text(i + width / 2, cc, "%.1f" % cc, ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Observation noise \u03c3 (mm)")
    ax2.set_ylabel("Path corrections per trial")
    ax2.set_title("(b) Replanning events")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=6.2, loc="upper left", frameon=False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("对比图已保存：%s" % path)


def plot_trajectory(target, obstacles, open_path, closed_hist, sigma, path):
    """单个目标在 15 mm 噪声下的轨迹对比：开环盲走 vs 闭环逐步修正。"""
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

    fig, ax = plt.subplots(figsize=(3.35, 3.05))
    for i, (ox, oy, r) in enumerate(obstacles):
        ax.add_patch(plt.Circle((ox, oy), r, facecolor="green", edgecolor="darkgreen",
                                alpha=0.22, linewidth=0.9,
                                label="Foliage obstacle" if i == 0 else None))

    ax.plot([p[0] for p in open_path], [p[1] for p in open_path], "--",
            color="#E8A33D", linewidth=2.0, label="Open-loop path (to first observation)")
    ax.plot([p[0] for p in closed_hist], [p[1] for p in closed_hist], "-",
            color="#1F5FA8", linewidth=2.2, label="Closed-loop executed trajectory")

    ax.plot(START[0], START[1], marker="^", color="black", markersize=12,
            linestyle="None", label="Start", zorder=6)
    ax.plot(target[0], target[1], marker="*", color="gold", markeredgecolor="black",
            markersize=18, linestyle="None", label="True target", zorder=7)
    ax.plot(open_path[-1][0], open_path[-1][1], marker="X", color="#C0392B",
            markersize=11, linestyle="None", label="Open-loop end", zorder=8)
    ax.plot(closed_hist[-1][0], closed_hist[-1][1], marker="o", color="#1F5FA8",
            markersize=8, fillstyle="none", markeredgewidth=2,
            linestyle="None", label="Closed-loop end", zorder=8)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.grid(True, linestyle="--", color="#CCCCCC", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              fontsize=5.2, frameon=False, labelspacing=0.15, columnspacing=0.7,
              handletextpad=0.35, borderaxespad=0.1)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("轨迹示例图已保存：%s" % path)


# ============================ 7. 主流程 ============================
def main():
    targets_all = load_targets()
    missing = [tid for tid in TARGET_IDS if tid not in targets_all]
    if missing:
        raise KeyError("坐标表中缺少目标编号：%s" % missing)

    rows = []          # 逐次明细
    bucket = {}        # (sigma, strategy) -> [record]
    for sigma in NOISE_LEVELS:
        for strategy in (STRATEGY_OPEN, STRATEGY_CLOSED):
            bucket[(sigma, strategy)] = []

    print("=" * 74)
    print("闭环视觉伺服模拟：%d 个目标 × %d 档噪声 × %d 次重复"
          % (len(TARGET_IDS), len(NOISE_LEVELS), TRIALS_PER_CASE))
    print("=" * 74)

    example = None      # 用于绘制轨迹示例（第一个目标、15 mm 噪声）

    for tid in TARGET_IDS:
        target = targets_all[tid]
        # 障碍物按真值目标生成，三档噪声共用同一张地图
        obstacles = build_obstacles(target, START, random.Random(SEED + tid), CLEARANCE_MARGIN)

        for sigma in NOISE_LEVELS:
            for k in range(TRIALS_PER_CASE):
                seed = SEED + 1000 * tid + int(sigma) * 10 + k

                # ---------- 开环 ----------
                want_path = (tid == TARGET_IDS[0] and sigma == 15.0 and k == 0)
                r_open = run_open_loop(target, obstacles, sigma,
                                       random.Random(seed), want_path=want_path)
                if r_open is not None:
                    rows.append(dict(r_open, target_id=tid, sigma=sigma,
                                     strategy=STRATEGY_OPEN))
                    bucket[(sigma, STRATEGY_OPEN)].append(r_open)

                # ---------- 闭环 ----------
                want_hist = want_path
                r_closed = run_closed_loop(target, obstacles, sigma,
                                           random.Random(seed + 7), want_history=want_hist)
                if r_closed is not None:
                    rows.append(dict(r_closed, target_id=tid, sigma=sigma,
                                     strategy=STRATEGY_CLOSED))
                    bucket[(sigma, STRATEGY_CLOSED)].append(r_closed)

                if want_path and r_open is not None and r_closed is not None:
                    example = (target, obstacles, r_open["path"], r_closed["history"], sigma)

        print("  目标 #%-3d 完成（X=%.1f, Y=%.1f），障碍物 %d 个"
              % (tid, target[0], target[1], len(obstacles)))

    # ---------- 汇总 ----------
    summary = {}
    summary_rows = []
    total_cases = len(TARGET_IDS) * TRIALS_PER_CASE
    for sigma in NOISE_LEVELS:
        for strategy in (STRATEGY_OPEN, STRATEGY_CLOSED):
            recs = bucket[(sigma, strategy)]
            if not recs:
                continue
            s = summarize(recs, total_cases)
            summary[(sigma, strategy)] = s
            summary_rows.append(dict(s, sigma=sigma, strategy=strategy))

    save_trials_csv(rows, os.path.join(RESULT_DIR, "cl_sim_trials.csv"))
    save_summary_csv(summary_rows, os.path.join(RESULT_DIR, "cl_sim_summary.csv"))

    # ---------- 终端表格 ----------
    print("\n================== 闭环 vs 开环 汇总 ==================")
    print("%-9s %-6s %8s %10s %10s %10s %12s %12s"
          % ("噪声档", "策略", "成功率", "平均误差", "误差P95", "修正次数", "平均规划耗时", "执行长度"))
    print("%-9s %-6s %8s %10s %10s %10s %12s %12s"
          % ("(mm)", "", "(%)", "(mm)", "(mm)", "(次)", "(s)", "(mm)"))
    print("-" * 84)
    for sigma in NOISE_LEVELS:
        for strategy in (STRATEGY_OPEN, STRATEGY_CLOSED):
            s = summary.get((sigma, strategy))
            if s is None:
                continue
            print("%-9s %-6s %8.1f %10.3f %10.3f %10.2f %12.4f %12.1f"
                  % ("\u00b1%d" % sigma if sigma else "0",
                     strategy, s["success_rate"], s["mean_error"], s["p95_error"],
                     s["mean_corr"], s["mean_plan"], s["mean_len"]))
        o = summary.get((sigma, STRATEGY_OPEN))
        c = summary.get((sigma, STRATEGY_CLOSED))
        if o and c and o["mean_error"] > 0:
            print("%-9s %-6s %42s %.1f%%  (开环 → 闭环误差下降)"
                  % ("", "变化", "", (o["mean_error"] - c["mean_error"]) / o["mean_error"] * 100.0))
        print("-" * 84)
    print("说明：噪声档为单轴高斯标准差；闭环用逐帧观测的累计均值作目标估计。")

    # ---------- 图 ----------
    plot_comparison(summary, os.path.join(FIG_DIR, "cl_sim_comparison.png"))
    if example is not None:
        plot_trajectory(example[0], example[1], example[2], example[3], example[4],
                        os.path.join(FIG_DIR, "cl_sim_trajectory.png"))


if __name__ == "__main__":
    main()
