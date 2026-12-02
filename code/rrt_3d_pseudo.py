# -*- coding: utf-8 -*-
"""
伪 3D（2.5D）仿真升级：圆柱障碍物 + 3D RRT + 距离相关深度噪声 + 事件触发闭环

动机：
    旧版"伪三维"只是把固定 FOV 假设换算出的 Z=600 mm 挂在 2D 规划上，
    不贴切真实番茄园区。本脚本在**没有真实深度相机**的前提下，把仿真升级为
    "基于点云的伪 3D"：
        1) 障碍物从 2D 圆升级为 3D 圆柱体（模拟枝叶，z_min=0 从地面向上生长）；
        2) RRT 采样、最近邻、步长、碰撞检测全部 3D 化；
        3) 番茄高度 Z_true 不再取 CSV 的固定值，而是由场景生成器给出，
           并用"随距离平方增长的深度噪声"模拟深度相机观测（点云不确定性的来源）；
        4) 事件触发闭环升级为 3D：多帧均值滤波 + 3D 欧氏死区重规划。

输出（全部新文件，不覆盖 2D 版结果）：
    results/rrt_3d_nmax_scan.csv        N_max 扫描：成功率/耗时/节点数随迭代上限变化
    results/cl_sim_3d_trials.csv        3D 闭环逐次明细
    results/cl_sim_3d_summary.csv       按噪声档 × 策略汇总（论文表格数据）
    results/figures_3d/rrt_3d_perspective.png   3D 透视图（elev=30, azim=45）
    results/figures_3d/rrt_3d_topview.png       XY 俯视投影图（对照 2D 结果）

运行（项目根目录）：
    python code/rrt_3d_pseudo.py             # 全量实验（N_max 扫描 100 种子 + 闭环 15 次/格）
    python code/rrt_3d_pseudo.py --quick     # 冒烟测试（20 种子 + 2 次/格，快速验证）
"""

import argparse
import csv
import math
import os
import random
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG3D_DIR = os.path.join(RESULT_DIR, "figures_3d")
sys.path.insert(0, SCRIPT_DIR)

# IEEE 单栏版：3.35 in 宽、7 pt 字号，直接按落纸尺寸设计（避免缩放后字太小）
ONECOL_3D = os.environ.get("IEEE_ONECOL", "") == "1"
OUT_FIG_DIR = os.path.join(RESULT_DIR, "figures_ieee") if ONECOL_3D else FIG3D_DIR

# 复用 2D 版的走廊式障碍生成与统计函数，保证与现有框架无缝兼容
from rrt_with_vision import (  # noqa: E402
    STEP, WS_X_MIN, WS_X_MAX, WS_Y_MIN, WS_Y_MAX,
    generate_obstacles, mean, std, percentile,
)

# ============================ 0. 伪 3D 全局参数 ============================
WS_Z_MIN, WS_Z_MAX = 0.0, 500.0     # Z 轴采样范围 / mm（机械臂可达高度带）
STEP_3D = 5.0                       # 3D 扩展步长 / mm（X/Y/Z 同步延伸）
N_MAX_3D = 1500                     # 3D RRT 默认迭代上限（由 N_max 扫描实验给出依据）
GOAL_BIAS = 0.20                    # 目标偏置，与 2D 版一致
ROBOT_RADIUS = 0.0                  # 末端安全半径（与 2D 版口径一致）

START_3D = np.array([0.0, 0.0, 400.0])     # 机械臂基座：XY 同 2D 起点，Z=400 mm（基座高度）
Z_TARGET_RANGE = (280.0, 480.0)     # 番茄高度生成范围：覆盖"枝叶上方(>300)与冠层内部(<300)"两类

# ---------------- 深度相机噪声模型 ----------------
SIGMA_XY = 5.0                      # X/Y 轴观测噪声（固定）/ mm
K_NOISE_DEFAULT = 0.0001            # Z 轴：sigma_z = k * Z_true^2（随距离平方增长）
K_NOISE_LEVELS = [0.0, 0.0001, 0.0003]   # 三档：无噪声 / 标准 / 三倍强噪声

# ---------------- 事件触发（3D）----------------
DEADBAND_3D = 3.0                   # 3D 欧氏死区：估计相对规划目标移动超过该值才重规划 / mm
STOP_TOL_3D = 2.0                   # 闭环终点判据 / mm
MAX_STEPS = 500                     # 单个闭环试验步数上限（防死循环）
PLAN_ATTEMPTS = 5                   # 单次 3D 规划失败换种子重试次数

# ---------------- 实验规模 ----------------
TARGET_IDS = [1, 5, 9, 14, 20, 26, 31, 36]   # 与 2D 闭环实验相同的 8 个番茄（近/中/远均匀）
SEED = 2026

N_MAX_CANDIDATES = [500, 1000, 1500, 2000]   # N_max 扫描候选值
N_MAX_TRIALS_FULL = 100                      # 每个候选值的重复规划次数（全量）
N_MAX_TRIALS_QUICK = 20                      # 冒烟测试规模
CL_TRIALS_FULL = 15                          # 闭环实验：每（目标 × 噪声档 × 策略）重复次数
CL_TRIALS_QUICK = 2


# ============================ 1. 障碍物升级：2D 圆 -> 3D 圆柱 ============================
def generate_3d_cylinders(base_2d_obstacles, rng=None, z_range=(100.0, 300.0)):
    """
    把 2D 圆形障碍物列表扩展为 3D 圆柱体（模拟从地面向上生长的枝叶）。

    输入：base_2d_obstacles = [(cx, cy, r), ...]（2D 圆心 + 半径，单位 mm）
    输出：cylinders = [(x, y, r, z_min, z_max), ...]
         - XY 位置与半径不变，保证与 2D 版"同一张地图"可对照；
         - z_min = 0（枝叶贴地生长），z_max 在 z_range 内随机，模拟植株高低不一。
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)
    cylinders = []
    for (cx, cy, r) in base_2d_obstacles:
        z_max = float(rng.uniform(z_range[0], z_range[1]))
        cylinders.append((cx, cy, r, 0.0, z_max))
    return cylinders


def _cylinders_to_np(cylinders):
    """把圆柱列表转成 (K, 5) 的 numpy 数组，列序：cx, cy, r, z_min, z_max。"""
    return np.asarray(cylinders, dtype=np.float64).reshape(-1, 5)


def check_collision_3d(q_new, cylinders, R_robot):
    """
    单点 3D 碰撞检测（用户接口）。

    判定规则：
        XY 投影距圆柱轴线的距离 < r + R_robot
        且  Z 坐标落在 [z_min - R_robot, z_max + R_robot]
    同时成立即碰撞（返回 True）。
    """
    q = np.asarray(q_new, dtype=np.float64)
    for (cx, cy, r, z_min, z_max) in cylinders:
        if math.hypot(q[0] - cx, q[1] - cy) < r + R_robot \
                and z_min - R_robot <= q[2] <= z_max + R_robot:
            return True
    return False


def check_collision_3d_batch(points, cyl_np, R_robot):
    """
    批量 3D 碰撞检测（RRT 内部用，NumPy 向量化）。

    输入：points (M, 3)，cyl_np (K, 5) 列序 cx, cy, r, z_min, z_max
    输出：布尔数组 (M,)，True 表示该点碰撞。
    """
    if cyl_np.shape[0] == 0:
        return np.zeros(points.shape[0], dtype=bool)
    dx = points[:, 0, None] - cyl_np[None, :, 0]
    dy = points[:, 1, None] - cyl_np[None, :, 1]
    xy_hit = dx * dx + dy * dy < (cyl_np[None, :, 2] + R_robot) ** 2
    z = points[:, 2, None]
    z_hit = (z >= cyl_np[None, :, 3] - R_robot) & (z <= cyl_np[None, :, 4] + R_robot)
    return (xy_hit & z_hit).any(axis=1)


# ============================ 2. 3D RRT 核心 ============================
def dist_3d(p, q):
    """3D 欧氏距离（点对点）。"""
    return float(np.linalg.norm(np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64)))


def sample_free_space(rng):
    """
    3D 均匀采样：X/Y 范围与 2D 版完全一致（0~800, 0~600），
    Z 轴在 [0, 500] mm 内采样。返回 (x, y, z)。
    """
    return np.array([rng.uniform(WS_X_MIN, WS_X_MAX),
                     rng.uniform(WS_Y_MIN, WS_Y_MAX),
                     rng.uniform(WS_Z_MIN, WS_Z_MAX)])


def _segment_3d(q_a, q_b, cyl_np, R_robot, step):
    """
    线段 q_a -> q_b 的碰撞检测：按约 1 mm 间隔细分采样，
    任一中间点碰撞即返回 True。3D 线段-圆柱没有 2D 那样简单的解析式，
    细分到步长量级以下即可保证不穿模（圆柱半径 >= 20 mm >> 1 mm 间隔）。
    """
    n_sub = max(2, int(math.ceil(float(np.linalg.norm(q_b - q_a)) / 1.0)) + 1)
    t = np.linspace(0.0, 1.0, n_sub)[:, None]
    pts = q_a[None, :] * (1.0 - t) + q_b[None, :] * t
    return bool(check_collision_3d_batch(pts, cyl_np, R_robot).any())


def rrt_plan_3d(start, goal, cylinders, rng,
                step=STEP_3D, max_iter=N_MAX_3D, goal_bias=GOAL_BIAS,
                R_robot=ROBOT_RADIUS):
    """
    标准 3D RRT（与 rrt_with_vision.rrt_plan 的流程一一对应）：

        - 采样：3D 均匀采样（Z ∈ [0, 500]），goal_bias 概率直接采样目标；
        - 最近邻：树上全部节点与 q_rand 的 3D 欧氏距离（平方距离 argmin，向量化）；
        - 步长：沿 q_near -> q_rand 方向同步延伸 X/Y/Z，step=5 mm；
        - 碰撞：新节点 + 新线段（细分采样）经 check_collision_3d_batch 检测；
        - 到达：当新节点与目标的 3D 距离 <= step 且连线无碰撞时直接连接。

    返回：(nodes, path, iterations)
        nodes 为 (N, 3) numpy 数组（含起点），path 为 [(x, y, z), ...] 列表，
        失败时 path 为 None。调用方式与 2D 版一致，仅节点多了 Z 分量。
    """
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    cyl_np = _cylinders_to_np(cylinders)

    cap = max_iter + 2
    nodes = np.empty((cap, 3), dtype=np.float64)
    parents = np.full(cap, -1, dtype=np.int64)
    nodes[0] = start
    count = 1
    path = None

    for iterations in range(1, max_iter + 1):
        # --- 采样（3D）---
        if rng.random() < goal_bias:
            q_rand = goal
        else:
            q_rand = sample_free_space(rng)

        # --- 最近邻（3D 欧氏，平方距离 argmin 省一次开方）---
        diff = nodes[:count] - q_rand[None, :]
        near_i = int(np.einsum("ij,ij->i", diff, diff).argmin())
        q_near = nodes[near_i]

        # --- 步长延伸：X/Y/Z 同步 ---
        vec = q_rand - q_near
        d = float(np.linalg.norm(vec))
        if d < 1e-9:
            continue
        q_new = q_near + vec * (step / d) if d > step else q_rand

        # --- 碰撞检测（新节点 + 线段细分）---
        if check_collision_3d_batch(q_new[None, :], cyl_np, R_robot)[0]:
            continue
        if _segment_3d(q_near, q_new, cyl_np, R_robot, step):
            continue

        nodes[count] = q_new
        parents[count] = near_i
        count += 1

        # --- 到达：新节点与目标的 3D 距离 <= 步长且直连无碰撞 ---
        if float(np.linalg.norm(q_new - goal)) <= step \
                and not _segment_3d(q_new, goal, cyl_np, R_robot, step):
            if float(np.linalg.norm(q_new - goal)) > 1e-9:   # q_new 已是目标则不再重复追加
                nodes[count] = goal
                parents[count] = count - 1
                count += 1
            chain = []
            idx = count - 1
            while idx != -1:
                chain.append(tuple(nodes[idx]))
                idx = int(parents[idx])
            path = chain[::-1]
            break

    return nodes[:count], path, iterations


def path_length_3d(path):
    """3D 路径总长度 / mm。"""
    if not path:
        return 0.0
    return sum(dist_3d(path[i], path[i + 1]) for i in range(len(path) - 1))


# ============================ 3. 深度相机模拟（距离相关噪声）============================
def simulate_depth_camera_observation(target_true, k_noise=K_NOISE_DEFAULT, sigma_xy=SIGMA_XY,
                                      rng=None):
    """
    模拟无真实深度相机时的"点云"观测（伪 3D 的不确定性来源）。

    输入：target_true = [X_true, Y_true, Z_true]（真实 3D 坐标）
    输出：[X_obs, Y_obs, Z_obs]
        - X/Y：固定高斯噪声 N(0, sigma_xy^2)，sigma_xy = 5 mm；
        - Z ：高斯噪声 N(0, sigma_z^2)，sigma_z = k_noise * Z_true^2，
              即深度误差随距离平方增长（结构光/双目深度的典型特性）。
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)
    t = np.asarray(target_true, dtype=np.float64)
    obs = t + np.array([rng.normal(0.0, sigma_xy),
                        rng.normal(0.0, sigma_xy),
                        rng.normal(0.0, k_noise * t[2] ** 2)])
    return obs


# ============================ 4. N_max 扫描实验 ============================
def load_targets_xy():
    """读取 8 个实验目标的 XY 坐标（CSV 的 Z 列恒定 600 mm，本次不再使用）。"""
    targets = {}
    with open(os.path.join(DATA_DIR, "tomato_3d_coordinates.csv"),
              "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            targets[int(row["目标编号"])] = (float(row["物理X_mm"]), float(row["物理Y_mm"]))
    return targets


def run_nmax_scan(trials_per_value):
    """
    3D 搜索空间比 2D 大（体积 800×600×500），2D 版的 N_max=500 是否够用？
    在同一 3D 场景下扫描 N_max ∈ {500, 1000, 1500, 2000}，每个值跑 trials 次，
    输出成功率 / 平均耗时 / 平均节点数 / 平均路径长度，用数据回答。
    场景取最远的番茄 #9（407.4, 593.4），是 8 个目标里最难的一档。
    """
    targets = load_targets_xy()
    gx, gy = targets[9]
    goal = np.array([gx, gy, 340.0])           # Z 取冠层内部 340 mm（低于基座，需下探）

    # 2D 走廊式障碍生成来自 rrt_with_vision，其 rng 需 random.Random（randint 闭区间）
    base_2d = generate_obstacles((gx, gy), (0.0, 0.0), random.Random(SEED))
    cylinders = generate_3d_cylinders(base_2d, random.Random(SEED))
    print("N_max 扫描场景：目标 #9 (%.1f, %.1f, 340.0)，圆柱 %d 个（z_max %.0f~%.0f mm）"
          % (gx, gy, len(cylinders), min(c[4] for c in cylinders),
             max(c[4] for c in cylinders)))

    rows = []
    print("\n  N_max | 成功率 | 平均耗时ms | 平均节点 | 平均路径mm | 平均迭代")
    print("-" * 66)
    for n_max in N_MAX_CANDIDATES:
        ok = 0
        times, node_counts, lengths, iters = [], [], [], []
        for i in range(trials_per_value):
            rng = np.random.default_rng(SEED + 1000 * (N_MAX_CANDIDATES.index(n_max) + 1) + i)
            t0 = time.perf_counter()
            nodes, path, iterations = rrt_plan_3d(
                START_3D, goal, cylinders, rng, max_iter=n_max)
            dt = time.perf_counter() - t0
            times.append(dt)
            node_counts.append(len(nodes))
            iters.append(iterations)
            if path is not None:
                ok += 1
                lengths.append(path_length_3d(path))
        row = {"n_max": n_max, "trials": trials_per_value,
               "success_rate": ok / trials_per_value * 100.0,
               "mean_time_ms": mean(times) * 1000.0,
               "p95_time_ms": percentile(times, 0.95) * 1000.0,
               "mean_nodes": mean(node_counts),
               "mean_length": mean(lengths) if lengths else 0.0,
               "mean_iters": mean(iters)}
        rows.append(row)
        print("  %5d | %5.1f%% | %9.2f | %8.0f | %10.1f | %7.0f"
              % (n_max, row["success_rate"], row["mean_time_ms"], row["mean_nodes"],
                 row["mean_length"], row["mean_iters"]))

    with open(os.path.join(RESULT_DIR, "rrt_3d_nmax_scan.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N_max", "试验次数", "成功率_%", "平均耗时_ms", "P95耗时_ms",
                    "平均节点数", "平均路径长度_mm", "平均迭代次数"])
        for r in rows:
            w.writerow([r["n_max"], r["trials"], "%.1f" % r["success_rate"],
                        "%.2f" % r["mean_time_ms"], "%.2f" % r["p95_time_ms"],
                        "%.0f" % r["mean_nodes"], "%.1f" % r["mean_length"],
                        "%.0f" % r["mean_iters"]])
    print("\nN_max 扫描明细已保存：results/rrt_3d_nmax_scan.csv")
    return rows


# ============================ 5. 3D 开环 vs 事件触发闭环 ============================
def plan_with_retry_3d(start, goal, cylinders, rng, attempts=PLAN_ATTEMPTS):
    """3D 规划 + 失败换种子重试，返回 (path, 累计耗时, 是否成功)。"""
    total_dt = 0.0
    for _ in range(attempts):
        t0 = time.perf_counter()
        _nodes, path, _iters = rrt_plan_3d(start, goal, cylinders, rng)
        total_dt += time.perf_counter() - t0
        if path is not None:
            return path, total_dt, True
    return None, total_dt, False


def run_open_loop_3d(target_true, cylinders, k_noise, rng):
    """开环：只观测一次，规划一次，按路径盲走，误差完全由首帧噪声决定。"""
    obs = simulate_depth_camera_observation(target_true, k_noise, rng=rng)
    path, plan_dt, ok = plan_with_retry_3d(START_3D, obs, cylinders, rng)
    if not ok:
        return None
    end = np.asarray(path[-1])
    return {"success": True,
            "error": dist_3d(end, target_true),
            "corrections": 0,
            "plan_time": plan_dt,
            "exec_length": path_length_3d(path),
            "steps": len(path) - 1}


def run_closed_loop_3d(target_true, cylinders, k_noise, rng):
    """
    3D 事件触发闭环视觉伺服：
        每走一个路径点 -> 3D 深度相机观测一帧 -> 多帧均值更新估计
        -> 估计相对当前规划目标的 **3D 欧氏距离** 超过 3 mm 死区才重规划。
    """
    p = START_3D.copy()
    obs_sum = np.zeros(3)
    n_obs = 0
    path = None
    planned_goal = None
    idx = 0
    corrections = 0
    plan_time = 0.0
    exec_length = 0.0
    steps = 0

    while steps < MAX_STEPS:
        steps += 1
        obs = simulate_depth_camera_observation(target_true, k_noise, rng=rng)
        obs_sum += obs
        n_obs += 1
        estimate = obs_sum / n_obs

        if path is None:
            path, dt, ok = plan_with_retry_3d(p, estimate, cylinders, rng)
            plan_time += dt
            if not ok:
                return None
            planned_goal = estimate.copy()
            idx = 0
        elif np.linalg.norm(estimate - planned_goal) > DEADBAND_3D:   # 3D 欧氏死区
            new_path, dt, ok = plan_with_retry_3d(p, estimate, cylinders, rng)
            plan_time += dt
            if ok:
                path, planned_goal, idx = new_path, estimate.copy(), 0
                corrections += 1

        if idx + 1 < len(path):
            prev = p.copy()
            idx += 1
            p = np.asarray(path[idx])
            exec_length += dist_3d(prev, p)
            continue

        if dist_3d(p, estimate) <= STOP_TOL_3D:
            break
        new_path, dt, ok = plan_with_retry_3d(p, estimate, cylinders, rng)
        plan_time += dt
        if not ok:
            break
        path, planned_goal, idx = new_path, estimate.copy(), 0
        corrections += 1

    return {"success": True,
            "error": dist_3d(p, target_true),
            "corrections": corrections,
            "plan_time": plan_time,
            "exec_length": exec_length,
            "steps": steps}


def run_closed_loop_experiment(trials_per_case, z_range=(100.0, 300.0), suffix=""):
    """
    3D 闭环对比实验：8 个目标 × 3 个噪声档（k ∈ {0, 1e-4, 3e-4}）× 2 策略。
    每个目标的 Z_true 在 [280, 480] 内随机给定并全程固定（同一目标所有噪声档
    面对同一个真实 3D 位置与同一组圆柱，对比公平）。

    z_range 控制圆柱的 z_max 范围，suffix 用于区分不同压力场景的输出文件。
    """
    targets = load_targets_xy()
    master = np.random.default_rng(SEED)
    rows = []

    for tid in TARGET_IDS:
        gx, gy = targets[tid]
        z_true = float(master.uniform(Z_TARGET_RANGE[0], Z_TARGET_RANGE[1]))
        target_true = np.array([gx, gy, z_true])
        base_2d = generate_obstacles((gx, gy), (0.0, 0.0),
                                     random.Random(SEED + tid))   # 每目标固定地图
        cylinders = generate_3d_cylinders(base_2d, random.Random(SEED + tid),
                                          z_range=z_range)
        n_block = sum(1 for c in cylinders if c[4] >= START_3D[2])
        print("目标 #%-3d 圆柱 %d 个，其中 %d 个覆盖起点高度 400 mm"
              % (tid, len(cylinders), n_block))

        for k_noise in K_NOISE_LEVELS:
            for strategy, runner in (("开环", run_open_loop_3d),
                                     ("闭环", run_closed_loop_3d)):
                for i in range(trials_per_case):
                    rng = np.random.default_rng(SEED + 10000 * tid + 100 * i)
                    rec = runner(target_true, cylinders, k_noise, rng)
                    if rec is None:
                        rows.append({"target_id": tid, "k_noise": k_noise,
                                     "strategy": strategy, "success": False,
                                     "error": None, "corrections": None,
                                     "plan_time": None, "exec_length": None,
                                     "steps": None})
                        continue
                    rows.append({"target_id": tid, "k_noise": k_noise,
                                 "strategy": strategy, "success": True,
                                 "error": rec["error"], "corrections": rec["corrections"],
                                 "plan_time": rec["plan_time"],
                                 "exec_length": rec["exec_length"], "steps": rec["steps"]})

    with open(os.path.join(RESULT_DIR, "cl_sim_3d_trials%s.csv" % suffix), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["目标编号", "噪声系数k", "策略", "是否成功", "最终误差_mm",
                    "路径修正次数", "规划总耗时_s", "执行路径长度_mm", "观测步数"])
        for r in rows:
            w.writerow([r["target_id"], r["k_noise"], r["strategy"],
                        "成功" if r["success"] else "失败",
                        "%.3f" % r["error"] if r["error"] is not None else "",
                        r["corrections"] if r["corrections"] is not None else "",
                        "%.6f" % r["plan_time"] if r["plan_time"] is not None else "",
                        "%.2f" % r["exec_length"] if r["exec_length"] is not None else "",
                        r["steps"]])
    print("3D 闭环逐次明细已保存：results/cl_sim_3d_trials%s.csv" % suffix)

    summary = []
    with open(os.path.join(RESULT_DIR, "cl_sim_3d_summary%s.csv" % suffix), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["噪声系数k", "策略", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        print("\n  k_noise | 策略 | 成功率 | 平均误差mm | P95误差mm | 平均修正次数 | 平均规划耗时s")
        print("-" * 78)
        for k_noise in K_NOISE_LEVELS:
            for strategy in ("开环", "闭环"):
                recs = [r for r in rows if r["k_noise"] == k_noise
                        and r["strategy"] == strategy and r["success"]]
                total = trials_per_case * len(TARGET_IDS)
                errs = [r["error"] for r in recs]
                corr = [r["corrections"] for r in recs]
                times = [r["plan_time"] for r in recs]
                lens = [r["exec_length"] for r in recs]
                row = {"k_noise": k_noise, "strategy": strategy, "n": len(recs),
                       "success_rate": len(recs) / total * 100.0,
                       "mean_error": mean(errs), "std_error": std(errs),
                       "p95_error": percentile(errs, 0.95),
                       "mean_corr": mean(corr), "mean_plan": mean(times),
                       "mean_len": mean(lens)}
                summary.append(row)
                w.writerow([row["k_noise"], row["strategy"], row["n"],
                            "%.1f" % row["success_rate"], "%.3f" % row["mean_error"],
                            "%.3f" % row["std_error"], "%.3f" % row["p95_error"],
                            "%.2f" % row["mean_corr"], "%.6f" % row["mean_plan"],
                            "%.2f" % row["mean_len"]])
                print("  %.4f | %s | %5.1f%% | %9.2f | %8.2f | %11.2f | %12.4f"
                      % (k_noise, strategy, row["success_rate"], row["mean_error"],
                         row["p95_error"], row["mean_corr"], row["mean_plan"]))
    print("\n3D 闭环汇总表已保存：results/cl_sim_3d_summary%s.csv" % suffix)
    return summary


# ============================ 6. 伪 3D 可视化（IEEE 出版级）============================
TREE_COLOR = "#8FA3AD"       # 搜索树：青灰色，与障碍绿明确区分、退为背景
TREE_VISIBLE = 220           # 搜索树最多画多少条边（抽稀，保持图面干净）


def _draw_cylinder_surface(ax, cx, cy, r, z_min, z_max, color, alpha):
    """用 plot_surface 构造半透明圆柱面（侧面 + 顶盖），适合论文插图。"""
    theta = np.linspace(0.0, 2.0 * np.pi, 64)
    zz = np.linspace(z_min, z_max, 12)
    theta_g, z_g = np.meshgrid(theta, zz)
    x_side = cx + r * np.cos(theta_g)
    y_side = cy + r * np.sin(theta_g)
    ax.plot_surface(x_side, y_side, z_g, color=color, alpha=alpha,
                    linewidth=0, antialiased=True, shade=False)
    # 顶盖 + 底缘轮廓线：让圆柱在俯视图/透视图中有清晰的几何边界
    ax.plot(cx + r * np.cos(theta), cy + r * np.sin(theta),
            np.full_like(theta, z_max), color="#3F6B3C",
            linewidth=0.8, alpha=0.7, zorder=3)
    ax.plot(cx + r * np.cos(theta), cy + r * np.sin(theta),
            np.full_like(theta, z_min), color="#3F6B3C",
            linewidth=0.8, alpha=0.7, zorder=3)


def _style_3d_ax(ax, elev, azim, xlim, ylim, zlim, label_size=9, tick_size=7):
    """白底、浅网格、视角、坐标轴标签——IEEE 风格基础设置。"""
    ax.set_facecolor("white")
    ax.view_init(elev=elev, azim=azim)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white")
        pane.set_edgecolor("#bbbbbb")
        pane.set_alpha(1.0)
    ax.xaxis._axinfo["grid"].update(color="#e0e0e0", linestyle=":", linewidth=0.7)
    ax.yaxis._axinfo["grid"].update(color="#e0e0e0", linestyle=":", linewidth=0.7)
    ax.zaxis._axinfo["grid"].update(color="#e0e0e0", linestyle=":", linewidth=0.7)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(zlim)
    ax.set_xlabel("X (mm)", fontsize=label_size, labelpad=4)
    ax.set_ylabel("Y (mm)", fontsize=label_size, labelpad=4)
    ax.set_zlabel("Z (mm)", fontsize=label_size, labelpad=4)
    ax.tick_params(labelsize=tick_size, pad=1)


def _add_legend_3d(ax, fontsize=7):
    """用代理句柄在 3D 图中加图例（mplot3d 对 plot_surface 不自动生成图例项）。"""
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#C0392B", linewidth=2.2, label="Path"),
        Line2D([0], [0], color=TREE_COLOR, linewidth=1.0, alpha=0.8, label="Search tree"),
        Line2D([0], [0], marker="^", color="black", linestyle="None",
               markersize=7, label="Start"),
        Line2D([0], [0], marker="*", color="#C0392B", linestyle="None",
               markersize=10, markeredgecolor="white", markeredgewidth=0.8,
               label="Target"),
        Line2D([0], [0], marker="s", color="#5D8F5A", linestyle="None",
               markersize=8, alpha=0.5, label="Cylindrical obstacles"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=fontsize, frameon=False,
              bbox_to_anchor=(0.0, 0.98), ncol=1)


def plot_3d_figures(start, goal, cylinders, nodes, path, parents=None):
    """
    生成两张论文插图：
        rrt_3d_perspective.png   3D 透视图（elev=30, azim=45）
        rrt_3d_topview.png       XY 俯视投影（对照原 2D 结果）
    nodes 为 (N,3) 数组，parents 为其父指针数组（缺省时只画路径不画树）。
    """
    plt.rcParams.update({"font.family": "Times New Roman",
                         "font.size": 7.0 if ONECOL_3D else 8.0,
                         "axes.unicode_minus": False})
    os.makedirs(OUT_FIG_DIR, exist_ok=True)

    margin = 40.0
    xlim = (min(start[0], goal[0]) - margin, max(start[0], goal[0]) + margin)
    ylim = (min(start[1], goal[1]) - margin, max(start[1], goal[1]) + margin)
    zlim = (WS_Z_MIN, WS_Z_MAX)
    tree_edges = _tree_edges(nodes, parents) if parents is not None else []

    # 单栏版：3.35 in 宽、按落纸尺寸设计；图例交给图注，XY 投影做成内嵌小图
    if ONECOL_3D:
        fig_persp, fig_top = (3.35, 2.40), (3.35, 2.90)
        label_size, tick_size, marker_scale = 7.0, 5.8, 0.75
    else:
        fig_persp, fig_top = (6.8, 5.6), (6.0, 5.2)
        label_size, tick_size, marker_scale = 9.0, 7.0, 1.0

    def _draw_scene(ax, show_tree=True):
        for (cx, cy, r, z_min, z_max) in cylinders:
            _draw_cylinder_surface(ax, cx, cy, r, z_min, z_max,
                                   color="#5D8F5A", alpha=0.22)
        if show_tree and tree_edges:
            step_idx = max(1, len(tree_edges) // TREE_VISIBLE)
            for i in range(0, len(tree_edges), step_idx):
                a, b = tree_edges[i]
                ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=TREE_COLOR,
                        linewidth=0.35 if ONECOL_3D else 0.4,
                        alpha=0.45, zorder=1)
        if path:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            pz = [p[2] for p in path]
            ax.plot(px, py, pz, color="#C0392B",
                    linewidth=1.8 if ONECOL_3D else 2.2, zorder=6)
        ax.plot([start[0]], [start[1]], [start[2]], marker="^", color="black",
                markersize=7 * marker_scale, linestyle="None", zorder=8)
        ax.plot([goal[0]], [goal[1]], [goal[2]], marker="*", color="#C0392B",
                markersize=11 * marker_scale, markeredgecolor="white",
                markeredgewidth=0.6, linestyle="None", zorder=8)

    # ---- 透视图 ----
    fig = plt.figure(figsize=fig_persp)
    ax = fig.add_subplot(111, projection="3d")
    _draw_scene(ax, show_tree=True)
    _style_3d_ax(ax, elev=30, azim=45, xlim=xlim, ylim=ylim, zlim=zlim,
                 label_size=label_size, tick_size=tick_size)
    if not ONECOL_3D:
        _add_legend_3d(ax, fontsize=7)
    fig.tight_layout()
    if ONECOL_3D:
        # 给左侧 Z 轴标签留出空间，避免被裁切
        fig.subplots_adjust(left=0.13, right=0.99, bottom=0.10, top=0.99)
        # 内嵌 XY 投影：替代单独的第二张图，节省版面
        ax_in = fig.add_axes([0.62, 0.56, 0.37, 0.37])
        for (cx, cy, r, z_min, z_max) in cylinders:
            ax_in.add_patch(Circle((cx, cy), r, facecolor="#5D8F5A",
                                   edgecolor="#3F6B3C", alpha=0.28, linewidth=0.6))
        if path:
            ax_in.plot([p[0] for p in path], [p[1] for p in path],
                       color="#C0392B", linewidth=1.1)
        ax_in.plot(start[0], start[1], marker="^", color="black",
                   markersize=4, linestyle="None")
        ax_in.plot(goal[0], goal[1], marker="*", color="#C0392B",
                   markersize=6, markeredgecolor="white", markeredgewidth=0.4,
                   linestyle="None")
        ax_in.set_xlim(xlim)
        ax_in.set_ylim(ylim)
        ax_in.set_aspect("equal", adjustable="box")
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        ax_in.set_facecolor("white")
        for spine in ax_in.spines.values():
            spine.set_edgecolor("#888888")
            spine.set_linewidth(0.5)
        ax_in.text(0.04, 0.95, "XY", transform=ax_in.transAxes, fontsize=5.5,
                   ha="left", va="top", color="#333333")
    persp_path = os.path.join(OUT_FIG_DIR, "rrt_3d_perspective.png")
    fig.savefig(persp_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("3D 透视图已保存：%s" % persp_path)

    # ---- XY 俯视投影（2D，便于与 2D 结果逐项对照）----
    fig, ax2 = plt.subplots(figsize=fig_top)
    for (cx, cy, r, z_min, z_max) in cylinders:
        ax2.add_patch(Circle((cx, cy), r, facecolor="#5D8F5A", edgecolor="#3F6B3C",
                             alpha=0.25, linewidth=0.8))
    if path:
        ax2.plot([p[0] for p in path], [p[1] for p in path],
                 color="#C0392B", linewidth=1.8, zorder=6)
    ax2.plot(start[0], start[1], marker="^", color="black",
             markersize=7 * marker_scale, linestyle="None", zorder=8)
    ax2.plot(goal[0], goal[1], marker="*", color="#C0392B",
             markersize=11 * marker_scale, markeredgecolor="white",
             markeredgewidth=0.6, linestyle="None", zorder=8)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(xlim)
    ax2.set_ylim(ylim)
    ax2.set_xlabel("X (mm)", fontsize=label_size)
    ax2.set_ylabel("Y (mm)", fontsize=label_size)
    ax2.tick_params(labelsize=tick_size)
    ax2.grid(True, linestyle=":", linewidth=0.6, color="#dddddd")
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    fig.tight_layout()
    top_path = os.path.join(OUT_FIG_DIR, "rrt_3d_topview.png")
    fig.savefig(top_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("XY 俯视图已保存：%s" % top_path)


def _tree_edges(nodes, parents):
    """由 (N,3) 节点与父指针数组生成 [(p_i, p_parent), ...] 线段列表。"""
    edges = []
    for i in range(1, len(nodes)):
        if parents[i] >= 0:
            edges.append((nodes[int(parents[i])], nodes[i]))
    return edges


# ============================ 7. 主流程 ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="冒烟测试：小规模快速验证")
    args = ap.parse_args()

    nmax_trials = N_MAX_TRIALS_QUICK if args.quick else N_MAX_TRIALS_FULL
    cl_trials = CL_TRIALS_QUICK if args.quick else CL_TRIALS_FULL
    print("=" * 68)
    print("伪 3D 仿真升级实验（%s模式）" % ("冒烟" if args.quick else "全量"))
    print("=" * 68)

    # ---------- 实验一：N_max 扫描 ----------
    run_nmax_scan(nmax_trials)

    # ---------- 实验二：3D 开环 vs 事件触发闭环 ----------
    run_closed_loop_experiment(cl_trials)

    # ---------- 实验三：示例规划 + 两张论文图 ----------
    targets = load_targets_xy()
    gx, gy = targets[9]
    goal = np.array([gx, gy, 340.0])
    base_2d = generate_obstacles((gx, gy), (0.0, 0.0), random.Random(SEED))
    cylinders = generate_3d_cylinders(base_2d, random.Random(SEED),
                                      z_range=(400.0, 500.0))

    nodes = parents = path = None
    for attempt in range(PLAN_ATTEMPTS):
        rng = np.random.default_rng(SEED + 7 * (attempt + 1))
        t0 = time.perf_counter()
        nodes, parents, path, iters = rrt_plan_3d_with_parents(
            START_3D, goal, cylinders, rng, max_iter=N_MAX_3D)
        dt = time.perf_counter() - t0
        if path is not None:
            print("\n示例 3D 规划成功（种子 %d）：耗时 %.1f ms，路径 %.1f mm，"
                  "节点 %d，迭代 %d"
                  % (SEED + 7 * (attempt + 1), dt * 1000.0,
                     path_length_3d(path), len(nodes), iters))
            break
    if path is None:
        print("示例规划失败，仅绘制障碍物。")
    plot_3d_figures(START_3D, goal, cylinders, nodes, path, parents)

    print("\n全部完成。数据文件在 results/，图在 results/figures_3d/。")


def rrt_plan_3d_with_parents(start, goal, cylinders, rng,
                             step=STEP_3D, max_iter=N_MAX_3D, goal_bias=GOAL_BIAS,
                             R_robot=ROBOT_RADIUS):
    """带父指针返回的 3D RRT（绘图用），返回 (nodes, parents, path, iterations)。"""
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    cyl_np = _cylinders_to_np(cylinders)
    cap = max_iter + 2
    nodes = np.empty((cap, 3), dtype=np.float64)
    parents = np.full(cap, -1, dtype=np.int64)
    nodes[0] = start
    count = 1
    path = None

    for iterations in range(1, max_iter + 1):
        if rng.random() < goal_bias:
            q_rand = goal
        else:
            q_rand = sample_free_space(rng)
        diff = nodes[:count] - q_rand[None, :]
        near_i = int(np.einsum("ij,ij->i", diff, diff).argmin())
        q_near = nodes[near_i]
        vec = q_rand - q_near
        d = float(np.linalg.norm(vec))
        if d < 1e-9:
            continue
        q_new = q_near + vec * (step / d) if d > step else q_rand
        if check_collision_3d_batch(q_new[None, :], cyl_np, R_robot)[0]:
            continue
        if _segment_3d(q_near, q_new, cyl_np, R_robot, step):
            continue
        nodes[count] = q_new
        parents[count] = near_i
        count += 1
        if float(np.linalg.norm(q_new - goal)) <= step \
                and not _segment_3d(q_new, goal, cyl_np, R_robot, step):
            if float(np.linalg.norm(q_new - goal)) > 1e-9:   # q_new 已是目标则不再重复追加
                nodes[count] = goal
                parents[count] = count - 1
                count += 1
            chain = []
            idx = count - 1
            while idx != -1:
                chain.append(tuple(nodes[idx]))
                idx = int(parents[idx])
            path = chain[::-1]
            break
    return nodes[:count], parents[:count], path, iterations


if __name__ == "__main__":
    main()
