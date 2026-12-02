# -*- coding: utf-8 -*-
"""
番茄采摘机器人 —— 机械臂 RRT 路径规划模块（纯软件仿真）

流程：
    1. 读取视觉模块输出的 tomato_3d_coordinates.csv，取第一个番茄的物理坐标作为目标点；
    2. 在起点 (0, 0) 与目标点之间的 2D 区域内随机生成 6~8 个圆形障碍物（模拟枝叶）；
    3. 运行标准 RRT 算法，搜索一条从基座到番茄的无碰撞路径；
    4. 终端打印规划耗时、路径长度、搜索树节点数（论文 Results 用数据）；
    5. Matplotlib 绘制搜索树、障碍物与最终路径。

运行环境：Python 3.10 + numpy + matplotlib，无需任何机器人仿真库。
"""

import csv
import math
import os
import random
import time

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ============================ 0. 全局参数 ============================
STEP = 5.0            # RRT 扩展步长（毫米）
MAX_ITER = 500        # 单次 RRT 的最大迭代次数（相当于实时性时间上限，超时即判失败）
GOAL_BIAS = 0.20      # 目标偏置概率：20% 的采样直接取目标点，加快收敛
MAX_ATTEMPTS = 5      # 若一次规划失败，换随机种子重试的最大次数
SEED = 42             # 随机种子；改成 None 则每次运行结果都不同

# 视场假设法建立的工作空间（毫米），与视觉模块的换算尺度保持一致
WS_X_MIN, WS_X_MAX = 0.0, 800.0
WS_Y_MIN, WS_Y_MAX = 0.0, 600.0

ROBOT_RADIUS = 0.0    # 机械臂末端/连杆的安全半径（设为 0 表示按障碍物原始半径检测）
CSV_NAME = "tomato_3d_coordinates.csv"

# ---------------- 运行模式 ----------------
RUN_BENCHMARK = True   # True = 鲁棒性测试（同一环境连续多次，不弹窗出图）
                       # False = 单次规划并绘制仿真图（原来的用法）
BENCHMARK_RUNS = 500   # 鲁棒性测试的重复次数
OBSTACLE_SEED = 42     # 固定障碍物环境的种子：所有测试共用同一组枝叶
DETAIL_CSV = "rrt_500_runs.csv"                 # 逐次明细，存到 results/
TIME_PLOT = "planning_time_distribution.png"    # 规划时间分布图，存到 results/

# ---------------- 目录结构 ----------------
#   tomato_yolo and RRT/
#   ├── code/     本脚本
#   ├── data/     视觉模块输出的坐标 CSV
#   └── results/  运行生成的图片
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")


# ============================ 1. 视觉接口：读取目标点 ============================
def find_csv(filename):
    """依次在 data/、脚本目录、当前工作目录、用户主目录中查找 CSV 文件。"""
    candidates = [
        os.path.join(DATA_DIR, filename),
        os.path.join(SCRIPT_DIR, filename),
        os.path.join(os.getcwd(), filename),
        os.path.join(os.path.expanduser("~"), filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "未找到 %s，请确认视觉模块输出的文件与脚本放在同一目录下。\n已尝试路径：\n%s"
        % (filename, "\n".join(candidates))
    )


def load_goal(filename=CSV_NAME):
    """读取第一行数据，返回 (id, 物理X_mm, 物理Y_mm, 物理Z_mm)。"""
    path = find_csv(filename)
    # utf-8-sig 可兼容 Excel / pandas 导出的 BOM 头
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        row = next(reader, None)
        if row is None:
            raise ValueError("%s 中没有数据行。" % path)

        def pick(*keys):
            """兼容不同表头写法（含空格 / 英文别名）。"""
            for k in keys:
                if k in row and row[k] not in (None, ""):
                    return float(row[k])
            raise KeyError("表头缺少字段：%s，实际表头为 %s" % (keys, reader.fieldnames))

        goal_id = row.get("目标编号", "1")
        x = pick("物理X_mm", "物理X", "X_mm")
        y = pick("物理Y_mm", "物理Y", "Y_mm")
        z = pick("物理Z_mm", "物理Z", "Z_mm") if ("物理Z_mm" in row or "物理Z" in row or "Z_mm" in row) else 0.0
    print("已读取视觉目标：%s（来自 %s）" % (path, filename))
    return goal_id, x, y, z


# ============================ 2. 环境建模：枝叶障碍物 ============================
def generate_obstacles(goal, start, rng):
    """
    在起点与终点之间随机生成 6~8 个圆形障碍物。
    约束：1) 终点不在任何圆内（含安全余量），否则永远无法到达；
          2) 起点也不在任何圆内，避免机械臂一出发就碰撞。
    """
    n = rng.randint(6, 8)
    # 把采样区域限制在起点-终点构成的走廊附近，让障碍物真正"挡路"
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

        # 终点必须留出足够余量（半径 + 1.5 个步长），保证目标点可被连接
        if math.hypot(goal[0] - cx, goal[1] - cy) < r + 1.5 * STEP:
            continue
        if math.hypot(start[0] - cx, start[1] - cy) < r + STEP:
            continue
        # 障碍物之间不重叠，图形更清晰
        if any(math.hypot(cx - ox, cy - oy) < r + orr + 10.0 for ox, oy, orr in obstacles):
            continue
        obstacles.append((cx, cy, r))
    return obstacles


# ============================ 3. RRT 算法核心 ============================
def dist(p, q):
    """两点欧氏距离。"""
    return math.hypot(p[0] - q[0], p[1] - q[1])


def point_collision(p, obstacles, inflate=0.0):
    """判断点是否落在任一圆形障碍物内部。"""
    for ox, oy, r in obstacles:
        if math.hypot(p[0] - ox, p[1] - oy) < r + inflate:
            return True
    return False


def point_segment_distance(pt, a, b):
    """点到线段的最短距离，用于线段-圆碰撞检测。"""
    ax, ay = a
    bx, by = b
    px, py = pt
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:           # 线段退化为一个点
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))        # 投影点限制在线段内
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


def segment_collision(a, b, obstacles, inflate=0.0):
    """判断线段 a->b 是否与任一圆形障碍物相交。"""
    for ox, oy, r in obstacles:
        if point_segment_distance((ox, oy), a, b) < r + inflate:
            return True
    return False


def steer_from(p_from, p_to, step):
    """
    从 p_from 朝 p_to 方向前进至多 step 距离。
    若两点距离本身小于 step，则直接返回 p_to。
    """
    d = dist(p_from, p_to)
    if d <= step:
        return p_to
    ratio = step / d
    return (p_from[0] + (p_to[0] - p_from[0]) * ratio,
            p_from[1] + (p_to[1] - p_from[1]) * ratio)


def nearest_node_index(nodes, p):
    """在搜索树中寻找距离 p 最近的节点（返回下标）。"""
    best_i, best_d = 0, float("inf")
    for i, node in enumerate(nodes):
        d = dist(node, p)
        if d < best_d:
            best_i, best_d = i, d
    return best_i


def rrt_plan(start, goal, obstacles, rng,
             step=STEP, max_iter=MAX_ITER, goal_bias=GOAL_BIAS):
    """
    标准 RRT：
        - 每轮随机采样（以 goal_bias 的概率直接采样目标点，即目标偏置）；
        - 找到树上最近节点，朝采样点扩展一个步长；
        - 新节点须不落入障碍物，且连线不与障碍物相交；
        - 当新节点与终点的距离小于步长时，尝试直接连接到终点。
    返回：(nodes, path, iterations)，失败时 path 为 None。
    nodes 中元素为 (x, y, parent_index)，根节点的 parent 为 -1。
    """
    nodes = [(start[0], start[1], -1)]
    path = None
    iterations = 0

    for iterations in range(1, max_iter + 1):
        # --- 采样 ---
        if rng.random() < goal_bias:
            q_rand = goal
        else:
            q_rand = (rng.uniform(WS_X_MIN, WS_X_MAX),
                      rng.uniform(WS_Y_MIN, WS_Y_MAX))

        # --- 最近邻 + 扩展一个步长 ---
        near_i = nearest_node_index(nodes, q_rand)
        q_near = (nodes[near_i][0], nodes[near_i][1])
        q_new = steer_from(q_near, q_rand, step)

        if dist(q_near, q_new) < 1e-9:
            continue

        # --- 碰撞检测（节点 + 连线）---
        if point_collision(q_new, obstacles, ROBOT_RADIUS):
            continue
        if segment_collision(q_near, q_new, obstacles, ROBOT_RADIUS):
            continue

        nodes.append((q_new[0], q_new[1], near_i))

        # --- 目标偏置：足够接近终点时尝试直接连接 ---
        if dist(q_new, goal) <= step and not segment_collision(q_new, goal, obstacles, ROBOT_RADIUS):
            nodes.append((goal[0], goal[1], len(nodes) - 1))
            # 回溯父节点得到完整路径
            chain, idx = [], len(nodes) - 1
            while idx != -1:
                chain.append((nodes[idx][0], nodes[idx][1]))
                idx = nodes[idx][2]
            path = chain[::-1]
            break

    return nodes, path, iterations


def path_length(path):
    """路径总长度（毫米），相邻节点欧氏距离之和。"""
    return sum(dist(path[i], path[i + 1]) for i in range(len(path) - 1))


# ============================ 4. 可视化 ============================
def plot_result(start, goal, obstacles, nodes, path, save_path=None):
    """绘制障碍物、搜索树、最终路径、起点与终点。"""
    # 中文显示设置（Windows 常见字体）
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 7.5))

    # 1) 障碍物：绿色半透明圆
    for i, (ox, oy, r) in enumerate(obstacles):
        ax.add_patch(Circle((ox, oy), r, facecolor="green", edgecolor="darkgreen",
                            alpha=0.25, linewidth=1.2,
                            label="枝叶障碍物" if i == 0 else None))

    # 2) 搜索树：细绿线
    first_tree = True
    for i, (nx, ny, parent) in enumerate(nodes):
        if parent < 0:
            continue
        px, py = nodes[parent][0], nodes[parent][1]
        ax.plot([px, nx], [py, ny], color="green", linewidth=0.7, alpha=0.7,
                label="RRT 搜索树" if first_tree else None)
        first_tree = False

    # 3) 最终路径：红色粗线
    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, color="red", linewidth=2.5, label="规划路径", zorder=5)
        ax.plot(xs, ys, "o", color="red", markersize=1.5, zorder=5)

    # 4) 起点（黑色三角形）与终点（红色五角星）
    ax.plot(start[0], start[1], marker="^", color="black", markersize=13,
            linestyle="None", label="起点（机械臂基座）", zorder=6)
    ax.plot(goal[0], goal[1], marker="*", color="red", markersize=18,
            linestyle="None", label="终点（番茄）", zorder=6)

    # 5) 坐标轴、网格、图例
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X 方向 / mm")
    ax.set_ylabel("Y 方向 / mm")
    title = "番茄采摘机械臂 RRT 路径规划仿真"
    if path:
        title += "\n路径长度 %.1f mm ｜ 搜索树节点 %d" % (path_length(path), len(nodes))
    else:
        title += "\n未找到可行路径"
    ax.set_title(title, fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.4)

    # 坐标范围按内容自适应
    all_x = [start[0], goal[0]] + [o[0] + o[2] for o in obstacles] + [o[0] - o[2] for o in obstacles]
    all_y = [start[1], goal[1]] + [o[1] + o[2] for o in obstacles] + [o[1] - o[2] for o in obstacles]
    ax.set_xlim(min(all_x) - 40, max(all_x) + 40)
    ax.set_ylim(min(all_y) - 40, max(all_y) + 40)

    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)   # 保证 results/ 存在
        fig.savefig(save_path, dpi=300)   # 300 dpi，可直接用于论文
        print("仿真图已保存：%s" % save_path)

    plt.show()


# ============================ 5. 主流程 ============================
def mean(values):
    """算术平均；空列表返回 0。"""
    return sum(values) / len(values) if values else 0.0


def std(values):
    """总体标准差，用于论文里给均值配一个波动范围。"""
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def median(values):
    """中位数（对 RRT 的长尾分布比均值更有代表性）。"""
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def percentile(values, q):
    """分位数（线性插值，与 numpy.percentile 默认算法一致）；q 取 0~1。"""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def save_detail_csv(records, path):
    """把逐次明细写成 CSV，编码带 BOM，Excel 直接双击可读。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["序号", "随机种子", "是否成功", "规划耗时_s",
                         "路径长度_mm", "搜索树节点数", "迭代次数"])
        for r in records:
            writer.writerow([r["idx"], r["seed"], "成功" if r["success"] else "失败",
                             "%.6f" % r["time"],
                             "%.2f" % r["length"] if r["length"] is not None else "",
                             r["nodes"], r["iters"]])
    print("明细已保存：%s" % path)


def plot_time_distribution(times, success_rate, path):
    """
    规划时间分布图：左侧直方图 + 右侧箱线图，共同说明 RRT 的"长尾"特性。
    只保存文件，不弹窗（批量测试不该被 50 个窗口打断）。
    """
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    avg, med = mean(times), median(times)
    fig, (ax_hist, ax_box) = plt.subplots(
        1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})

    # ---------- 左：直方图 ----------
    counts, bins, _ = ax_hist.hist(times, bins=20, color="#4C82B8",
                                   edgecolor="white", alpha=0.85)
    ax_hist.axvline(avg, color="red", linestyle="--", linewidth=1.8,
                    label="均值 %.4f s" % avg)
    ax_hist.axvline(med, color="green", linestyle="-.", linewidth=1.8,
                    label="中位数 %.4f s" % med)
    # 把长尾一侧的极值标出来
    ax_hist.annotate("长尾：个别样本需\n反复试错才连通目标",
                     xy=(max(times), 1), xytext=(max(times) * 0.62, max(counts) * 0.55),
                     arrowprops=dict(arrowstyle="->", color="gray", lw=1.2),
                     fontsize=9, color="gray")
    ax_hist.set_xlabel("单次规划耗时 / s")
    ax_hist.set_ylabel("频数")
    ax_hist.set_title("规划耗时直方图（%d 次，成功率 %.1f%%）" % (len(times), success_rate),
                      fontsize=11)
    ax_hist.grid(True, linestyle="--", alpha=0.35)
    ax_hist.legend(loc="upper right", fontsize=9)

    # ---------- 右：箱线图 ----------
    ax_box.boxplot(times, patch_artist=True, widths=0.45,
                   flierprops=dict(marker="o", markerfacecolor="#D9534F",
                                   markeredgecolor="#D9534F", markersize=5),
                   medianprops=dict(color="green", linewidth=1.8),
                   boxprops=dict(facecolor="#A8C6E8", edgecolor="#4C82B8"),
                   whiskerprops=dict(color="#4C82B8"),
                   capprops=dict(color="#4C82B8"))
    ax_box.set_xticks([1])
    ax_box.set_xticklabels(["50 次运行"])
    ax_box.set_ylabel("规划耗时 / s")
    ax_box.set_title("耗时箱线图", fontsize=11)
    ax_box.grid(True, linestyle="--", alpha=0.35, axis="y")

    fig.suptitle("RRT 规划耗时分布（上限 %d 次迭代）" % MAX_ITER, fontsize=13)
    fig.tight_layout()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)          # 关闭图形对象，避免后台堆积窗口
    print("耗时分布图已保存：%s" % path)


def run_benchmark(start, goal, obstacles, runs=BENCHMARK_RUNS):
    """
    鲁棒性测试：障碍物环境固定，RRT 用不同随机种子连跑 runs 次。
    每次只跑一遍 RRT（不做失败重试，超时按失败计），如实反映实时性约束下的成功率。
    """
    print("\n开始鲁棒性测试：固定障碍物环境，连续规划 %d 次……\n" % runs)
    print("-" * 68)
    print("  序号 | 结果 |   规划耗时(s) |   路径长度(mm) | 树节点 | 迭代")
    print("-" * 68)

    records = []
    times, lengths = [], []
    success = 0

    for i in range(1, runs + 1):
        seed = (SEED if SEED is not None else 0) + i      # 每次独立种子，保证可复现
        rng = random.Random(seed)
        t0 = time.perf_counter()
        nodes, path, iterations = rrt_plan(start, goal, obstacles, rng)
        dt = time.perf_counter() - t0

        ok = path is not None
        length = path_length(path) if ok else None
        if ok:
            success += 1
            lengths.append(length)
            print("  %4d | 成功 | %13.4f | %14.2f | %6d | %4d"
                  % (i, dt, length, len(nodes), iterations))
        else:
            print("  %4d | 失败 | %13.4f | %14s | %6d | %4d"
                  % (i, dt, "—", len(nodes), iterations))

        times.append(dt)
        records.append({"idx": i, "seed": seed, "success": ok, "time": dt,
                        "length": length, "nodes": len(nodes), "iters": iterations})

    print("-" * 68)

    success_rate = success / runs * 100.0
    avg_time = mean(times)
    med_time = median(times)
    ok_times = [r["time"] for r in records if r["success"]]
    avg_len = mean(lengths)

    # ---------- 明细 CSV ----------
    save_detail_csv(records, os.path.join(RESULT_DIR, DETAIL_CSV))

    # ---------- 论文表格需要的四项数据 ----------
    print("\n========== 鲁棒性测试结果（%d 次，迭代上限 %d）==========" % (runs, MAX_ITER))
    print("成功次数        : %d / %d" % (success, runs))
    print("成功率          : %.1f %%" % success_rate)
    print("平均规划时间    : %.4f s（全部 %d 次，标准差 %.4f s）"
          % (avg_time, runs, std(times)))
    print("中位数规划时间  : %.4f s" % med_time)
    print("95分位规划时间  : %.4f s" % percentile(times, 0.95))
    print("最坏情况(Max)   : %.4f s" % max(times))
    if ok_times:
        print("成功案例均值时间: %.4f s（仅成功的 %d 次，标准差 %.4f s）"
              % (mean(ok_times), len(ok_times), std(ok_times)))
    if lengths:
        print("平均路径长度    : %.2f mm（仅成功的 %d 次，标准差 %.2f mm）"
              % (avg_len, len(lengths), std(lengths)))
        print("路径长度范围    : %.2f ~ %.2f mm" % (min(lengths), max(lengths)))
    else:
        print("平均路径长度    : 无（全部失败）")
    print("==========================================================")

    # ---------- 长尾分布图 ----------
    plot_time_distribution(times, success_rate, os.path.join(RESULT_DIR, TIME_PLOT))


def run_single(start, goal, obstacles):
    """单次规划 + 绘图（原有流程），失败时换种子重试。"""
    base_seed = SEED if SEED is not None else random.randrange(10 ** 6)
    nodes = path = None
    elapsed = 0.0
    used_seed = base_seed

    # 失败重试：RRT 具有随机性，换种子再规划一次
    for attempt in range(MAX_ATTEMPTS):
        used_seed = base_seed + attempt
        rng = random.Random(used_seed)                   # 独立随机源，保证可复现

        t0 = time.perf_counter()
        nodes, path, iterations = rrt_plan(start, goal, obstacles, rng)
        elapsed = time.perf_counter() - t0

        if path:
            if attempt > 0:
                print("第 %d 次尝试成功（随机种子 %d）。" % (attempt + 1, used_seed))
            break
        print("第 %d 次规划失败（随机种子 %d），重试……" % (attempt + 1, used_seed))

    if path is None:
        print("规划失败：%d 次尝试、每次 %d 次迭代均未找到可行路径。" % (MAX_ATTEMPTS, MAX_ITER))
        print("建议：增大 MAX_ITER，或更换 SEED 后重试。")
        plot_result(start, goal, obstacles, nodes or [], None)
        return

    # ---------- 论文需要的三项数据 ----------
    print("\n========== 规划结果（论文数据）==========")
    print("规划耗时      : %.3f s" % elapsed)
    print("路径总长度    : %.2f mm" % path_length(path))
    print("搜索树节点总数: %d" % len(nodes))
    print("----------------------------------------")
    print("迭代次数      : %d / %d" % (iterations, MAX_ITER))
    print("路径节点数    : %d" % len(path))
    print("随机种子      : %d" % used_seed)
    print("========================================")

    save_to = os.path.join(RESULT_DIR, "rrt_result.png")
    plot_result(start, goal, obstacles, nodes, path, save_path=save_to)


def main():
    start = (0.0, 0.0)                                   # 机械臂基座
    goal_id, gx, gy, gz = load_goal()                    # 视觉模块给出的番茄坐标
    goal = (gx, gy)

    print("=" * 52)
    print("番茄 #%s  物理坐标：X=%.2f mm, Y=%.2f mm, Z=%.2f mm" % (goal_id, gx, gy, gz))
    print("起点：(0.00, 0.00) mm    直线距离：%.2f mm" % dist(start, goal))
    print("=" * 52)

    # 障碍物只生成一次：保证 50 次测试面对完全相同的一组枝叶
    obstacles = generate_obstacles(goal, start, random.Random(OBSTACLE_SEED))
    print("障碍物数量：%d（半径 %.0f~%.0f mm，环境种子 %d）"
          % (len(obstacles), min(o[2] for o in obstacles), max(o[2] for o in obstacles), OBSTACLE_SEED))

    if RUN_BENCHMARK:
        run_benchmark(start, goal, obstacles)
    else:
        run_single(start, goal, obstacles)


if __name__ == "__main__":
    main()
