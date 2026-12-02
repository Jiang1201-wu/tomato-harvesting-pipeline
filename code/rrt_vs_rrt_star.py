# -*- coding: utf-8 -*-
"""
高密度障碍环境下的 RRT 与 RRT* 对比实验（纯 Python 仿真）

场景：
    起点 (0, 0)，终点 (300, 200)，50 个半径 5~50 mm 的圆形障碍物（粗细不一的枝干），
    固定随机种子保证两种算法面对完全相同的地图。

算法：
    RRT  ：标准快速扩展随机树，找到可行路径即停止。
    RRT* ：带 Choose Parent 与 Rewire 的渐近最优版本，优化半径 30 mm，跑满全部迭代。

输出：
    终端：耗时、路径长度、搜索树节点数对比表
    图片：results/rrt_vs_rrt_star_dense50.png
"""

import math
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

# ============================ 0. 参数 ============================
SEED = 7                      # 固定种子：两种算法共用，保证对比公平
START = (0.0, 0.0)
GOAL = (300.0, 200.0)

# 地图范围（比起点-终点包围盒大一圈，给树留出绕行空间）
MAP_XMIN, MAP_XMAX = -100.0, 500.0
MAP_YMIN, MAP_YMAX = -100.0, 400.0

N_OBSTACLES = 50
R_MIN, R_MAX = 5.0, 50.0

STEP = 10.0                   # 扩展步长（高密度环境适当放大，避免树膨胀过慢）
MAX_ITER = 2000               # 两种算法的迭代上限
GOAL_BIAS = 0.10              # 采样目标偏置概率
REWIRE_RADIUS = 30.0          # RRT* 的 Choose Parent / Rewire 半径

SHOW_TREE = True              # 搜索树太乱时可改为 False，只画两条最终路径
SHOW_PLOT = False             # True 则运行结束后弹窗预览

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
OUT_FIG = os.path.join(PROJECT_DIR, "results", "rrt_vs_rrt_star_dense50.png")


# ============================ 1. 基础几何 ============================
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_free(p, obstacles, inflate=0.0):
    """点是否不在任何障碍物内。"""
    for ox, oy, r in obstacles:
        if math.hypot(p[0] - ox, p[1] - oy) < r + inflate:
            return False
    return True


def point_segment_distance(pt, a, b):
    """点到线段的最短距离。"""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    seg_sq = dx * dx + dy * dy
    if seg_sq < 1e-12:
        return math.hypot(pt[0] - ax, pt[1] - ay)
    t = ((pt[0] - ax) * dx + (pt[1] - ay) * dy) / seg_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(pt[0] - (ax + t * dx), pt[1] - (ay + t * dy))


def segment_free(a, b, obstacles, inflate=0.0):
    """线段是否不与任何障碍物相交。"""
    for ox, oy, r in obstacles:
        if point_segment_distance((ox, oy), a, b) < r + inflate:
            return False
    return True


def steer(p_from, p_to, step):
    """沿 p_from -> p_to 方向前进至多 step。"""
    d = dist(p_from, p_to)
    if d <= step:
        return p_to
    k = step / d
    return (p_from[0] + (p_to[0] - p_from[0]) * k,
            p_from[1] + (p_to[1] - p_from[1]) * k)


def nearest_index(nodes, p):
    """最近邻（nodes 元素为 (x, y, parent[, cost])）。"""
    best_i, best_d = 0, float("inf")
    for i, n in enumerate(nodes):
        d = math.hypot(n[0] - p[0], n[1] - p[1])
        if d < best_d:
            best_i, best_d = i, d
    return best_i


# ============================ 2. 环境生成与防堵死 ============================
def is_connected(start, goal, obstacles, res=4.0, clearance=1.0):
    """
    栅格连通性检测：把地图离散成 4 mm 的格子，用 BFS 判断起点与终点之间
    是否存在一条完全绕开障碍物的通路。用于拦截"被 50 个圆盘堵死"的地图。
    """
    nx = int((MAP_XMAX - MAP_XMIN) / res) + 1
    ny = int((MAP_YMAX - MAP_YMIN) / res) + 1
    free = np.ones((ny, nx), dtype=bool)

    xs = MAP_XMIN + np.arange(nx) * res
    ys = MAP_YMIN + np.arange(ny) * res
    XX, YY = np.meshgrid(xs, ys)
    for ox, oy, r in obstacles:
        free &= (XX - ox) ** 2 + (YY - oy) ** 2 > (r + clearance) ** 2

    si = (int(round((start[0] - MAP_XMIN) / res)), int(round((start[1] - MAP_YMIN) / res)))
    gi = (int(round((goal[0] - MAP_XMIN) / res)), int(round((goal[1] - MAP_YMIN) / res)))
    for i in (si, gi):
        if not (0 <= i[0] < nx and 0 <= i[1] < ny) or not free[i[1], i[0]]:
            return False

    visited = np.zeros_like(free, dtype=bool)
    queue = [si]
    visited[si[1], si[0]] = True
    head = 0
    while head < len(queue):
        cx, cy = queue[head]
        head += 1
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            qx, qy = cx + dx, cy + dy
            if 0 <= qx < nx and 0 <= qy < ny and free[qy, qx] and not visited[qy, qx]:
                if (qx, qy) == gi:
                    return True
                visited[qy, qx] = True
                queue.append((qx, qy))
    return False


def generate_environment(rng, max_tries=300):
    """
    生成 50 个圆形障碍物，并满足：
        1) 起点、终点不在任何障碍物内部（预留 1.5 个步长的余量）；
        2) 起点到终点存在连通缝隙（栅格 BFS 验证）。
    不满足就换种子重画，直到合格。种子固定，因此结果可复现。
    """
    for attempt in range(max_tries):
        rng_local = random.Random(rng.randrange(10 ** 9))
        obstacles = []
        for _ in range(N_OBSTACLES):
            x = rng_local.uniform(MAP_XMIN, MAP_XMAX)
            y = rng_local.uniform(MAP_YMIN, MAP_YMAX)
            r = rng_local.uniform(R_MIN, R_MAX)
            obstacles.append((x, y, r))

        if not point_free(START, obstacles, inflate=1.5 * STEP):
            continue
        if not point_free(GOAL, obstacles, inflate=1.5 * STEP):
            continue
        if not is_connected(START, GOAL, obstacles, clearance=2.0):
            continue
        return obstacles, attempt + 1

    raise RuntimeError("连续 %d 次生成的地图都被堵死，请扩大地图范围或减少障碍物。" % max_tries)


# ============================ 3. 标准 RRT ============================
def rrt_plan(start, goal, obstacles, rng, step=STEP, max_iter=MAX_ITER):
    """
    标准 RRT：随机采样 -> 最近节点扩展一步 -> 碰撞检测 -> 命中目标即停。
    nodes 元素：(x, y, parent_index)
    """
    nodes = [(start[0], start[1], -1)]
    for it in range(1, max_iter + 1):
        if rng.random() < GOAL_BIAS:
            q_rand = goal
        else:
            q_rand = (rng.uniform(MAP_XMIN, MAP_XMAX), rng.uniform(MAP_YMIN, MAP_YMAX))

        i_near = nearest_index(nodes, q_rand)
        q_new = steer((nodes[i_near][0], nodes[i_near][1]), q_rand, step)

        if dist((nodes[i_near][0], nodes[i_near][1]), q_new) < 1e-9:
            continue
        if not point_free(q_new, obstacles):
            continue
        if not segment_free((nodes[i_near][0], nodes[i_near][1]), q_new, obstacles):
            continue

        nodes.append((q_new[0], q_new[1], i_near))

        if dist(q_new, goal) <= step and segment_free(q_new, goal, obstacles):
            nodes.append((goal[0], goal[1], len(nodes) - 1))
            return nodes, _reconstruct(nodes, len(nodes) - 1), it

    return nodes, None, max_iter


def _reconstruct(nodes, idx):
    """沿 parent 链回溯得到路径（不含坐标变换）。"""
    path = []
    while idx != -1:
        path.append((nodes[idx][0], nodes[idx][1]))
        idx = nodes[idx][2]
    return path[::-1]


# ============================ 4. RRT* ============================
def rrt_star_plan(start, goal, obstacles, rng,
                  step=STEP, max_iter=MAX_ITER, radius=REWIRE_RADIUS):
    """
    RRT*：在 RRT 的扩展基础上增加
        choose_parent —— 在半径 radius 内选代价最小的父节点；
        rewire       —— 用新节点尝试缩短邻域内节点的路径代价。
    nodes 元素：(x, y, parent_index, cost)
    """
    nodes = [(start[0], start[1], -1, 0.0)]

    for it in range(1, max_iter + 1):
        if rng.random() < GOAL_BIAS:
            q_rand = goal
        else:
            q_rand = (rng.uniform(MAP_XMIN, MAP_XMAX), rng.uniform(MAP_YMIN, MAP_YMAX))

        i_near = nearest_index(nodes, q_rand)
        q_new = steer((nodes[i_near][0], nodes[i_near][1]), q_rand, step)

        if dist((nodes[i_near][0], nodes[i_near][1]), q_new) < 1e-9:
            continue
        if not point_free(q_new, obstacles):
            continue
        if not segment_free((nodes[i_near][0], nodes[i_near][1]), q_new, obstacles):
            continue

        # ---------- Choose Parent ----------
        parent = i_near
        best_cost = nodes[i_near][3] + dist(nodes[i_near], q_new)
        for i, n in enumerate(nodes):
            if math.hypot(n[0] - q_new[0], n[1] - q_new[1]) > radius:
                continue
            c = n[3] + dist((n[0], n[1]), q_new)
            if c < best_cost and segment_free((n[0], n[1]), q_new, obstacles):
                parent, best_cost = i, c

        nodes.append((q_new[0], q_new[1], parent, best_cost))
        new_idx = len(nodes) - 1

        # ---------- Rewire ----------
        for i, n in enumerate(nodes[:-1]):
            if math.hypot(n[0] - q_new[0], n[1] - q_new[1]) > radius:
                continue
            if n[2] == new_idx:
                continue
            c = best_cost + dist(q_new, (n[0], n[1]))
            if c < n[3] and segment_free(q_new, (n[0], n[1]), obstacles):
                nodes[i] = (n[0], n[1], new_idx, c)

    # ---------- 结束后选择代价最小的节点连到目标 ----------
    best_total, best_idx = float("inf"), -1
    for i, n in enumerate(nodes):
        d = math.hypot(n[0] - GOAL[0], n[1] - GOAL[1])
        if d <= radius and segment_free((n[0], n[1]), GOAL, obstacles):
            total = nodes[i][3] + d
            if total < best_total:
                best_total, best_idx = total, i

    if best_idx < 0:
        return nodes, None, max_iter

    nodes.append((GOAL[0], GOAL[1], best_idx, best_total))
    return nodes, _reconstruct(nodes, len(nodes) - 1), max_iter


def path_length(path):
    return sum(dist(path[i], path[i + 1]) for i in range(len(path) - 1))


# ============================ 5. 可视化 ============================
def build_segments(nodes):
    """把树节点列表转成线段集合，方便用 LineCollection 批量绘制。"""
    segs = []
    for n in nodes:
        parent = n[2]
        if parent < 0:
            continue
        segs.append([(nodes[parent][0], nodes[parent][1]), (n[0], n[1])])
    return segs


def plot_compare(obstacles, rrt_nodes, rrt_path, star_nodes, star_path, path):
    """RRT 浅红树 + 粗红路径；RRT* 浅蓝树 + 粗蓝路径。"""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(11.5, 8.2))

    # 障碍物
    for i, (ox, oy, r) in enumerate(obstacles):
        ax.add_patch(Circle((ox, oy), r, facecolor="green", edgecolor="darkgreen",
                            alpha=0.25, linewidth=0.8,
                            label="Obstacle (foliage)" if i == 0 else None))

    # 搜索树（细线，半透明）
    if SHOW_TREE:
        ax.add_collection(LineCollection(build_segments(rrt_nodes), colors="#F08A8A",
                                         linewidths=0.8, alpha=0.6,
                                         label="RRT tree"))
        ax.add_collection(LineCollection(build_segments(star_nodes), colors="#7FB2E5",
                                         linewidths=0.6, alpha=0.5,
                                         label="RRT* tree"))

    # 最终路径（粗线）
    if rrt_path:
        ax.plot([p[0] for p in rrt_path], [p[1] for p in rrt_path],
                color="#D62728", linewidth=2.8, zorder=5,
                label="RRT path (%.1f mm)" % path_length(rrt_path))
    if star_path:
        ax.plot([p[0] for p in star_path], [p[1] for p in star_path],
                color="#1F5FA8", linewidth=2.8, zorder=6,
                label="RRT* path (%.1f mm)" % path_length(star_path))

    # 起终点
    ax.plot(START[0], START[1], marker="^", color="black", markersize=13,
            linestyle="None", label="Start", zorder=7)
    ax.plot(GOAL[0], GOAL[1], marker="*", color="gold", markeredgecolor="black",
            markersize=19, linestyle="None", label="Goal", zorder=7)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(MAP_XMIN, MAP_XMAX)
    ax.set_ylim(MAP_YMIN, MAP_YMAX)
    ax.set_xlabel("X (mm)", fontsize=13)
    ax.set_ylabel("Y (mm)", fontsize=13)
    ax.set_title("RRT vs RRT* in a Dense Obstacle Field (50 Obstacles)", fontsize=16)
    ax.grid(True, linestyle="--", color="#CCCCCC", alpha=0.6)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95)
    fig.tight_layout()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("对比图已保存：%s" % path)

    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


# ============================ 6. 主流程 ============================
def main():
    rng_env = random.Random(SEED)
    obstacles, attempts = generate_environment(rng_env)
    print("环境：%d 个障碍物（半径 %.0f~%.0f mm），地图 x[%.0f,%.0f] y[%.0f,%.0f]，生成尝试 %d 次"
          % (len(obstacles), min(o[2] for o in obstacles), max(o[2] for o in obstacles),
             MAP_XMIN, MAP_XMAX, MAP_YMIN, MAP_YMAX, attempts))
    print("起点 %s -> 终点 %s，直线距离 %.1f mm\n" % (START, GOAL, dist(START, GOAL)))

    # ---- RRT：与 RRT* 使用相同种子，保证采样序列一致，对比公平 ----
    t0 = time.perf_counter()
    rrt_nodes, rrt_path, rrt_iter = rrt_plan(START, GOAL, obstacles, random.Random(SEED))
    rrt_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    star_nodes, star_path, star_iter = rrt_star_plan(START, GOAL, obstacles, random.Random(SEED))
    star_time = time.perf_counter() - t0

    def fmt(v, unit=""):
        return "—" if v is None else ("%.2f%s" % (v, unit))

    print("==================== 对比结果 ====================")
    print("%-14s %18s %18s" % ("指标", "RRT", "RRT*"))
    print("%-14s %18s %18s" % ("规划耗时(s)", fmt(rrt_time, " s"), fmt(star_time, " s")))
    print("%-14s %18s %18s" % ("路径长度(mm)",
                               fmt(path_length(rrt_path) if rrt_path else None),
                               fmt(path_length(star_path) if star_path else None)))
    print("%-14s %18d %18d" % ("搜索树节点数", len(rrt_nodes), len(star_nodes)))
    print("%-14s %18d %18d" % ("实际迭代次数", rrt_iter, star_iter))
    print("%-14s %18s %18s" % ("是否找到路径", "是" if rrt_path else "否",
                               "是" if star_path else "否"))
    if rrt_path and star_path:
        rl, sl = path_length(rrt_path), path_length(star_path)
        print("%-14s %18s %17.1f%%" % ("路径缩短", "", (rl - sl) / rl * 100.0))
    print("==================================================")

    if not rrt_path and not star_path:
        print("两种算法都未找到路径：地图过于狭窄，可扩大 MAP 范围或减小障碍物半径。")

    plot_compare(obstacles, rrt_nodes, rrt_path, star_nodes, star_path, OUT_FIG)


if __name__ == "__main__":
    main()
