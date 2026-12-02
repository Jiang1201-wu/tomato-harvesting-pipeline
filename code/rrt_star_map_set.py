# -*- coding: utf-8 -*-
"""
多地图 RRT / RRT* 稳健性实验（M7 补充实验）

目的：
    论文原有 RRT* 结论只基于一张 50 障碍地图，本实验把对比扩展到 12 张地图，
    检验"RRT* 以约百倍规划时间换取约 18% 路径缩短"这一结论是否依赖单张地图。

地图集：
    sparse : 25 个障碍物，半径 5~40 mm，4 张
    medium : 50 个障碍物，半径 5~50 mm，4 张（其中第一张与论文原图完全一致，seed=7）
    dense  : 75 个障碍物，半径 5~35 mm，4 张
    三档密度都通过 4 mm 栅格 BFS 连通性检查，起点/终点预留 1.5 个步长余量。

协议：
    1. 每张地图用 10 个相同的采样种子（2001~2010）分别运行 RRT 与 RRT*，配对比较；
    2. 参数与论文 E 节一致：步长 10 mm、迭代上限 2000、目标偏置 10%、重连半径 30 mm；
    3. RRT 找到可行路径即停；RRT* 跑满 2000 次迭代后连接目标；
    4. 路径长度只在两种算法同一采样种子都成功的运行上做配对比较，
       避免"各自成功集合不同"带来的选择偏差；
    5. 配对缩短比例的 95% 置信区间用按地图聚类的 bootstrap 计算（重采样地图）。

输出：
    results/rrt_star_map_set_runs.csv     逐次运行明细
    results/rrt_star_map_set_maps.csv     每张地图的汇总
    results/rrt_star_map_set_summary.csv  分密度与总体汇总

运行：
    python code/rrt_star_map_set.py
"""

import csv
import math
import os
import random
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
sys.path.insert(0, SCRIPT_DIR)

from rrt_vs_rrt_star import (  # noqa: E402
    SEED, START, GOAL, MAP_XMIN, MAP_XMAX, MAP_YMIN, MAP_YMAX,
    STEP, MAX_ITER, GOAL_BIAS, REWIRE_RADIUS,
    point_free, is_connected, generate_environment,
    rrt_plan, rrt_star_plan, path_length,
)

RESULT_DIR = os.path.join(PROJECT_DIR, "results")
RUNS_CSV = os.path.join(RESULT_DIR, "rrt_star_map_set_runs.csv")
MAPS_CSV = os.path.join(RESULT_DIR, "rrt_star_map_set_maps.csv")
SUMMARY_CSV = os.path.join(RESULT_DIR, "rrt_star_map_set_summary.csv")

RUNS_PER_MAP = 10
SAMPLE_SEEDS = [2001 + k for k in range(RUNS_PER_MAP)]
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 12345

# (密度名, 障碍数, 半径下限, 半径上限, 地图种子列表)
DENSITIES = [
    ("sparse", 25, 5.0, 40.0, [101, 102, 103, 104]),
    ("medium", 50, 5.0, 50.0, [SEED, 105, 106, 107]),
    ("dense", 75, 5.0, 35.0, [108, 109, 110, 111]),
]


def median(values):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def generate_map(n_obs, r_min, r_max, seed, max_tries=500):
    """生成指定密度且起终点连通的圆形障碍地图。"""
    if seed == SEED and n_obs == 50 and abs(r_min - 5.0) < 1e-9 and abs(r_max - 50.0) < 1e-9:
        # 与论文原图完全一致
        obstacles, attempts = generate_environment(random.Random(seed))
        return obstacles, attempts

    rng = random.Random(seed)
    for attempt in range(max_tries):
        rng_local = random.Random(rng.randrange(10 ** 9))
        obstacles = []
        for _ in range(n_obs):
            x = rng_local.uniform(MAP_XMIN, MAP_XMAX)
            y = rng_local.uniform(MAP_YMIN, MAP_YMAX)
            r = rng_local.uniform(r_min, r_max)
            obstacles.append((x, y, r))

        if not point_free(START, obstacles, inflate=1.5 * STEP):
            continue
        if not point_free(GOAL, obstacles, inflate=1.5 * STEP):
            continue
        if not is_connected(START, GOAL, obstacles, clearance=2.0):
            continue
        return obstacles, attempt + 1

    raise RuntimeError("地图 seed=%d 连续 %d 次生成都被堵死。" % (seed, max_tries))


def cluster_bootstrap_ci(paired_by_map, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """按地图聚类的 bootstrap：重采样地图，合并其配对样本后取中位数。"""
    rng = random.Random(seed)
    map_keys = sorted(paired_by_map)
    medians = []
    for _ in range(reps):
        sample = [rng.choice(map_keys) for _ in map_keys]
        pooled = []
        for k in sample:
            pooled.extend(paired_by_map[k])
        if pooled:
            medians.append(median(pooled))
    if not medians:
        return None, None
    medians.sort()
    lo = medians[int(0.025 * (len(medians) - 1))]
    hi = medians[int(0.975 * (len(medians) - 1))]
    return lo, hi


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    maps = []
    map_id = 0
    for density, n_obs, r_min, r_max, seeds in DENSITIES:
        for map_seed in seeds:
            map_id += 1
            obstacles, attempts = generate_map(n_obs, r_min, r_max, map_seed)
            maps.append({
                "map_id": "M%02d" % map_id,
                "density": density,
                "n_obs": n_obs,
                "r_min": r_min,
                "r_max": r_max,
                "map_seed": map_seed,
                "attempts": attempts,
                "obstacles": obstacles,
            })
            print("地图 %s：%-6s %2d 障碍（半径 %.0f~%.0f mm），seed=%d，生成尝试 %d 次"
                  % (maps[-1]["map_id"], density, n_obs, r_min, r_max, map_seed, attempts),
                  flush=True)

    runs = []
    print("\n开始配对运行：%d 张地图 x %d 个采样种子" % (len(maps), RUNS_PER_MAP), flush=True)
    for m in maps:
        for k, sample_seed in enumerate(SAMPLE_SEEDS, 1):
            t0 = time.perf_counter()
            rrt_nodes, rrt_path, rrt_iter = rrt_plan(
                START, GOAL, m["obstacles"], random.Random(sample_seed))
            rrt_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            star_nodes, star_path, star_iter = rrt_star_plan(
                START, GOAL, m["obstacles"], random.Random(sample_seed))
            star_ms = (time.perf_counter() - t0) * 1000.0

            for algo, path, nodes, ms, it in (
                    ("RRT", rrt_path, rrt_nodes, rrt_ms, rrt_iter),
                    ("RRT*", star_path, star_nodes, star_ms, star_iter)):
                runs.append({
                    "map_id": m["map_id"], "density": m["density"],
                    "n_obs": m["n_obs"], "map_seed": m["map_seed"],
                    "sample_seed": sample_seed, "algo": algo,
                    "success": path is not None,
                    "path_len": path_length(path) if path else None,
                    "time_ms": ms, "nodes": len(nodes), "iterations": it,
                })

        done = [r for r in runs if r["map_id"] == m["map_id"]]
        star_ok = sum(1 for r in done if r["algo"] == "RRT*" and r["success"])
        rrt_ok = sum(1 for r in done if r["algo"] == "RRT" and r["success"])
        print("  %s 完成：RRT %d/%d，RRT* %d/%d 成功"
              % (m["map_id"], rrt_ok, RUNS_PER_MAP, star_ok, RUNS_PER_MAP), flush=True)

    # ---------- 逐次明细 ----------
    with open(RUNS_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["地图", "密度", "障碍数", "地图种子", "采样种子", "算法",
                    "是否成功", "路径长度_mm", "规划时间_ms", "节点数", "迭代次数"])
        for r in runs:
            w.writerow([r["map_id"], r["density"], r["n_obs"], r["map_seed"],
                        r["sample_seed"], r["algo"],
                        "是" if r["success"] else "否",
                        "%.2f" % r["path_len"] if r["path_len"] is not None else "",
                        "%.2f" % r["time_ms"], r["nodes"], r["iterations"]])
    print("\n逐次明细：%s" % RUNS_CSV)

    # ---------- 每张地图汇总 ----------
    map_rows = []
    paired_by_map = {}
    for m in maps:
        sub = [r for r in runs if r["map_id"] == m["map_id"]]
        rrt = {r["sample_seed"]: r for r in sub if r["algo"] == "RRT"}
        star = {r["sample_seed"]: r for r in sub if r["algo"] == "RRT*"}
        common = sorted(set(s for s in rrt if rrt[s]["success"])
                        & set(s for s in star if star[s]["success"]))
        reductions = [(rrt[s]["path_len"] - star[s]["path_len"]) / rrt[s]["path_len"] * 100.0
                      for s in common]
        paired_by_map[m["map_id"]] = reductions

        rrt_ok = [r["path_len"] for r in rrt.values() if r["success"]]
        star_ok = [r["path_len"] for r in star.values() if r["success"]]
        row = {
            "map_id": m["map_id"], "density": m["density"], "n_obs": m["n_obs"],
            "map_seed": m["map_seed"], "attempts": m["attempts"],
            "rrt_success": len(rrt_ok), "star_success": len(star_ok),
            "rrt_path_median": median(rrt_ok), "star_path_median": median(star_ok),
            "paired_n": len(common), "paired_reduction_median": median(reductions),
            "rrt_time_median": median([r["time_ms"] for r in rrt.values()]),
            "star_time_median": median([r["time_ms"] for r in star.values()]),
            "rrt_nodes_median": median([r["nodes"] for r in rrt.values()]),
            "star_nodes_median": median([r["nodes"] for r in star.values()]),
        }
        map_rows.append(row)

    with open(MAPS_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["地图", "密度", "障碍数", "地图种子", "生成尝试",
                    "RRT成功数", "RRT*成功数", "RRT路径中位数_mm", "RRT*路径中位数_mm",
                    "配对样本数", "配对缩短中位数_%", "RRT耗时中位数_ms",
                    "RRT*耗时中位数_ms", "RRT节点中位数", "RRT*节点中位数"])
        for r in map_rows:
            w.writerow([r["map_id"], r["density"], r["n_obs"], r["map_seed"], r["attempts"],
                        r["rrt_success"], r["star_success"],
                        "%.2f" % r["rrt_path_median"] if r["rrt_path_median"] is not None else "",
                        "%.2f" % r["star_path_median"] if r["star_path_median"] is not None else "",
                        r["paired_n"],
                        "%.2f" % r["paired_reduction_median"] if r["paired_reduction_median"] is not None else "",
                        "%.2f" % r["rrt_time_median"], "%.2f" % r["star_time_median"],
                        "%.1f" % r["rrt_nodes_median"], "%.1f" % r["star_nodes_median"]])
    print("每图汇总：%s" % MAPS_CSV)

    # ---------- 总体与分密度汇总 ----------
    all_paired = [v for vals in paired_by_map.values() for v in vals]
    ci_lo, ci_hi = cluster_bootstrap_ci(paired_by_map)

    summary_rows = []

    def add_summary(label, subset):
        rrt_runs = [r for r in subset if r["algo"] == "RRT"]
        star_runs = [r for r in subset if r["algo"] == "RRT*"]
        rrt_ok = [r for r in rrt_runs if r["success"]]
        star_ok = [r for r in star_runs if r["success"]]
        keys = [r["map_id"] for r in subset]
        ids = sorted(set(keys))
        paired = []
        for mid in ids:
            paired.extend(paired_by_map.get(mid, []))
        row = {
            "group": label,
            "maps": len(ids),
            "runs_per_algo": len(rrt_runs),
            "rrt_success": len(rrt_ok),
            "star_success": len(star_ok),
            "rrt_success_rate": len(rrt_ok) / len(rrt_runs) * 100.0 if rrt_runs else None,
            "star_success_rate": len(star_ok) / len(star_runs) * 100.0 if star_runs else None,
            "rrt_path_median": median([r["path_len"] for r in rrt_ok]),
            "star_path_median": median([r["path_len"] for r in star_ok]),
            "paired_n": len(paired),
            "paired_reduction_median": median(paired),
            "rrt_time_median": median([r["time_ms"] for r in rrt_runs]),
            "star_time_median": median([r["time_ms"] for r in star_runs]),
            "rrt_nodes_median": median([r["nodes"] for r in rrt_runs]),
            "star_nodes_median": median([r["nodes"] for r in star_runs]),
        }
        summary_rows.append(row)
        print("\n[%s] 地图 %d 张，每种算法 %d 次；成功 RRT %d (%.0f%%)，RRT* %d (%.0f%%)"
              % (label, row["maps"], row["runs_per_algo"],
                 row["rrt_success"], row["rrt_success_rate"],
                 row["star_success"], row["star_success_rate"]))
        if row["rrt_path_median"] is not None and row["star_path_median"] is not None:
            print("  路径中位数：RRT %.1f mm，RRT* %.1f mm；配对样本 %d，缩短中位数 %.2f%%"
                  % (row["rrt_path_median"], row["star_path_median"],
                     row["paired_n"], row["paired_reduction_median"]))
        print("  耗时中位数：RRT %.2f ms，RRT* %.2f ms；节点中位数：RRT %.0f，RRT* %.0f"
              % (row["rrt_time_median"], row["star_time_median"],
                 row["rrt_nodes_median"], row["star_nodes_median"]))

    add_summary("all", runs)
    for density, _, _, _, _ in DENSITIES:
        add_summary(density, [r for r in runs if r["density"] == density])

    with open(SUMMARY_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["分组", "地图数", "每算法运行数", "RRT成功数", "RRT*成功数",
                    "RRT成功率_%", "RRT*成功率_%", "RRT路径中位数_mm", "RRT*路径中位数_mm",
                    "配对样本数", "配对缩短中位数_%", "配对缩短95CI下限_%",
                    "配对缩短95CI上限_%", "RRT耗时中位数_ms", "RRT*耗时中位数_ms",
                    "RRT节点中位数", "RRT*节点中位数"])
        for i, r in enumerate(summary_rows):
            lo = "%.2f" % ci_lo if (i == 0 and ci_lo is not None) else ""
            hi = "%.2f" % ci_hi if (i == 0 and ci_hi is not None) else ""
            w.writerow([r["group"], r["maps"], r["runs_per_algo"],
                        r["rrt_success"], r["star_success"],
                        "%.1f" % r["rrt_success_rate"], "%.1f" % r["star_success_rate"],
                        "%.2f" % r["rrt_path_median"] if r["rrt_path_median"] is not None else "",
                        "%.2f" % r["star_path_median"] if r["star_path_median"] is not None else "",
                        r["paired_n"],
                        "%.2f" % r["paired_reduction_median"] if r["paired_reduction_median"] is not None else "",
                        lo, hi,
                        "%.2f" % r["rrt_time_median"], "%.2f" % r["star_time_median"],
                        "%.1f" % r["rrt_nodes_median"], "%.1f" % r["star_nodes_median"]])
    print("\n总体汇总：%s" % SUMMARY_CSV)
    print("配对缩短中位数 %.2f%%（按地图聚类 bootstrap 95%% CI %.2f ~ %.2f，%d 张地图，%d 个配对样本）"
          % (median(all_paired), ci_lo, ci_hi, len(paired_by_map), len(all_paired)))


if __name__ == "__main__":
    main()
