# -*- coding: utf-8 -*-
"""
多目标补充基线：left-to-right 扫描顺序。

复用 multi_target_harvest.py 的同一批 100 个场景与同一 RRT 种子，
在原有 nearest-neighbor greedy 与 input order 之外，增加按目标 x 坐标
（再按 y）升序的扫描顺序，输出三者对比。

输出：
    results/scan_order_baseline.csv
"""

import csv
import os
import random
import statistics
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
sys.path.insert(0, SCRIPT_DIR)

import multi_target_harvest as M  # noqa: E402


def scan_order(targets):
    """left-to-right, top-to-bottom scan order."""
    return sorted(targets, key=lambda p: (p[0], p[1]))


def main():
    rows = []
    trial = 0
    attempt = 0
    scan_fail = 0

    while trial < M.TRIALS:
        attempt += 1
        if attempt > M.MAX_MAP_ATTEMPTS * M.TRIALS:
            raise RuntimeError("scene generation failed too often")
        scene = M.generate_map(random.Random(M.SEED + 7919 * attempt))
        if scene is None:
            continue
        obstacles, targets = scene

        seed = M.SEED + 5000 + attempt
        g = M.run_sequence(M.greedy_order(M.START, targets), obstacles, random.Random(seed))
        i = M.run_sequence(targets, obstacles, random.Random(seed))
        s = M.run_sequence(scan_order(targets), obstacles, random.Random(seed))
        if g is None or i is None:
            continue

        trial += 1
        if s is None:
            scan_fail += 1
        rows.append(dict(trial=trial, n=len(targets),
                         g_len=g["total_len"], i_len=i["total_len"],
                         s_len=None if s is None else s["total_len"],
                         g_plan=g["total_plan"], i_plan=i["total_plan"],
                         s_plan=None if s is None else s["total_plan"],
                         g_avg=g["avg_arrival"], i_avg=i["avg_arrival"],
                         s_avg=None if s is None else s["avg_arrival"]))

    def summarize(name, len_key, plan_key, avg_key):
        lens = [r[len_key] for r in rows if r[len_key] is not None]
        plans = [r[plan_key] for r in rows if r[plan_key] is not None]
        avgs = [r[avg_key] for r in rows if r[avg_key] is not None]
        return [name, len(lens), "%.2f" % statistics.mean(lens),
                "%.2f" % statistics.stdev(lens), "%.6f" % statistics.mean(plans),
                "%.4f" % statistics.mean(avgs), "%.4f" % statistics.stdev(avgs)]

    out_rows = [
        summarize("nearest-neighbor greedy", "g_len", "g_plan", "g_avg"),
        summarize("input order", "i_len", "i_plan", "i_avg"),
        summarize("left-to-right scan", "s_len", "s_plan", "s_avg"),
    ]

    path = os.path.join(RESULT_DIR, "scan_order_baseline.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["策略", "样本数", "总路径长度均值_mm", "总路径长度标准差_mm",
                    "总规划时间均值_s", "单目标平均到达时间_s", "单目标平均到达时间标准差_s"])
        w.writerows(out_rows)

    print("scenes:", trial, "scan failures:", scan_fail)
    for r in out_rows:
        print(r)

    g = statistics.mean([r["g_len"] for r in rows if r["g_len"] is not None])
    i = statistics.mean([r["i_len"] for r in rows if r["i_len"] is not None])
    s_vals = [r["s_len"] for r in rows if r["s_len"] is not None]
    s = statistics.mean(s_vals)
    print("greedy vs input: %.1f%%" % ((i - g) / i * 100))
    print("greedy vs scan:  %.1f%%" % ((s - g) / s * 100))
    print("scan vs input:   %.1f%%" % ((i - s) / i * 100))


if __name__ == "__main__":
    main()
