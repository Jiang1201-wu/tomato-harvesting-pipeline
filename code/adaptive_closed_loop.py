# -*- coding: utf-8 -*-
"""
采用距离自适应死区的闭环重规划主实验（0 / 5 / 15 mm）。

规则：d(s) = 1 + 7 * s / s0  (mm)
    s  为当前末端到目标估计的剩余距离；
    s0 为首次规划时的距离；
    远端允许 8 mm 漂移，近端收紧到 1 mm。

输出：
    results/adaptive_cl_summary.csv
    results/adaptive_cl_trials.csv

运行：
    python code/adaptive_closed_loop.py
"""

import csv
import os
import random
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
sys.path.insert(0, SCRIPT_DIR)

import visual_servo_closed_loop as V  # noqa: E402
import adaptive_trigger_experiments as A  # noqa: E402

TRIALS = 20


def main():
    targets = V.load_targets()
    rows = []

    for sigma in V.NOISE_LEVELS:
        for tid in V.TARGET_IDS:
            target = targets[tid]
            obstacles = V.build_obstacles(target, V.START,
                                          random.Random(V.SEED + tid),
                                          V.CLEARANCE_MARGIN)
            for k in range(TRIALS):
                seed = V.SEED + 1000 * tid + int(sigma) * 10 + k
                rec = A.run_adaptive(target, obstacles, sigma,
                                     random.Random(seed + 7),
                                     rule="adaptive", near=1.0, far=8.0)
                if rec is not None:
                    rows.append(dict(rec, sigma=sigma, target_id=tid, trial=k))
        print("噪声 %.0f mm 完成" % sigma)

    with open(os.path.join(RESULT_DIR, "adaptive_cl_trials.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["噪声档_mm", "目标编号", "试验编号", "最终误差_mm",
                    "路径修正次数", "规划总耗时_s", "执行路径长度_mm", "观测步数"])
        for r in rows:
            w.writerow(["%.1f" % r["sigma"], r["target_id"], r["trial"],
                        "%.3f" % r["error"], r["corrections"],
                        "%.6f" % r["plan_time"], "%.2f" % r["exec_length"],
                        r["steps"]])

    total = len(V.TARGET_IDS) * TRIALS
    with open(os.path.join(RESULT_DIR, "adaptive_cl_summary.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["噪声档_mm", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        for sigma in V.NOISE_LEVELS:
            recs = [r for r in rows if r["sigma"] == sigma]
            errs = [r["error"] for r in recs]
            corr = [r["corrections"] for r in recs]
            times = [r["plan_time"] for r in recs]
            w.writerow([sigma, len(recs), "%.1f" % (len(recs) / total * 100.0),
                        "%.3f" % V.mean(errs), "%.3f" % V.std(errs),
                        "%.3f" % V.percentile(errs, 0.95),
                        "%.2f" % V.mean(corr), "%.6f" % V.mean(times),
                        "%.2f" % V.mean([r["exec_length"] for r in recs])])
            print("噪声 %.0f mm：误差 %.3f mm，P95 %.3f，修正 %.2f，规划 %.4f s"
                  % (sigma, V.mean(errs), V.percentile(errs, 0.95),
                     V.mean(corr), V.mean(times)))

    print("\n已输出：results/adaptive_cl_summary.csv")
    print("已输出：results/adaptive_cl_trials.csv")


if __name__ == "__main__":
    main()
