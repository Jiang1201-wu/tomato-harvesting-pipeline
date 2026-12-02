# -*- coding: utf-8 -*-
"""
审稿意见消融实验：分离"累计均值"与"自适应重规划"的贡献。

15 mm 噪声，同一批目标/种子，比较两种估计器下的自适应重规划：
    running mean + adaptive 1-8 mm
    single frame + adaptive 1-8 mm

输出：
    results/estimator_ablation.csv
"""

import csv
import os
import random
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
sys.path.insert(0, SCRIPT_DIR)

import adaptive_trigger_experiments as A  # noqa: E402
import visual_servo_closed_loop as V  # noqa: E402

SIGMA = 15.0
TRIALS = 20

STRATEGIES = [
    ("running mean", "adaptive 1-8 mm",
     lambda t, o, rng: A.run_adaptive(t, o, SIGMA, rng, rule="adaptive",
                                      near=1.0, far=8.0, estimator="mean")),
    ("single frame", "adaptive 1-8 mm",
     lambda t, o, rng: A.run_adaptive(t, o, SIGMA, rng, rule="adaptive",
                                      near=1.0, far=8.0, estimator="last")),
]


def main():
    targets = V.load_targets()
    results = {(e, s): [] for e, s, _ in STRATEGIES}
    total = len(V.TARGET_IDS) * TRIALS

    for tid in V.TARGET_IDS:
        target = targets[tid]
        obstacles = V.build_obstacles(target, V.START,
                                      random.Random(V.SEED + tid),
                                      V.CLEARANCE_MARGIN)
        for k in range(TRIALS):
            seed = V.SEED + 1000 * tid + int(SIGMA) * 10 + k
            for est, name, fn in STRATEGIES:
                rec = fn(target, obstacles, random.Random(seed + 7))
                results[(est, name)].append(rec)
        print("target %-3d done" % tid, flush=True)

    rows = []
    for (est, name), recs in results.items():
        ok = [r for r in recs if r is not None]
        if not ok:
            continue
        errs = [r["error"] for r in ok]
        rows.append([
            est, name, len(ok), "%.1f" % (len(ok) / total * 100.0),
            "%.3f" % V.mean(errs), "%.3f" % V.std(errs),
            "%.3f" % V.percentile(errs, 0.95),
            "%.2f" % V.mean([r["corrections"] for r in ok]),
            "%.6f" % V.mean([r["plan_time"] for r in ok]),
            "%.2f" % V.mean([r["exec_length"] for r in ok]),
        ])

    path = os.path.join(RESULT_DIR, "estimator_ablation.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["估计器", "触发规则", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        w.writerows(rows)

    print("\nwrote results/estimator_ablation.csv", flush=True)
    for r in rows:
        print(r, flush=True)


if __name__ == "__main__":
    main()
