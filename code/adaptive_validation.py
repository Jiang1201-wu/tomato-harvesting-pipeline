# -*- coding: utf-8 -*-
"""
距离自适应死区的 held-out 验证（换随机种子，15 mm 噪声）。

对比：
    fixed 3 mm     原事件触发
    periodic 19    周期基线
    adaptive 1-8   改进方案（近端 1 mm，远端 8 mm）

每组 8 目标 × 20 次 = 160 次；种子与调参用的 160 次不重叠。

输出：results/adaptive_validation.csv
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

SIGMA = 15.0
TRIALS = 20
SEED_OFFSET = 500000


def summarize(name, recs, total):
    errs = [r["error"] for r in recs]
    corr = [r["corrections"] for r in recs]
    times = [r["plan_time"] for r in recs]
    return dict(name=name, n=len(recs),
                success=len(recs) / total * 100.0,
                mean=V.mean(errs), std=V.std(errs),
                p95=V.percentile(errs, 0.95),
                corr=V.mean(corr), plan=V.mean(times),
                length=V.mean([r["exec_length"] for r in recs]))


def main():
    targets = V.load_targets()
    rows = {"fixed3": [], "periodic": [], "adaptive": []}
    trials = []
    total = len(V.TARGET_IDS) * TRIALS

    def record(name, tid, k, rec):
        trials.append({
            "strategy": name, "target_id": tid, "trial": k,
            "success": rec is not None,
            "error": None if rec is None else rec["error"],
            "corrections": None if rec is None else rec["corrections"],
            "plan_time": None if rec is None else rec["plan_time"],
            "exec_length": None if rec is None else rec["exec_length"],
            "steps": None if rec is None else rec["steps"],
        })
        if rec is not None:
            rows[name].append(rec)

    for tid in V.TARGET_IDS:
        target = targets[tid]
        obstacles = V.build_obstacles(target, V.START,
                                      random.Random(V.SEED + tid),
                                      V.CLEARANCE_MARGIN)
        for k in range(TRIALS):
            seed = V.SEED + SEED_OFFSET + 1000 * tid + k

            rec = V.run_closed_loop(target, obstacles, SIGMA,
                                    random.Random(seed), deadband=3.0)
            record("fixed3", tid, k, rec)

            rec = V.run_closed_loop(target, obstacles, SIGMA,
                                    random.Random(seed),
                                    periodic_interval=19)
            record("periodic", tid, k, rec)

            rec = A.run_adaptive(target, obstacles, SIGMA,
                                 random.Random(seed),
                                 rule="adaptive", near=1.0, far=8.0)
            record("adaptive", tid, k, rec)
        print("目标 #%d 完成" % tid)

    with open(os.path.join(RESULT_DIR, "adaptive_validation_trials.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["策略", "目标编号", "试验编号", "是否成功", "最终误差_mm",
                    "路径修正次数", "规划总耗时_s", "执行路径长度_mm", "观测步数"])
        for r in trials:
            w.writerow([r["strategy"], r["target_id"], r["trial"],
                        "成功" if r["success"] else "失败",
                        "" if r["error"] is None else "%.3f" % r["error"],
                        "" if r["corrections"] is None else r["corrections"],
                        "" if r["plan_time"] is None else "%.6f" % r["plan_time"],
                        "" if r["exec_length"] is None else "%.2f" % r["exec_length"],
                        "" if r["steps"] is None else r["steps"]])

    out = [summarize("fixed 3 mm", rows["fixed3"], total),
           summarize("periodic 19", rows["periodic"], total),
           summarize("adaptive 1-8", rows["adaptive"], total)]

    with open(os.path.join(RESULT_DIR, "adaptive_validation.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["策略", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        for s in out:
            w.writerow([s["name"], s["n"], "%.1f" % s["success"],
                        "%.3f" % s["mean"], "%.3f" % s["std"],
                        "%.3f" % s["p95"], "%.2f" % s["corr"],
                        "%.6f" % s["plan"], "%.2f" % s["length"]])
            print("%-14s 误差 %.3f，P95 %.3f，修正 %.2f，规划 %.4f s" %
                  (s["name"], s["mean"], s["p95"], s["corr"], s["plan"]))

    print("\n已输出：results/adaptive_validation.csv")


if __name__ == "__main__":
    main()
