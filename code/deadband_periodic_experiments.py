# -*- coding: utf-8 -*-
"""
审稿意见 M1 / M3 的补充实验。

M3 死区敏感性：15 mm 噪声下，死区取 [1, 2, 3, 5, 8] mm，
    每个死区 8 个目标 × 20 次 = 160 次闭环试验。
M1 周期基线：15 mm 噪声下，不设死区，每走 19 个路径节点强制重规划一次，
    与事件触发约 9 次 / 170 节点的平均预算对齐。

所有策略复用同一批目标、同一张障碍地图、同一组随机种子，
只改变重规划触发规则，保证对比公平。

输出：
    results/deadband_sweep.csv       M3 汇总（论文 Table II）
    results/periodic_baseline.csv    M1 + 开环 + 事件触发对照
    results/deadband_trials.csv      逐次明细（审计用）

运行：
    python code/deadband_periodic_experiments.py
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

SIGMA = 15.0
TRIALS_PER_TARGET = 20
DEADBANDS = [1.0, 2.0, 3.0, 5.0, 8.0]
PERIODIC_INTERVAL = 19
PERFRAME_INTERVAL = 1


def _record(tid, trial, strategy, deadband, rec):
    if rec is None:
        return {"target_id": tid, "trial": trial, "strategy": strategy,
                "deadband": deadband, "success": False, "error": None,
                "corrections": None, "plan_time": None, "exec_length": None,
                "steps": None}
    return {"target_id": tid, "trial": trial, "strategy": strategy,
            "deadband": deadband, "success": True, "error": rec["error"],
            "corrections": rec["corrections"], "plan_time": rec["plan_time"],
            "exec_length": rec["exec_length"], "steps": rec["steps"]}


def _summary(recs, total):
    ok = [r for r in recs if r["success"]]
    if not ok:
        return None
    return {
        "n": len(ok),
        "success_rate": len(ok) / total * 100.0,
        "mean_error": V.mean([r["error"] for r in ok]),
        "std_error": V.std([r["error"] for r in ok]),
        "p95_error": V.percentile([r["error"] for r in ok], 0.95),
        "mean_corr": V.mean([r["corrections"] for r in ok]),
        "mean_plan": V.mean([r["plan_time"] for r in ok]),
        "mean_len": V.mean([r["exec_length"] for r in ok]),
    }


def main():
    targets = V.load_targets()
    all_rows = []

    for tid in V.TARGET_IDS:
        target = targets[tid]
        obstacles = V.build_obstacles(target, V.START,
                                      random.Random(V.SEED + tid),
                                      V.CLEARANCE_MARGIN)
        for k in range(TRIALS_PER_TARGET):
            seed = V.SEED + 1000 * tid + int(SIGMA) * 10 + k

            # 开环：只观测一次
            rec = V.run_open_loop(target, obstacles, SIGMA, random.Random(seed))
            all_rows.append(_record(tid, k, "开环", None, rec))

            # 事件触发：五个死区共用同一观测种子
            for d in DEADBANDS:
                rec = V.run_closed_loop(target, obstacles, SIGMA,
                                        random.Random(seed + 7), deadband=d)
                all_rows.append(_record(tid, k, "事件触发", d, rec))

            # 周期基线：每 19 个节点强制重规划
            rec = V.run_closed_loop(target, obstacles, SIGMA,
                                    random.Random(seed + 7),
                                    periodic_interval=PERIODIC_INTERVAL)
            all_rows.append(_record(tid, k, "周期", None, rec))

            # 逐帧基线：每个节点都重规划（连续视觉伺服的规划层代理）
            rec = V.run_closed_loop(target, obstacles, SIGMA,
                                    random.Random(seed + 7),
                                    periodic_interval=PERFRAME_INTERVAL)
            all_rows.append(_record(tid, k, "逐帧", None, rec))

        print("目标 #%-3d 完成" % tid)

    # ---------- 逐次明细 ----------
    with open(os.path.join(RESULT_DIR, "deadband_trials.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["目标编号", "试验编号", "策略", "死区_mm", "是否成功",
                    "最终误差_mm", "路径修正次数", "规划总耗时_s",
                    "执行路径长度_mm", "观测步数"])
        for r in all_rows:
            w.writerow([r["target_id"], r["trial"], r["strategy"],
                        "" if r["deadband"] is None else "%.1f" % r["deadband"],
                        "成功" if r["success"] else "失败",
                        "" if r["error"] is None else "%.3f" % r["error"],
                        "" if r["corrections"] is None else r["corrections"],
                        "" if r["plan_time"] is None else "%.6f" % r["plan_time"],
                        "" if r["exec_length"] is None else "%.2f" % r["exec_length"],
                        "" if r["steps"] is None else r["steps"]])

    total = len(V.TARGET_IDS) * TRIALS_PER_TARGET

    # ---------- M3 死区扫描 ----------
    rows_m3 = []
    with open(os.path.join(RESULT_DIR, "deadband_sweep.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["死区_mm", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        for d in DEADBANDS:
            recs = [r for r in all_rows
                    if r["strategy"] == "事件触发" and r["deadband"] == d]
            s = _summary(recs, total)
            if s is None:
                continue
            row = dict(s, deadband=d)
            rows_m3.append(row)
            w.writerow([d, s["n"], "%.1f" % s["success_rate"],
                        "%.3f" % s["mean_error"], "%.3f" % s["std_error"],
                        "%.3f" % s["p95_error"], "%.2f" % s["mean_corr"],
                        "%.6f" % s["mean_plan"], "%.2f" % s["mean_len"]])
            print("死区 %.1f mm：误差 %.3f mm，P95 %.3f mm，修正 %.2f 次" %
                  (d, s["mean_error"], s["p95_error"], s["mean_corr"]))

    # ---------- M1 周期基线 + 开环 / 事件触发对照 ----------
    comparisons = []
    for name, filt in (
        ("开环", lambda r: r["strategy"] == "开环"),
        ("事件触发 3 mm", lambda r: r["strategy"] == "事件触发" and r["deadband"] == 3.0),
        ("周期 19 节点", lambda r: r["strategy"] == "周期"),
        ("逐帧 1 节点", lambda r: r["strategy"] == "逐帧"),
    ):
        s = _summary([r for r in all_rows if filt(r)], total)
        if s is not None:
            comparisons.append((name, s))

    with open(os.path.join(RESULT_DIR, "periodic_baseline.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["策略", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        for name, s in comparisons:
            w.writerow([name, s["n"], "%.1f" % s["success_rate"],
                        "%.3f" % s["mean_error"], "%.3f" % s["std_error"],
                        "%.3f" % s["p95_error"], "%.2f" % s["mean_corr"],
                        "%.6f" % s["mean_plan"], "%.2f" % s["mean_len"]])
            print("%-12s 误差 %.3f mm，修正 %.2f 次，规划 %.4f s" %
                  (name, s["mean_error"], s["mean_corr"], s["mean_plan"]))

    print("\n已输出：results/deadband_sweep.csv")
    print("已输出：results/periodic_baseline.csv")
    print("已输出：results/deadband_trials.csv")


if __name__ == "__main__":
    main()
