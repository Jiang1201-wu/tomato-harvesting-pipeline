# -*- coding: utf-8 -*-
"""
改进事件触发规则的原型扫描（15 mm 噪声，160 次/规则）。

对比三类触发规则：
    1) adaptive   ：死区随剩余路径长度线性变化（远端大、近端小）
    2) hybrid     ：最小节点间隔 + 死区，二者同时满足才重规划
    3) uncertainty：死区随估计不确定度 sigma/sqrt(n) 收缩

目标：在不牺牲最终误差的前提下，减少重规划次数与累计规划时间，
特别是要优于固定 19 节点周期基线。

输出：
    results/adaptive_trigger_sweep.csv
    results/adaptive_trigger_trials.csv

运行：
    python code/adaptive_trigger_experiments.py
"""

import csv
import math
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


def run_adaptive(target, obstacles, sigma, rng, rule,
                 near=2.0, far=8.0, k_unc=1.5, interval=19, base=3.0,
                 estimator="mean", audit=False):
    p = V.START
    obs_sum_x = obs_sum_y = 0.0
    n_obs = 0
    path = None
    planned_goal = None
    idx = 0
    corrections = 0
    plan_time = 0.0
    exec_length = 0.0
    steps = 0
    nodes_since = 0
    initial_dist = None
    replan_failures = 0

    while steps < V.MAX_STEPS:
        steps += 1
        obs = V.observe(target, sigma, rng)
        obs_sum_x += obs[0]
        obs_sum_y += obs[1]
        n_obs += 1
        estimate = obs if estimator == "last" else (obs_sum_x / n_obs, obs_sum_y / n_obs)
        if initial_dist is None:
            initial_dist = max(V.dist(p, estimate), 1e-6)

        if path is None:
            path, dt, ok = V.plan_with_retry(p, estimate, obstacles, rng)
            plan_time += dt
            if not ok:
                return None
            planned_goal = estimate
            idx = 0
            nodes_since = 0
        else:
            remaining = V.dist(p, estimate)
            trigger = False
            if rule == "adaptive":
                frac = min(1.0, remaining / initial_dist)
                db = near + (far - near) * frac
                trigger = V.dist(estimate, planned_goal) > db
            elif rule == "hybrid":
                trigger = (nodes_since >= interval
                           and V.dist(estimate, planned_goal) > base)
            elif rule == "uncertainty":
                db = max(base, k_unc * sigma / math.sqrt(n_obs))
                trigger = V.dist(estimate, planned_goal) > db
            else:
                raise ValueError(rule)
            if trigger:
                new_path, dt, ok = V.plan_with_retry(p, estimate, obstacles, rng)
                plan_time += dt
                if ok:
                    path, planned_goal, idx = new_path, estimate, 0
                    corrections += 1
                    nodes_since = 0
                else:
                    replan_failures += 1

        if idx + 1 < len(path):
            prev = p
            idx += 1
            p = path[idx]
            exec_length += V.dist(prev, p)
            nodes_since += 1
            continue

        if V.dist(p, estimate) <= V.STOP_TOL:
            break
        new_path, dt, ok = V.plan_with_retry(p, estimate, obstacles, rng)
        plan_time += dt
        if not ok:
            replan_failures += 1
            break
        path, planned_goal, idx = new_path, estimate, 0
        corrections += 1
        nodes_since = 0

    rec = {"success": True, "error": V.dist(p, target),
            "corrections": corrections, "plan_time": plan_time,
            "exec_length": exec_length, "steps": steps}
    if audit:
        rec["replan_failures"] = replan_failures
    return rec


RULES = [
    ("adaptive_n2_f6", dict(rule="adaptive", near=2.0, far=6.0)),
    ("adaptive_n2_f8", dict(rule="adaptive", near=2.0, far=8.0)),
    ("adaptive_n2_f10", dict(rule="adaptive", near=2.0, far=10.0)),
    ("adaptive_n3_f8", dict(rule="adaptive", near=3.0, far=8.0)),
    ("hybrid_i19_d3", dict(rule="hybrid", interval=19, base=3.0)),
    ("hybrid_i19_d5", dict(rule="hybrid", interval=19, base=5.0)),
    ("uncertainty_k1.5", dict(rule="uncertainty", k_unc=1.5, base=3.0)),
    ("uncertainty_k2.0", dict(rule="uncertainty", k_unc=2.0, base=3.0)),
]


def main():
    targets = V.load_targets()
    all_rows = []

    for name, kwargs in RULES:
        for tid in V.TARGET_IDS:
            target = targets[tid]
            obstacles = V.build_obstacles(target, V.START,
                                          random.Random(V.SEED + tid),
                                          V.CLEARANCE_MARGIN)
            for k in range(TRIALS_PER_TARGET):
                seed = V.SEED + 1000 * tid + int(SIGMA) * 10 + k
                rec = run_adaptive(target, obstacles, SIGMA,
                                   random.Random(seed + 7), **kwargs)
                if rec is None:
                    continue
                all_rows.append(dict(rec, rule=name, target_id=tid, trial=k))
        print("%s 完成" % name)

    with open(os.path.join(RESULT_DIR, "adaptive_trigger_trials.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["规则", "目标编号", "试验编号", "最终误差_mm",
                    "路径修正次数", "规划总耗时_s", "执行路径长度_mm", "观测步数"])
        for r in all_rows:
            w.writerow([r["rule"], r["target_id"], r["trial"],
                        "%.3f" % r["error"], r["corrections"],
                        "%.6f" % r["plan_time"], "%.2f" % r["exec_length"],
                        r["steps"]])

    total = len(V.TARGET_IDS) * TRIALS_PER_TARGET
    summary = []
    for name, _ in RULES:
        recs = [r for r in all_rows if r["rule"] == name]
        errs = [r["error"] for r in recs]
        corr = [r["corrections"] for r in recs]
        times = [r["plan_time"] for r in recs]
        summary.append({
            "rule": name, "n": len(recs),
            "success_rate": len(recs) / total * 100.0,
            "mean_error": V.mean(errs), "std_error": V.std(errs),
            "p95_error": V.percentile(errs, 0.95),
            "mean_corr": V.mean(corr), "mean_plan": V.mean(times),
            "mean_len": V.mean([r["exec_length"] for r in recs]),
        })

    with open(os.path.join(RESULT_DIR, "adaptive_trigger_sweep.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["规则", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        for s in summary:
            w.writerow([s["rule"], s["n"], "%.1f" % s["success_rate"],
                        "%.3f" % s["mean_error"], "%.3f" % s["std_error"],
                        "%.3f" % s["p95_error"], "%.2f" % s["mean_corr"],
                        "%.6f" % s["mean_plan"], "%.2f" % s["mean_len"]])
            print("%-16s 误差 %.3f mm，P95 %.3f，修正 %.2f，规划 %.4f s" %
                  (s["rule"], s["mean_error"], s["p95_error"],
                   s["mean_corr"], s["mean_plan"]))

    print("\n已输出：results/adaptive_trigger_sweep.csv")
    print("已输出：results/adaptive_trigger_trials.csv")


if __name__ == "__main__":
    main()
