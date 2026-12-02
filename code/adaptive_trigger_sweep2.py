# -*- coding: utf-8 -*-
"""第二轮自适应触发规则扫描：重点压低 P95 与规划时间。"""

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

RULES = [
    ("adaptive_n1_f8", dict(rule="adaptive", near=1.0, far=8.0)),
    ("adaptive_n1_f10", dict(rule="adaptive", near=1.0, far=10.0)),
    ("adaptive_n1.5_f8", dict(rule="adaptive", near=1.5, far=8.0)),
    ("adaptive_n2_f12", dict(rule="adaptive", near=2.0, far=12.0)),
    ("hybrid_i15_d4", dict(rule="hybrid", interval=15, base=4.0)),
    ("hybrid_i12_d4", dict(rule="hybrid", interval=12, base=4.0)),
    ("uncertainty_k1.0", dict(rule="uncertainty", k_unc=1.0, base=2.5)),
    ("uncertainty_k1.2", dict(rule="uncertainty", k_unc=1.2, base=2.5)),
]


def main():
    targets = V.load_targets()
    rows = []
    total = len(V.TARGET_IDS) * A.TRIALS_PER_TARGET
    for name, kwargs in RULES:
        for tid in V.TARGET_IDS:
            target = targets[tid]
            obstacles = V.build_obstacles(target, V.START,
                                          random.Random(V.SEED + tid),
                                          V.CLEARANCE_MARGIN)
            for k in range(A.TRIALS_PER_TARGET):
                seed = V.SEED + 1000 * tid + int(A.SIGMA) * 10 + k
                rec = A.run_adaptive(target, obstacles, A.SIGMA,
                                     random.Random(seed + 7), **kwargs)
                if rec is not None:
                    rows.append(dict(rec, rule=name))
        print("%s 完成" % name)

    with open(os.path.join(RESULT_DIR, "adaptive_trigger_sweep2.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["规则", "样本数", "成功率_%", "平均最终误差_mm",
                    "误差标准差_mm", "误差P95_mm", "平均路径修正次数",
                    "平均规划总耗时_s", "平均执行路径长度_mm"])
        for name, _ in RULES:
            recs = [r for r in rows if r["rule"] == name]
            errs = [r["error"] for r in recs]
            corr = [r["corrections"] for r in recs]
            times = [r["plan_time"] for r in recs]
            s = dict(n=len(recs), success=len(recs) / total * 100.0,
                     mean=V.mean(errs), std=V.std(errs),
                     p95=V.percentile(errs, 0.95), corr=V.mean(corr),
                     plan=V.mean(times),
                     length=V.mean([r["exec_length"] for r in recs]))
            w.writerow([name, s["n"], "%.1f" % s["success"],
                        "%.3f" % s["mean"], "%.3f" % s["std"], "%.3f" % s["p95"],
                        "%.2f" % s["corr"], "%.6f" % s["plan"], "%.2f" % s["length"]])
            print("%-18s 误差 %.3f，P95 %.3f，修正 %.2f，规划 %.4f s" %
                  (name, s["mean"], s["p95"], s["corr"], s["plan"]))
    print("\n已输出：results/adaptive_trigger_sweep2.csv")


if __name__ == "__main__":
    main()
