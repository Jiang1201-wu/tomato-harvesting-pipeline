# -*- coding: utf-8 -*-
"""
Target-clustered bootstrap for the main adaptive-vs-baseline error differences.

Trials share targets, so treating every trial as independent understates the
uncertainty. This script resamples the eight target clusters with replacement.

Output:
    results/cluster_bootstrap.csv
"""

import csv
import os
from collections import defaultdict

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
OUT = os.path.join(PROJECT_DIR, "results", "cluster_bootstrap.csv")


def read(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def paired(adaptive, base):
    a = {(r["目标编号"], r["试验编号"]): float(r["最终误差_mm"])
         for r in adaptive if r["噪声档_mm"] == "15.0"}
    out = []
    for r in base:
        if r["是否成功"] != "成功":
            continue
        key = (r["目标编号"], r["试验编号"])
        if key in a:
            out.append((r["目标编号"], a[key] - float(r["最终误差_mm"])))
    return out


def cluster_bootstrap(pairs, n_boot=20000, seed=0):
    by = defaultdict(list)
    for tid, d in pairs:
        by[tid].append(d)
    ids = sorted(by)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(ids, size=len(ids), replace=True)
        vals = [x for tid in sample for x in by[tid]]
        means.append(float(np.mean(vals)))
    return float(np.mean([d for _, d in pairs])), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5)), len(pairs), len(ids)


def main():
    adaptive = read(os.path.join(PROJECT_DIR, "results", "adaptive_cl_trials.csv"))
    base = read(os.path.join(PROJECT_DIR, "results", "deadband_trials.csv"))

    rows = []
    for label, strategy, deadband in [
        ("adaptive_minus_fixed_5mm", "事件触发", "5.0"),
        ("adaptive_minus_fixed_3mm", "事件触发", "3.0"),
        ("adaptive_minus_periodic_19", "周期", ""),
    ]:
        subset = [r for r in base if r["策略"] == strategy and r["死区_mm"] == deadband]
        pairs = paired(adaptive, subset)
        mean, lo, hi, n, k = cluster_bootstrap(pairs)
        rows.append([label, "%.4f" % mean, "%.4f" % lo, "%.4f" % hi, n, k])
        print("%-28s mean=%+.3f CI=[%+.3f, %+.3f] n=%d targets=%d"
              % (label, mean, lo, hi, n, k))

    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "mean_diff_mm", "ci95_low", "ci95_high", "n_pairs", "n_targets"])
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
