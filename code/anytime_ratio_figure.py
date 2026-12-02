# -*- coding: utf-8 -*-
"""
Anytime 方案 A：配对耗时倍数图（新文件，保留此前两版图）

画法：
    (a) 直接画"配对耗时倍数 = Informed / RRT*"，阈值 500→400 mm；
        只统计同一随机种子下双方都达成的样本，未达成运行不计入。
    (b) 对照面板：同一阈值下，"配对口径倍数"与"各自达成样本口径倍数"的差异，
        直观显示各自达成样本的中位数存在选择偏差。

数据来源：results/anytime_trials.csv（由 anytime_informed_rrt.py 生成）

输出：
    results/figures/anytime_paired_ratio.png   方案 A 主图
    results/anytime_time_ratio.csv             倍数明细（便于核对与制表）

运行：python code/anytime_ratio_figure.py
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")          # 后台出图，不弹窗
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")

ALGO_STAR = "RRT*"
ALGO_INFORMED = "Informed-RRT*"
THRESHOLDS = [500.0, 450.0, 425.0, 410.0, 400.0]


def median(values):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def load_records():
    path = os.path.join(RESULT_DIR, "anytime_trials.csv")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {}
    for r in rows:
        records.setdefault((r["算法"], float(r["阈值_mm"])), []).append(r)
    return records


def build_stats(records):
    stats = []
    for th in THRESHOLDS:
        star_rows = records[(ALGO_STAR, th)]
        inf_rows = records[(ALGO_INFORMED, th)]
        star_hit = {r["随机种子"]: r for r in star_rows if r["是否达到"] == "是"}
        inf_hit = {r["随机种子"]: r for r in inf_rows if r["是否达到"] == "是"}
        common = sorted(set(star_hit) & set(inf_hit), key=int)

        # 配对口径
        s_ms = [float(star_hit[s]["首次达成耗时_ms"]) for s in common]
        i_ms = [float(inf_hit[s]["首次达成耗时_ms"]) for s in common]
        s_it = [int(star_hit[s]["首次达成迭代"]) for s in common]
        i_it = [int(inf_hit[s]["首次达成迭代"]) for s in common]

        # 各自达成样本口径（旧图的做法，存在选择偏差）
        s_all = [float(r["首次达成耗时_ms"]) for r in star_rows if r["是否达到"] == "是"]
        i_all = [float(r["首次达成耗时_ms"]) for r in inf_rows if r["是否达到"] == "是"]

        stats.append({
            "threshold": th,
            "n_paired": len(common),
            "star_ms": median(s_ms), "inf_ms": median(i_ms),
            "star_iter": median(s_it), "inf_iter": median(i_it),
            "paired_ratio": median(i_ms) / median(s_ms) if s_ms else None,
            "own_ratio": (median(i_all) / median(s_all)
                          if s_all and i_all and median(s_all) else None),
            "win": sum(1 for a, b in zip(s_it, i_it) if b < a),
        })
    return stats


def plot(stats, path):
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True)
    xs = [s["threshold"] for s in stats]

    # ---------- (a) 配对耗时倍数 ----------
    ax1.plot(xs, [s["paired_ratio"] for s in stats], "-o", color="#C0392B",
             linewidth=2.4, markersize=8, label="Paired ratio (correct)")
    ax1.axhline(1.0, color="#777777", linestyle="--", linewidth=1.2, label="Parity")
    for s in stats:
        ax1.annotate("%.2f" % s["paired_ratio"],
                     (s["threshold"], s["paired_ratio"]),
                     textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=9, color="#C0392B")
        ax1.annotate("n=%d" % s["n_paired"],
                     (s["threshold"], s["paired_ratio"]),
                     textcoords="offset points", xytext=(0, -27),
                     ha="center", fontsize=8, color="#555555")
    ax1.set_xlabel("Target path cost threshold (mm)")
    ax1.set_ylabel("Median time ratio (Informed / RRT*)")
    ax1.set_title("(a) Paired time ratio on common seeds", fontsize=12)
    ax1.invert_xaxis()
    ax1.set_ylim(0.0, 1.35)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=9, loc="lower left")

    # ---------- (b) 配对口径 vs 各自达成样本口径 ----------
    ax2.plot(xs, [s["paired_ratio"] for s in stats], "-o", color="#C0392B",
             linewidth=2.4, markersize=8, label="Paired ratio (both reached)")
    ax2.plot(xs, [s["own_ratio"] for s in stats], "--s", color="#4C82B8",
             linewidth=2.0, markersize=7, label="Own-success ratio (biased)")
    ax2.axhline(1.0, color="#777777", linestyle="--", linewidth=1.2, label="Parity")
    for s in stats:
        if s["threshold"] <= 425.0:
            ax2.annotate("%.2f" % s["own_ratio"], (s["threshold"], s["own_ratio"]),
                         textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=9, color="#4C82B8")
            ax2.annotate("%.2f" % s["paired_ratio"], (s["threshold"], s["paired_ratio"]),
                         textcoords="offset points", xytext=(0, -18),
                         ha="center", fontsize=9, color="#C0392B")
    ax2.set_xlabel("Target path cost threshold (mm)")
    ax2.set_ylabel("Median time ratio (Informed / RRT*)")
    ax2.set_title("(b) Caliber comparison at same thresholds", fontsize=12)
    ax2.invert_xaxis()
    ax2.set_ylim(0.0, 2.1)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9, loc="upper left")

    fig.suptitle("Anytime Protocol: Informed-RRT* vs RRT* Time Ratio "
                 "(20 runs per algorithm)", fontsize=13)
    # 图注放在坐标区下方，不与面板标题或曲线重叠
    fig.text(0.5, -0.05,
             "Ratio < 1 means Informed-RRT* is faster. Panels (a)(b) use only seeds where both algorithms reached "
             "the threshold; non-reached runs are excluded (n marked in (a)).\n"
             "The dashed line in (b) is the ratio from each algorithm's own success set, which is selection-biased "
             "and is shown only for comparison.",
             ha="center", va="top", fontsize=9, style="italic")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("方案 A 图已保存：%s" % path)


def main():
    records = load_records()
    stats = build_stats(records)

    out_csv = os.path.join(RESULT_DIR, "anytime_time_ratio.csv")
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["阈值_mm", "配对样本数", "配对_RRT*耗时中位数_ms",
                         "配对_Informed耗时中位数_ms", "配对耗时倍数",
                         "配对_RRT*迭代中位数", "配对_Informed迭代中位数",
                         "Informed更快次数", "各自样本耗时倍数_有偏"])
        for s in stats:
            writer.writerow(["%.0f" % s["threshold"], s["n_paired"],
                             "%.2f" % s["star_ms"], "%.2f" % s["inf_ms"],
                             "%.3f" % s["paired_ratio"],
                             "%.0f" % s["star_iter"], "%.0f" % s["inf_iter"],
                             s["win"], "%.3f" % s["own_ratio"]])
    print("倍数明细已保存：%s" % out_csv)

    print("\n%-8s %8s %14s %16s %12s" % ("阈值", "配对n", "配对倍数", "各自口径倍数", "Informed快"))
    for s in stats:
        print("%-8.0f %8d %14.3f %16.3f %10d/%d"
              % (s["threshold"], s["n_paired"], s["paired_ratio"],
                 s["own_ratio"], s["win"], s["n_paired"]))

    plot(stats, os.path.join(FIG_DIR, "anytime_paired_ratio.png"))


if __name__ == "__main__":
    main()
