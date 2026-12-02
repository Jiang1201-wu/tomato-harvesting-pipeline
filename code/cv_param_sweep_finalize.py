# -*- coding: utf-8 -*-
"""
Select the globally best configuration across all sweep stages and evaluate it
once on the test split. This avoids selecting only the Stage-C cross candidates.

Output:
    results/cv_param_sweep_test.csv
"""

import csv
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
sys.path.insert(0, SCRIPT_DIR)

from cv_param_sweep import (  # noqa: E402
    VAL_IMG, VAL_LBL, TEST_IMG, TEST_LBL, OUT_VAL, OUT_TEST,
    load_items, run_configs, metrics, cfg,
)


def parse(row):
    hue = (0, int(row["h_hi1"]), int(row["h_lo2"]), 180)
    return cfg(hue=hue, s=int(row["s_min"]), v=int(row["v_min"]),
               area=float(row["min_area"]), circ=float(row["min_circularity"]),
               aspect=(float(row["min_aspect"]), float(row["max_aspect"])))


def main():
    with open(OUT_VAL, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["_f1"] = float(r["f1"])
        r["_recall"] = float(r["recall"])
        r["_precision"] = float(r["precision"])
        r["_cfg"] = parse(r)

    best_f1 = max(rows, key=lambda r: (r["_f1"], r["_recall"]))
    best_recall = max(rows, key=lambda r: (r["_recall"], r["_f1"]))
    print("global best F1    : stage=%s P=%.4f R=%.4f F1=%.4f"
          % (best_f1["stage"], best_f1["_precision"], best_f1["_recall"], best_f1["_f1"]))
    print("global best recall: stage=%s P=%.4f R=%.4f F1=%.4f"
          % (best_recall["stage"], best_recall["_precision"], best_recall["_recall"], best_recall["_f1"]))

    test = load_items(TEST_IMG, TEST_LBL)
    candidates = [("best_f1", best_f1), ("best_recall", best_recall)]
    for name, r in candidates:
        stats = {}
        run_configs(test, [r["_cfg"]], stats)
        p, rec, f1, hits, ndet, ngt = metrics(stats[r["_cfg"]])
        r["_test"] = (p, rec, f1, hits, ndet, ngt)
        print("test %-12s P=%.4f R=%.4f F1=%.4f" % (name, p, rec, f1))

    default = cfg()
    dstats = {}
    run_configs(test, [default], dstats)
    dp, dr, df1, dhits, dndet, dngt = metrics(dstats[default])
    print("test %-12s P=%.4f R=%.4f F1=%.4f" % ("default", dp, dr, df1))

    with open(OUT_TEST, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "stage", "h_hi1", "h_lo2", "s_min", "v_min", "min_area",
                    "min_circularity", "min_aspect", "max_aspect",
                    "precision", "recall", "f1", "hits", "detections", "gt"])
        for name, r in candidates:
            p, rec, f1, hits, ndet, ngt = r["_test"]
            w.writerow([name, r["stage"], r["h_hi1"], r["h_lo2"], r["s_min"], r["v_min"],
                        r["min_area"], r["min_circularity"], r["min_aspect"], r["max_aspect"],
                        "%.4f" % p, "%.4f" % rec, "%.4f" % f1, hits, ndet, ngt])
        w.writerow(["default", "default", 10, 170, 100, 100, 500, 0.6, 0.7, 1.4,
                    "%.4f" % dp, "%.4f" % dr, "%.4f" % df1, dhits, dndet, dngt])
    print("wrote", OUT_TEST)


if __name__ == "__main__":
    main()
