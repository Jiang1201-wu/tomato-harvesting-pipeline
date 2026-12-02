# -*- coding: utf-8 -*-
"""
Evaluate the main YOLO11n model and the additional seed runs on the Laboro test split.

Outputs:
    results/yolo_seed_variance.csv
"""

import csv
import os
import sys

import numpy as np
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RUN_DIR = os.path.join(PROJECT_DIR, "results", "yolo_train")
DATA_YAML = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "data.yaml")
OUT = os.path.join(PROJECT_DIR, "results", "yolo_seed_variance.csv")

CANDIDATES = [
    (0, os.path.join(PROJECT_DIR, "data", "models", "tomato_laboro_best.pt")),
    (1, os.path.join(RUN_DIR, "laboro_yolo11n_seed1", "weights", "best.pt")),
    (2, os.path.join(RUN_DIR, "laboro_yolo11n_seed2", "weights", "best.pt")),
]


def main():
    rows = []
    for seed, weights in CANDIDATES:
        if not os.path.exists(weights):
            print("skip seed %d: missing %s" % (seed, weights))
            continue
        model = YOLO(weights)
        metrics = model.val(data=DATA_YAML, split="test", imgsz=640, batch=16,
                            device="cpu", plots=False, verbose=False)
        d = metrics.results_dict
        rows.append([
            seed,
            "%.4f" % d.get("metrics/mAP50(B)", float("nan")),
            "%.4f" % d.get("metrics/mAP50-95(B)", float("nan")),
            "%.4f" % d.get("metrics/precision(B)", float("nan")),
            "%.4f" % d.get("metrics/recall(B)", float("nan")),
        ])
        print("seed %d: %s" % (seed, rows[-1][1:]))

    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "mAP50", "mAP50-95", "precision", "recall"])
        w.writerows(rows)

    if rows:
        arr = np.array([[float(x) for x in r[1:]] for r in rows])
        print("mean", np.round(arr.mean(axis=0), 4))
        print("std ", np.round(arr.std(axis=0, ddof=1), 4) if len(rows) > 1 else "n/a")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
