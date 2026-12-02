# -*- coding: utf-8 -*-
"""
Measure the OpenCV baseline at 640x640 for a like-for-like latency comparison
with YOLO11n (which operates on 640x640 inputs).

Outputs:
    results/cv_640_timing.csv   per-image detection and resize+detection times
"""

import csv
import os
import sys
import time

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
sys.path.insert(0, SCRIPT_DIR)
from traditional_cv_detector import TomatoCVDetector  # noqa: E402

SETS = [
    ("laboro", os.path.join(PROJECT_DIR, "data", "laboro_yolo", "images", "test")),
    ("field", os.path.join(PROJECT_DIR, "data", "images")),
]
OUT = os.path.join(PROJECT_DIR, "results", "cv_640_timing.csv")


def images(d):
    return [f for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]


def main():
    detector = TomatoCVDetector()
    rows = []
    for name, folder in SETS:
        for f in images(folder):
            img = cv2.imread(os.path.join(folder, f))
            if img is None:
                continue
            t0 = time.perf_counter()
            small = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
            res = detector.detect(small)
            total_ms = (time.perf_counter() - t0) * 1000.0
            rows.append([name, f, "%.3f" % res["elapsed_ms"], "%.3f" % total_ms])

    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "image", "cv_detect_ms", "cv_resize_plus_detect_ms"])
        w.writerows(rows)

    det = np.array([float(r[2]) for r in rows])
    total = np.array([float(r[3]) for r in rows])
    print("n=%d detect mean=%.2f ms median=%.2f; resize+detect mean=%.2f ms median=%.2f"
          % (len(rows), det.mean(), np.median(det), total.mean(), np.median(total)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
