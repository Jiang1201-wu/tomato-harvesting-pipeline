# -*- coding: utf-8 -*-
"""
OpenCV baseline parameter sweep on the Laboro validation split.

Optimized: each validation image is read and converted to HSV once; all
configurations reuse the cached HSV image.

Protocol:
    1. Sweep HSV thresholds and geometric limits on the 65-image validation split.
    2. Select the best validation F1 configuration (and the highest-recall one).
    3. Evaluate both on the 161-image test split, which is never used for tuning.

Outputs:
    results/cv_param_sweep_val.csv
    results/cv_param_sweep_test.csv
"""

import csv
import itertools
import math
import os
import sys

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
sys.path.insert(0, SCRIPT_DIR)

from compare_yolo_vs_cv import load_yolo_labels, match_one_to_one, cv_box  # noqa: E402

VAL_IMG = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "images", "val")
VAL_LBL = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "labels", "val")
TEST_IMG = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "images", "test")
TEST_LBL = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "labels", "test")
OUT_VAL = os.path.join(PROJECT_DIR, "results", "cv_param_sweep_val.csv")
OUT_TEST = os.path.join(PROJECT_DIR, "results", "cv_param_sweep_test.csv")

HUE_RANGES = [(0, 10, 170, 180), (0, 15, 165, 180),
              (0, 20, 160, 180), (0, 5, 175, 180)]
S_MINS = [60, 80, 100, 120, 140]
V_MINS = [60, 80, 100, 120, 140]
AREAS = [100, 200, 300, 500, 800]
CIRCS = [0.3, 0.4, 0.5, 0.6]
ASPECTS = [(0.5, 1.6), (0.6, 1.5), (0.7, 1.4)]
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
MIN_AREA_NOISE = 50.0


def cfg(hue=(0, 10, 170, 180), s=100, v=100, area=500, circ=0.6, aspect=(0.7, 1.4)):
    return (hue, s, v, area, circ, aspect[0], aspect[1])


def load_items(img_dir, lbl_dir):
    out = []
    for name in sorted(os.listdir(img_dir)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(img_dir, name)
        img = cv2.imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_yolo_labels(os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt"), w, h)
        out.append((path, [g["box"] for g in gt]))
    return out


def detect_hsv(hsv, c):
    hue, s, v, area_min, circ_min, asp_min, asp_max = c
    lower1 = np.array([hue[0], s, v], dtype=np.uint8)
    upper1 = np.array([hue[1], 255, 255], dtype=np.uint8)
    lower2 = np.array([hue[2], s, v], dtype=np.uint8)
    upper2 = np.array([hue[3], 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA_NOISE or area <= area_min:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4.0 * math.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0
        aspect = float(w) / float(h) if h > 0 else 0.0
        if circularity <= circ_min or not (asp_min <= aspect <= asp_max):
            continue
        boxes.append((x, y, x + w, y + h))
    return boxes


def run_configs(items, configs, stats):
    """Accumulate hits/detections/gt for every config over all images."""
    for c in configs:
        stats[c] = [0, 0, 0]
    for path, gt in items:
        img = cv2.imread(path)
        if img is None:
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for c in configs:
            boxes = detect_hsv(hsv, c)
            pairs, _ = match_one_to_one(boxes, gt)
            st = stats.setdefault(c, [0, 0, 0])
            st[0] += len(pairs)
            st[1] += len(boxes)
            st[2] += len(gt)


def metrics(st):
    hits, ndet, ngt = st
    p = hits / ndet if ndet else 0.0
    r = hits / ngt if ngt else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1, hits, ndet, ngt


def row(stage, c, st):
    hue, s, v, area, circ, amin, amax = c
    p, r, f1, hits, ndet, ngt = metrics(st)
    return [stage, hue[1], hue[2], s, v, area, circ, amin, amax,
            "%.4f" % p, "%.4f" % r, "%.4f" % f1, hits, ndet, ngt]


def main():
    val = load_items(VAL_IMG, VAL_LBL)
    test = load_items(TEST_IMG, TEST_LBL)
    print("val images=%d, test images=%d" % (len(val), len(test)), flush=True)

    stats = {}
    rows = []

    configs_a = [cfg(hue=h, s=s, v=v) for h, s, v in itertools.product(HUE_RANGES, S_MINS, V_MINS)]
    run_configs(val, configs_a, stats)
    rows += [row("A_hsv", c, stats[c]) for c in configs_a]
    ranked_a = sorted(configs_a, key=lambda c: (-metrics(stats[c])[2], -metrics(stats[c])[1]))
    pa, ra, fa = metrics(stats[ranked_a[0]])[:3]
    print("stage A done: best F1=%.4f recall=%.4f" % (fa, ra), flush=True)

    configs_b = [cfg(area=a, circ=c, aspect=asp)
                 for a, c, asp in itertools.product(AREAS, CIRCS, ASPECTS)]
    run_configs(val, configs_b, stats)
    rows += [row("B_geometry", c, stats[c]) for c in configs_b]
    ranked_b = sorted(configs_b, key=lambda c: (-metrics(stats[c])[2], -metrics(stats[c])[1]))
    pb, rb, fb = metrics(stats[ranked_b[0]])[:3]
    print("stage B done: best F1=%.4f recall=%.4f" % (fb, rb), flush=True)

    configs_c = []
    for ca, cb in itertools.product(ranked_a[:3], ranked_b[:3]):
        configs_c.append(cfg(hue=ca[0], s=ca[1], v=ca[2],
                             area=cb[3], circ=cb[4], aspect=(cb[5], cb[6])))
    configs_c = list(dict.fromkeys(configs_c))
    run_configs(val, configs_c, stats)
    rows += [row("C_cross", c, stats[c]) for c in configs_c]
    ranked_c = sorted(configs_c, key=lambda c: (-metrics(stats[c])[2], -metrics(stats[c])[1]))
    print("stage C done: best F1=%.4f recall=%.4f" % metrics(stats[ranked_c[0]])[:2], flush=True)

    with open(OUT_VAL, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "h_hi1", "h_lo2", "s_min", "v_min", "min_area",
                    "min_circularity", "min_aspect", "max_aspect",
                    "precision", "recall", "f1", "hits", "detections", "gt"])
        w.writerows(rows)

    # Select on validation, evaluate once on test.
    best_f1 = ranked_c[0]
    best_recall = max(configs_c, key=lambda c: (metrics(stats[c])[1], metrics(stats[c])[2]))
    candidates = [("best_f1", best_f1), ("best_recall", best_recall), ("default", cfg())]
    test_stats = {}
    for name, c in candidates:
        run_configs(test, [c], test_stats)
        st = test_stats[c]
        p, r, f1, hits, ndet, ngt = metrics(st)
        print("test %-12s P=%.4f R=%.4f F1=%.4f" % (name, p, r, f1), flush=True)

    with open(OUT_TEST, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "h_hi1", "h_lo2", "s_min", "v_min", "min_area",
                    "min_circularity", "min_aspect", "max_aspect",
                    "precision", "recall", "f1", "hits", "detections", "gt"])
        for name, c in candidates:
            hue, s, v, area, circ, amin, amax = c
            p, r, f1, hits, ndet, ngt = metrics(test_stats[c])
            w.writerow([name, hue[1], hue[2], s, v, area, circ, amin, amax,
                        "%.4f" % p, "%.4f" % r, "%.4f" % f1, hits, ndet, ngt])

    print("wrote", OUT_VAL, flush=True)
    print("wrote", OUT_TEST, flush=True)


if __name__ == "__main__":
    main()
