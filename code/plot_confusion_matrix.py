# -*- coding: utf-8 -*-
"""
按本文统一口径重算 YOLO 在 Laboro 测试集上的混淆矩阵并绘图

口径（与 compare_yolo_vs_cv.py 一致）：
    conf = 0.25，IoU >= 0.40，类别无关的一对一贪心匹配
    匹配上的 (真值类别, 预测类别) 计入矩阵；未匹配的真值记为漏检，未匹配的预测记为误检。

输出：
    results/figures/confusion_matrix_yolo.png（300 dpi）
    results/yolo_confusion_matrix.csv
"""

import csv
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR

WEIGHTS = os.path.join(PROJECT_DIR, "data", "models", "tomato_laboro_best.pt")
IMG_DIR = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "images", "test")
LBL_DIR = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "labels", "test")
OUT_DIR = os.path.join(PROJECT_DIR, "results", "figures")
CSV_PATH = os.path.join(PROJECT_DIR, "results", "yolo_confusion_matrix.csv")

CLASS_NAMES = ["Fully-ripe", "Semi-ripe", "Unripe"]
CONF = 0.25
IOU_THR = 0.40


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def load_gt(path, w, h):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            out.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def greedy_match(preds, gts):
    """类别无关的一对一匹配，返回 [(gt_idx, pred_idx)]。"""
    cand = []
    for i, (_, gb) in enumerate(gts):
        for j, (_, pb) in enumerate(preds):
            ov = iou(gb, pb)
            if ov >= IOU_THR:
                cand.append((ov, i, j))
    cand.sort(key=lambda t: -t[0])
    used_g, used_p, pairs = set(), set(), []
    for _, i, j in cand:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        pairs.append((i, j))
    return pairs


def main():
    model = YOLO(WEIGHTS)
    files = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".png")))

    mat = np.zeros((3, 3), dtype=int)
    n_gt = n_pred = n_miss = n_fp = 0

    for name in files:
        img = cv2.imread(os.path.join(IMG_DIR, name))
        h, w = img.shape[:2]
        gts = load_gt(os.path.join(LBL_DIR, os.path.splitext(name)[0] + ".txt"), w, h)

        res = model.predict(img, imgsz=640, conf=CONF, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
                preds.append((int(c), tuple(float(v) for v in b)))

        pairs = greedy_match(preds, gts)
        for gi, pj in pairs:
            mat[gts[gi][0], preds[pj][0]] += 1
        n_gt += len(gts)
        n_pred += len(preds)
        n_miss += len(gts) - len(pairs)
        n_fp += len(preds) - len(pairs)

    print("测试图 %d 张 | 真值 %d | 预测 %d | 漏检 %d | 误检 %d"
          % (len(files), n_gt, n_pred, n_miss, n_fp))
    print("\n混淆矩阵（行=真值，列=预测）：")
    print("%-12s %10s %10s %10s" % ("", *CLASS_NAMES))
    for i, nm in enumerate(CLASS_NAMES):
        print("%-12s %10d %10d %10d" % (nm, mat[i, 0], mat[i, 1], mat[i, 2]))

    print("\n按行归一化（每类真值的去向）：")
    for i, nm in enumerate(CLASS_NAMES):
        tot = max(int(mat[i].sum()), 1)
        print("%-12s %6.1f%% %6.1f%% %6.1f%%"
              % (nm, mat[i, 0] / tot * 100, mat[i, 1] / tot * 100, mat[i, 2] / tot * 100))

    # ---------------- 绘图 ----------------
    os.makedirs(OUT_DIR, exist_ok=True)
    row_tot = mat.sum(axis=1, keepdims=True).astype(float)
    norm = np.divide(mat, row_tot, out=np.zeros_like(mat, dtype=float), where=row_tot > 0)

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            txt = "%d\n(%.1f%%)" % (mat[i, j], norm[i, j] * 100)
            color = "white" if norm[i, j] > 0.55 else "#222222"
            ax.text(j, i, txt, ha="center", va="center", fontsize=11, color=color)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("YOLO Confusion Matrix on Laboro Test Set\n(conf=0.25, IoU>=0.40, %d images, %d instances)"
                 % (len(files), n_gt), fontsize=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Recall (row-normalized)", fontsize=10)
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "confusion_matrix_yolo.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\n图已保存：%s" % out_png)

    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.writer(f)
        w_.writerow(["真值\\预测"] + CLASS_NAMES + ["该真值类总数"])
        for i, nm in enumerate(CLASS_NAMES):
            w_.writerow([nm] + list(mat[i]) + [int(mat[i].sum())])
        w_.writerow(["漏检(未匹配真值)"] + [n_miss, "", "", n_gt])
        w_.writerow(["误检(未匹配预测)", n_fp, "", "", n_pred])
    print("矩阵已保存：%s" % CSV_PATH)


if __name__ == "__main__":
    main()
