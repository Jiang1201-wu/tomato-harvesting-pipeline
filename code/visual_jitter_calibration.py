# -*- coding: utf-8 -*-
"""
M2 视觉抖动标定。

说明：
    Laboro Tomato 是静态图像数据集，不是连续视频，因此无法直接测量
    "同一目标在相邻帧的检测框中心抖动"。这里采用可控扰动标定：
    把测试图缩到机器人工作分辨率 640 × 480，对图像施加
    小幅平移（±2 / ±4 px）、亮度变化（±10%）、JPEG 压缩和轻微模糊，
    重新调用 YOLO，匹配同一类别、同一目标的检测框，统计
    检测中心相对期望位置的残差标准差。

    该值是检测器定位抖动的受控下界，不等同于真实机器人视频中的
    时序抖动；论文中应把它作为 15 mm 压力档的校准依据，而不是
    直接替换 15 mm 的极端工况。

输出：
    results/visual_jitter_trials.csv    逐次残差（px）
    results/visual_jitter_summary.csv   汇总（px / mm）

运行：
    python code/visual_jitter_calibration.py
"""

import csv
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
WEIGHTS = os.path.join(PROJECT_DIR, "data", "models", "tomato_laboro_best.pt")
TEST_DIR = os.path.join(PROJECT_DIR, "data", "laboro_raw", "laboro_tomato", "test")

N_IMAGES = 30
IMGSZ = 640
CONF = 0.50
MATCH_RADIUS_PX = 15.0
MM_PER_PX = 1.25          # 论文 640 px ↔ 800 mm 的水平比例


def detect(model, image):
    """返回 [(cx, cy, cls, conf), ...]，坐标单位为输入图像像素。"""
    res = model.predict(image, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    xy = res.boxes.xyxy.cpu().numpy()
    cf = res.boxes.conf.cpu().numpy()
    cl = res.boxes.cls.cpu().numpy().astype(int)
    return [((x1 + x2) / 2.0, (y1 + y2) / 2.0, int(c), float(s))
            for (x1, y1, x2, y2), c, s in zip(xy, cl, cf)]


def match(dets, cls, expected, radius=MATCH_RADIUS_PX):
    cand = [d for d in dets if d[2] == cls]
    if not cand:
        return None
    d = min(cand, key=lambda z: (z[0] - expected[0]) ** 2 + (z[1] - expected[1]) ** 2)
    if np.hypot(d[0] - expected[0], d[1] - expected[1]) > radius:
        return None
    return d


def main():
    files = sorted(f for f in os.listdir(TEST_DIR)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))[:N_IMAGES]
    model = YOLO(WEIGHTS)
    rows = []

    for name in files:
        im0 = cv2.imread(os.path.join(TEST_DIR, name))
        if im0 is None:
            continue
        im = cv2.resize(im0, (640, 480), interpolation=cv2.INTER_AREA)
        ref = detect(model, im)
        if not ref:
            continue
        cx, cy, cls, conf = max(ref, key=lambda d: d[3])

        perturbations = []
        for dx in (-4, -2, 0, 2, 4):
            for dy in (-4, -2, 0, 2, 4):
                if dx == 0 and dy == 0:
                    continue
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(im, M, (640, 480),
                                         borderMode=cv2.BORDER_REPLICATE)
                perturbations.append(("shift_%+d_%+d" % (dx, dy),
                                      shifted, (cx + dx, cy + dy)))

        perturbations.append(("bright_+10", cv2.convertScaleAbs(im, alpha=1.10, beta=10), (cx, cy)))
        perturbations.append(("bright_-10", cv2.convertScaleAbs(im, alpha=0.90, beta=-10), (cx, cy)))
        perturbations.append(("blur_0.6", cv2.GaussianBlur(im, (3, 3), 0.6), (cx, cy)))

        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            perturbations.append(("jpeg_q70", cv2.imdecode(buf, cv2.IMREAD_COLOR), (cx, cy)))

        for tag, pert, expected in perturbations:
            d = match(detect(model, pert), cls, expected)
            if d is None:
                continue
            rows.append({
                "image": name, "perturbation": tag, "cls": cls,
                "ref_conf": conf,
                "dx_px": d[0] - expected[0], "dy_px": d[1] - expected[1],
            })

    with open(os.path.join(RESULT_DIR, "visual_jitter_trials.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["图像", "扰动", "类别", "参考置信度", "dx_px", "dy_px"])
        for r in rows:
            w.writerow([r["image"], r["perturbation"], r["cls"],
                        "%.3f" % r["ref_conf"], "%.3f" % r["dx_px"],
                        "%.3f" % r["dy_px"]])

    if not rows:
        print("没有匹配到足够的检测，无法标定。")
        return

    dx = np.array([r["dx_px"] for r in rows])
    dy = np.array([r["dy_px"] for r in rows])
    std_x = float(dx.std(ddof=1))
    std_y = float(dy.std(ddof=1))
    sigma_x = std_x * MM_PER_PX
    sigma_y = std_y * MM_PER_PX
    sigma_eq = float(np.sqrt((sigma_x ** 2 + sigma_y ** 2) / 2.0))
    rms_px = float(np.sqrt(np.mean(dx ** 2 + dy ** 2)))

    with open(os.path.join(RESULT_DIR, "visual_jitter_summary.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["匹配样本数", "std_x_px", "std_y_px", "rms_px",
                    "sigma_x_mm", "sigma_y_mm", "sigma_eq_mm", "mm_per_px"])
        w.writerow([len(rows), "%.4f" % std_x, "%.4f" % std_y, "%.4f" % rms_px,
                    "%.4f" % sigma_x, "%.4f" % sigma_y, "%.4f" % sigma_eq,
                    MM_PER_PX])

    print("匹配样本数：%d" % len(rows))
    print("std_px：x=%.3f, y=%.3f, rms=%.3f" % (std_x, std_y, rms_px))
    print("等效观测噪声：sigma_x=%.3f mm, sigma_y=%.3f mm, sigma_eq=%.3f mm"
          % (sigma_x, sigma_y, sigma_eq))
    print("已输出：results/visual_jitter_trials.csv")
    print("已输出：results/visual_jitter_summary.csv")
    print("注意：Laboro 为静态图像，该值是受控扰动下的定位抖动下界，"
          "不是真实视频的时序抖动。")


if __name__ == "__main__":
    main()
