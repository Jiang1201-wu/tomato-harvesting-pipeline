# -*- coding: utf-8 -*-
"""
在 Laboro Tomato 测试集上评估 YOLO 模型，输出论文可用的指标

指标：
    mAP50、mAP50-95、Precision、Recall（整体）
    每个成熟度类别的 AP / P / R
    结果写入 results/laboro_eval_metrics.csv，并在 results/yolo_eval/ 下保存 PR 曲线、混淆矩阵。

用法：
    python code/evaluate_yolo_laboro.py --weights data/models/tomato_laboro_best.pt
"""

import argparse
import csv
import os

from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR

DATA_YAML = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "data.yaml")
OUT_DIR = os.path.join(PROJECT_DIR, "results", "yolo_eval")
CSV_PATH = os.path.join(PROJECT_DIR, "results", "laboro_eval_metrics.csv")


def main():
    ap = argparse.ArgumentParser(description="Laboro 测试集评估")
    ap.add_argument("--weights", default=os.path.join(PROJECT_DIR, "data", "models",
                                                      "tomato_laboro_best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.001, help="mAP 计算用低阈值")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    if not os.path.exists(args.weights):
        raise FileNotFoundError("找不到权重：%s" % args.weights)

    model = YOLO(args.weights)
    metrics = model.val(data=DATA_YAML, split=args.split, imgsz=args.imgsz,
                        batch=args.batch, conf=args.conf, device="cpu",
                        project=OUT_DIR, name="laboro_test", exist_ok=True, plots=True,
                        verbose=True)

    box = metrics.box
    names = metrics.names if hasattr(metrics, "names") else {}
    print("\n================ Laboro 测试集评估（YOLO） ================")
    print("mAP50      : %.4f" % box.map50)
    print("mAP50-95   : %.4f" % box.map)
    print("Precision  : %.4f" % box.mp)
    print("Recall     : %.4f" % box.mr)

    rows = [["类别", "AP50", "AP50-95", "Precision", "Recall"]]
    print("\n%-14s %8s %10s %10s %8s" % ("类别", "AP50", "AP50-95", "P", "R"))
    for idx, cls_id in enumerate(box.ap_class_index):
        name = names.get(int(cls_id), str(cls_id)) if isinstance(names, dict) else str(cls_id)
        p = box.p[idx] if idx < len(box.p) else 0.0
        r = box.r[idx] if idx < len(box.r) else 0.0
        ap50 = box.ap50[idx] if idx < len(box.ap50) else 0.0
        ap = box.ap[idx] if idx < len(box.ap) else 0.0
        print("%-14s %8.4f %10.4f %10.4f %8.4f" % (name, ap50, ap, p, r))
        rows.append([name, "%.4f" % ap50, "%.4f" % ap, "%.4f" % p, "%.4f" % r])
    rows.append(["整体", "%.4f" % box.map50, "%.4f" % box.map, "%.4f" % box.mp, "%.4f" % box.mr])

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    print("\n指标已保存：%s" % CSV_PATH)


if __name__ == "__main__":
    main()
