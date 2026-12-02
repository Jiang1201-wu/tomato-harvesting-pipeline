# -*- coding: utf-8 -*-
"""
重跑一次 Laboro 测试集验证，导出真实 PR 曲线数组（供出版级重绘使用）

口径与 evaluate_yolo_laboro.py 完全一致：
    data/laboro_yolo/data.yaml，split=test，imgsz=640，batch=8，
    conf=0.001（mAP 计算用低阈值），IoU 阈值沿用 ultralytics 默认的 0.5:0.95 十档。

输出（新文件，不覆盖任何已有结果）：
    results/pr_arrays.npz    px(1000,)、各类 precision(nc,1000)、all-classes 均值(1000,)、AP50(nc,)
    results/pr_arrays.csv    便于人工核对的明细分表
    results/yolo_eval/pr_reeval/  本次验证的原始输出（plots=False，只留日志）

运行：python code/export_pr_arrays.py
"""

import csv
import os

import numpy as np
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR

WEIGHTS = os.path.join(PROJECT_DIR, "data", "models", "tomato_laboro_best.pt")
DATA_YAML = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "data.yaml")
OUT_DIR = os.path.join(PROJECT_DIR, "results", "yolo_eval")
OUT_NPZ = os.path.join(PROJECT_DIR, "results", "pr_arrays.npz")
OUT_CSV = os.path.join(PROJECT_DIR, "results", "pr_arrays.csv")
METRICS_CSV = os.path.join(PROJECT_DIR, "results", "laboro_eval_metrics.csv")


def load_reference_ap():
    ref = {}
    if not os.path.exists(METRICS_CSV):
        return ref
    with open(METRICS_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ref[row["类别"]] = float(row["AP50"])
    return ref


def main():
    if not os.path.exists(WEIGHTS):
        raise FileNotFoundError("找不到权重：%s" % WEIGHTS)

    model = YOLO(WEIGHTS)
    metrics = model.val(data=DATA_YAML, split="test", imgsz=640, batch=8, conf=0.001,
                        device="cpu", project=OUT_DIR, name="pr_reeval",
                        exist_ok=True, plots=False, verbose=False)
    box = metrics.box

    px = np.asarray(box.px, dtype=float)                 # (1000,) recall 采样点
    prec = np.asarray(box.prec_values, dtype=float)      # (nc, 1000) 每个 recall 点的 precision
    ap50 = np.asarray(box.all_ap, dtype=float)[:, 0]     # 每类 AP@0.5
    class_idx = [int(i) for i in box.ap_class_index]
    names = metrics.names
    class_names = [(names[i] if isinstance(names, dict) else names[i]) for i in class_idx]

    all_classes = prec.mean(axis=0)
    map50 = float(ap50.mean())

    print("\n============ PR 数组导出 ============")
    print("类别顺序：%s" % ", ".join(class_names))
    print("AP@0.5    ：%s" % ", ".join("%.4f" % v for v in ap50))
    print("mAP@0.5   ：%.4f" % map50)

    # 与论文现有指标表逐项核对
    ref = load_reference_ap()
    print("\n与 laboro_eval_metrics.csv 对照：")
    ok = True
    for name, v in zip(class_names, ap50):
        r = ref.get(name)
        diff = None if r is None else v - r
        if diff is not None and abs(diff) > 5e-4:
            ok = False
        print("  %-12s 重跑 %.4f | 原表 %s | 差 %s"
              % (name, v, "%.4f" % r if r is not None else "缺失",
                 "%+.4f" % diff if diff is not None else "-"))
    if "整体" in ref:
        d = map50 - ref["整体"]
        ok = ok and abs(d) <= 5e-4
        print("  %-12s 重跑 %.4f | 原表 %.4f | 差 %+.4f" % ("整体(mAP50)", map50, ref["整体"], d))
    print("结论：%s" % ("AP 完全对齐" if ok else "AP 存在偏差，需要说明口径"))

    np.savez(OUT_NPZ, px=px, precision=prec, all_classes=all_classes,
             ap50=ap50, class_names=np.array(class_names),
             map50=np.array([map50]))
    print("\n数组已保存：%s" % OUT_NPZ)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Recall"] + class_names + ["all classes"])
        for i in range(px.size):
            w.writerow(["%.4f" % px[i]] + ["%.6f" % prec[c, i] for c in range(prec.shape[0])]
                       + ["%.6f" % all_classes[i]])
    print("明细已保存：%s" % OUT_CSV)


if __name__ == "__main__":
    main()
