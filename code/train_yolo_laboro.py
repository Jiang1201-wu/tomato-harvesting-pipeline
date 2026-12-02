# -*- coding: utf-8 -*-
"""
在 Laboro Tomato（已转为 YOLO 格式）上训练/微调 YOLO11n

- 预训练权重：data/models/yolo11n.pt（本地已有，避免联网下载）
- 数据配置：data/laboro_yolo/data.yaml（3 类成熟度）
- 本机无 GPU，使用 CPU 训练；24 逻辑核 / 32 GB 内存
- 训练产物：results/yolo_train/laboro_yolo11n/（含 best.pt、混淆矩阵、PR 曲线等）
- 训练结束后自动把 best.pt 复制为 data/models/tomato_laboro_best.pt，供后续评估与对比使用

用法：
    python code/train_yolo_laboro.py [--epochs 40] [--imgsz 640] [--batch 16]
"""

import argparse
import os
import shutil

from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR

WEIGHTS = os.path.join(PROJECT_DIR, "data", "models", "yolo11n.pt")
DATA_YAML = os.path.join(PROJECT_DIR, "data", "laboro_yolo", "data.yaml")
RUN_DIR = os.path.join(PROJECT_DIR, "results", "yolo_train")
BEST_OUT = os.path.join(PROJECT_DIR, "data", "models", "tomato_laboro_best.pt")


def main():
    ap = argparse.ArgumentParser(description="Laboro Tomato 上训练 YOLO11n")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="laboro_yolo11n")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-copy", action="store_true",
                    help="不覆盖 data/models/tomato_laboro_best.pt（多 seed 实验用）")
    ap.add_argument("--resume", action="store_true",
                    help="从上次中断的 last.pt 继续训练（其余参数沿用 checkpoint 中的记录）")
    args = ap.parse_args()

    last_pt = os.path.join(RUN_DIR, args.name, "weights", "last.pt")
    if args.resume:
        if not os.path.exists(last_pt):
            raise FileNotFoundError("没有可续训的 checkpoint：%s" % last_pt)
        print("断点续训：%s" % last_pt)
        YOLO(last_pt).train(resume=True)
        best = os.path.join(RUN_DIR, args.name, "weights", "best.pt")
        if os.path.exists(best):
            os.makedirs(os.path.dirname(BEST_OUT), exist_ok=True)
            shutil.copy2(best, BEST_OUT)
            print("best.pt 已复制到：%s" % BEST_OUT)
        return

    for p in (WEIGHTS, DATA_YAML):
        if not os.path.exists(p):
            raise FileNotFoundError("缺少文件：%s" % p)

    print("预训练权重：%s" % WEIGHTS)
    print("数据配置  ：%s" % DATA_YAML)
    print("输出目录  ：%s" % os.path.join(RUN_DIR, args.name))
    print("参数      ：epochs=%d imgsz=%d batch=%d seed=%d device=cpu" %
          (args.epochs, args.imgsz, args.batch, args.seed))

    model = YOLO(WEIGHTS)
    results = model.train(
        data=DATA_YAML,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device="cpu",
        project=RUN_DIR,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",      # 让 ultralytics 自动选择 SGD/AdamW 与学习率
        patience=12,           # 连续 12 轮 mAP 不升则早停
        cache=False,           # 原图 3024x4032，缓存到内存会吃满 32 GB
        plots=True,            # 输出混淆矩阵、PR 曲线等论文可用图
        seed=args.seed,
        verbose=True,
    )

    best = os.path.join(RUN_DIR, args.name, "weights", "best.pt")
    if os.path.exists(best) and not args.no_copy:
        os.makedirs(os.path.dirname(BEST_OUT), exist_ok=True)
        shutil.copy2(best, BEST_OUT)
        print("\nbest.pt 已复制到：%s" % BEST_OUT)
    elif not os.path.exists(best):
        print("\n未找到 best.pt（训练可能提前终止），请检查 %s" % os.path.join(RUN_DIR, args.name))

    # 训练结束时打印关键指标
    try:
        metrics = results.results_dict
        print("\n最终指标：")
        print("  mAP50     = %.4f" % metrics.get("metrics/mAP50(B)", 0))
        print("  mAP50-95  = %.4f" % metrics.get("metrics/mAP50-95(B)", 0))
        print("  Precision = %.4f" % metrics.get("metrics/precision(B)", 0))
        print("  Recall    = %.4f" % metrics.get("metrics/recall(B)", 0))
    except Exception as e:
        print("指标读取失败：%s" % e)


if __name__ == "__main__":
    main()
