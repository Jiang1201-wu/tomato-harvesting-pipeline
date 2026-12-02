# -*- coding: utf-8 -*-
"""
YOLO 与 传统 CV（HSV + 几何规则）番茄检测对比实验 —— 合并测试集版

测试集：
    laboro : data/laboro_yolo/images/test（161 张，带 YOLO 标注 -> 可做真值评估）
    field  : data/images（9 张现场近景，无标注 -> 以 YOLO 结果为参照）

对比内容：
    1. 检测数量、平均单张耗时（YOLO / 传统 CV）；
    2. 有标注时，以人工标注为真值计算 Precision / Recall（IoU>=0.4）；
    3. 传统 CV 漏检原因分类（颜色失效 / 遮挡 / 几何过滤 / 反光）；
    4. 每张图输出左右并排对比图到 results/vision_comparison/；
    5. 汇总写入 results/vision_comparison_stats.csv。

用法（项目根目录）：
    python code/compare_yolo_vs_cv.py
    python code/compare_yolo_vs_cv.py --weights data/models/tomato_laboro_best.pt
"""

import argparse
import csv
import os
import shutil
import time

import cv2
import numpy as np
from ultralytics import YOLO

from traditional_cv_detector import TomatoCVDetector

# ------------------------------ 路径与参数 ------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR

OUT_DIR = os.path.join(PROJECT_DIR, "results", "vision_comparison")
CSV_PATH = os.path.join(PROJECT_DIR, "results", "vision_comparison_stats.csv")
DEFAULT_WEIGHTS = os.path.join(PROJECT_DIR, "data", "models", "tomato_laboro_best.pt")

TEST_SETS = [
    ("laboro", os.path.join(PROJECT_DIR, "data", "laboro_yolo", "images", "test"),
     os.path.join(PROJECT_DIR, "data", "laboro_yolo", "labels", "test")),
    ("field", os.path.join(PROJECT_DIR, "data", "images"), None),
]

CONF_THRES = 0.25
IMGSZ = 640
MATCH_IOU = 0.40          # 与真值/参照框判为"同一个目标"的 IoU 阈值（对 CV 略放宽）
MAX_DISPLAY_W = 1600      # 对比图缩放宽度，避免 3024x4032 原图导致图片过大

REASON_TEXT = {
    "green_unripe": "绿色未熟番茄（颜色分割失效）",
    "occlusion": "重叠遮挡番茄（连通域粘连，圆度特征被破坏）",
    "circularity": "轮廓形状被枝叶切割（圆度 < 0.6 被过滤）",
    "area": "红色区域过小（面积 < 500 px 被过滤）",
    "aspect": "长宽比越界（0.7~1.4 之外被过滤）",
    "color_miss": "红色像素未落入 HSV 阈值（强反光/过暗/半熟偏黄）",
}


# ------------------------------ 几何工具 ------------------------------
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def cv_box(d):
    return (d["x"], d["y"], d["x"] + d["w"], d["y"] + d["h"])


def match_one_to_one(pred_boxes, ref_boxes, thr=MATCH_IOU):
    """一对一贪心匹配，返回 (pred->ref 的字典, 被占用的 ref 下标集合)。"""
    cand = []
    for i, pb in enumerate(pred_boxes):
        for j, rb in enumerate(ref_boxes):
            ov = iou(pb, rb)
            if ov >= thr:
                cand.append((ov, i, j))
    cand.sort(key=lambda t: -t[0])
    pairs, used = {}, set()
    for _, i, j in cand:
        if i in pairs or j in used:
            continue
        pairs[i] = j
        used.add(j)
    return pairs, used


def load_yolo_labels(label_path, img_w, img_h):
    """读取 YOLO txt 真值 -> [{'box','cls'}]。"""
    out = []
    if not label_path or not os.path.exists(label_path):
        return None
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            c, cx, cy, w, h = int(float(p[0])), float(p[1]), float(p[2]), float(p[3]), float(p[4])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            out.append(dict(box=(x1, y1, x2, y2), cls=c))
    return out


def classify_miss(ref_dets, idx, rejected):
    """判断第 idx 个被传统 CV 漏掉的目标属于哪类原因（ref_dets 可为真值或 YOLO 结果）。"""
    box = ref_dets[idx]["box"]
    if ref_dets[idx]["cls"] == 2:            # 3 类映射下 2=Unripe（绿色）
        return "green_unripe"

    for j, other in enumerate(ref_dets):
        if j == idx:
            continue
        if iou(box, other["box"]) > 0.05:
            return "occlusion"

    best_reason, best_iou = None, 0.0
    for r in rejected:
        rb = (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"])
        ov = iou(box, rb)
        if ov > max(best_iou, 0.05):
            best_iou, best_reason = ov, r["reason"]
    return best_reason if best_reason else "color_miss"


# ------------------------------ 可视化 ------------------------------
def scale_dets(dets, s):
    """把检测框按缩放比 s 缩小，供低分辨率对比图使用。"""
    out = []
    for d in dets:
        nd = dict(d)
        if "box" in d:
            nd["box"] = tuple(v * s for v in d["box"])
        else:
            nd["x"], nd["y"] = d["x"] * s, d["y"] * s
            nd["w"], nd["h"] = d["w"] * s, d["h"] * s
        out.append(nd)
    return out


def annotate(image_bgr, yolo_dets, cv_dets, names):
    """左半：YOLO 框；右半：传统 CV 框。"""
    left = image_bgr.copy()
    colors = {0: (0, 0, 220), 1: (0, 140, 255), 2: (60, 180, 60)}
    for d in yolo_dets:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        color = colors.get(d["cls"], (0, 0, 220))
        cv2.rectangle(left, (x1, y1), (x2, y2), color, 2)
        label = "%s %.2f" % (names.get(d["cls"], str(d["cls"])), d["conf"])
        cv2.putText(left, label, (x1 + 2, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(left, "YOLO11n: %d" % len(yolo_dets), (8, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 220), 2, cv2.LINE_AA)

    right = image_bgr.copy()
    for d in cv_dets:
        cv2.rectangle(right, (int(d["x"]), int(d["y"])),
                      (int(d["x"] + d["w"]), int(d["y"] + d["h"])), (0, 200, 0), 3)
    cv2.putText(right, "Traditional CV: %d" % len(cv_dets), (8, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2, cv2.LINE_AA)
    return left, right


def save_pair(img, yolo_dets, cv_dets, names, out_path):
    h, w = img.shape[:2]
    s = min(1.0, MAX_DISPLAY_W / float(w))
    disp = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else img
    left, right = annotate(disp, scale_dets(yolo_dets, s), scale_dets(cv_dets, s), names)
    sep = np.full((left.shape[0], 6, 3), 255, dtype=np.uint8)
    pair = np.hstack([left, sep, right])
    band = np.full((30, pair.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(band, "YOLO11n (left)  vs  HSV + Geometry Rules (right)",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, np.vstack([band, pair]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])


# ------------------------------ 主流程 ------------------------------
def main():
    ap = argparse.ArgumentParser(description="YOLO vs 传统 CV 对比")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--limit", type=int, default=0, help="每个测试集最多处理多少张（0=全部）")
    args = ap.parse_args()

    weights = args.weights if os.path.exists(args.weights) else os.path.join(
        PROJECT_DIR, "data", "models", "model_hub_n.pt")
    print("使用权重：%s" % weights)

    model = YOLO(weights)
    names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
    detector = TomatoCVDetector()

    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)          # 每次重新生成，避免与旧结果混淆
    os.makedirs(OUT_DIR, exist_ok=True)

    model.predict(np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8), imgsz=IMGSZ,
                  conf=CONF_THRES, verbose=False)   # 预热

    rows, reason_total = [], {}
    agg = {}

    for set_name, img_dir, lbl_dir in TEST_SETS:
        if not os.path.isdir(img_dir):
            print("跳过不存在的测试集：%s" % img_dir)
            continue
        files = sorted(f for f in os.listdir(img_dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if args.limit:
            files = files[:args.limit]
        print("\n---- 测试集 %s：%d 张 ----" % (set_name, len(files)))

        st = agg.setdefault(set_name, dict(n=0, yolo=0, cv=0, yolo_hit=0, cv_hit=0,
                                           cv_miss=0, cv_fp=0, yolo_fp=0,
                                           ref=0, yolo_ms=0.0, cv_ms=0.0, gt_eval=0))

        for name in files:
            img = cv2.imread(os.path.join(img_dir, name))
            if img is None:
                continue
            h, w = img.shape[:2]

            t0 = time.perf_counter()
            res = model.predict(img, imgsz=IMGSZ, conf=CONF_THRES, verbose=False)[0]
            yolo_ms = (time.perf_counter() - t0) * 1000.0

            yolo_dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b, c, s in zip(res.boxes.xyxy.cpu().numpy(),
                                   res.boxes.cls.cpu().numpy().astype(int),
                                   res.boxes.conf.cpu().numpy()):
                    yolo_dets.append(dict(box=tuple(float(v) for v in b), cls=int(c), conf=float(s)))

            r = detector.detect(img)
            cv_dets = r["detections"]

            # 真值优先；无标注时以 YOLO 结果为参照
            gt = load_yolo_labels(
                os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt") if lbl_dir else None, w, h)
            ref_dets = gt if gt is not None else yolo_dets
            ref_boxes = [d["box"] for d in ref_dets]

            y_pairs, _ = match_one_to_one([d["box"] for d in yolo_dets], ref_boxes)
            c_pairs, used_ref = match_one_to_one([cv_box(d) for d in cv_dets], ref_boxes)

            cv_miss = len(ref_dets) - len(c_pairs)
            reasons = {}
            for i in range(len(ref_dets)):
                if i in used_ref:
                    continue
                rsn = classify_miss(ref_dets, i, r["rejected"])
                reasons[rsn] = reasons.get(rsn, 0) + 1
                reason_total[rsn] = reason_total.get(rsn, 0) + 1

            cv_fp = len(cv_dets) - len(c_pairs)
            yolo_fp = len(yolo_dets) - len(y_pairs)

            save_pair(img, yolo_dets, cv_dets, names,
                      os.path.join(OUT_DIR, "%s_%s_compare.jpg" % (set_name, os.path.splitext(name)[0])))

            rows.append([set_name, name, "GT" if gt is not None else "YOLO",
                         len(ref_dets), len(yolo_dets), len(cv_dets), len(y_pairs), len(c_pairs),
                         cv_miss, cv_fp, yolo_fp,
                         reasons.get("green_unripe", 0), reasons.get("occlusion", 0),
                         sum(reasons.get(k, 0) for k in ("circularity", "area", "aspect")),
                         reasons.get("color_miss", 0),
                         "%.2f" % yolo_ms, "%.2f" % r["elapsed_ms"]])

            st["n"] += 1
            st["ref"] += len(ref_dets)
            st["yolo"] += len(yolo_dets)
            st["cv"] += len(cv_dets)
            st["yolo_hit"] += len(y_pairs)
            st["cv_hit"] += len(c_pairs)
            st["cv_miss"] += cv_miss
            st["cv_fp"] += cv_fp
            st["yolo_fp"] += yolo_fp
            st["yolo_ms"] += yolo_ms
            st["cv_ms"] += r["elapsed_ms"]
            if gt is not None:
                st["gt_eval"] += 1

    # ---------- CSV ----------
    header = ["测试集", "图片", "真值来源", "参考目标数", "YOLO检出数", "CV检出数",
              "YOLO命中", "CV命中", "CV漏检", "CV误检", "YOLO误检",
              "绿色未熟漏检", "遮挡漏检", "几何过滤漏检", "颜色未命中漏检",
              "YOLO耗时_ms", "CV耗时_ms"]
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
        for set_name, st in agg.items():
            writer.writerow([set_name + " 合计", "", "", st["ref"], st["yolo"], st["cv"],
                             st["yolo_hit"], st["cv_hit"], st["cv_miss"], st["cv_fp"], st["yolo_fp"],
                             "", "", "", "",
                             "%.2f" % (st["yolo_ms"] / max(st["n"], 1)),
                             "%.2f" % (st["cv_ms"] / max(st["n"], 1))])

    # ---------- 终端汇总 ----------
    print("\n==================== 汇总 ====================")
    print("%-8s %6s %6s %6s %8s %8s %10s %10s" %
          ("测试集", "张数", "参考", "CV检出", "YOLO-P", "YOLO-R", "CV-P", "CV-R"))
    for set_name, st in agg.items():
        yp = st["yolo_hit"] / st["yolo"] if st["yolo"] else 0
        yr = st["yolo_hit"] / st["ref"] if st["ref"] else 0
        cp = st["cv_hit"] / st["cv"] if st["cv"] else 0
        cr = st["cv_hit"] / st["ref"] if st["ref"] else 0
        print("%-8s %6d %6d %6d %8.3f %8.3f %10.3f %10.3f" %
              (set_name, st["n"], st["ref"], st["cv"], yp, yr, cp, cr))

    tot = dict(n=0, ref=0, yolo=0, cv=0, cv_hit=0, yolo_hit=0, cv_miss=0,
               cv_fp=0, yolo_ms=0.0, cv_ms=0.0)
    for st in agg.values():
        for k in tot:
            tot[k] += st[k]
    print("\n合计：%d 张，参考目标 %d 个" % (tot["n"], tot["ref"]))
    print("YOLO 检出 %d（命中 %d）  平均耗时 %.1f ms/张" %
          (tot["yolo"], tot["yolo_hit"], tot["yolo_ms"] / max(tot["n"], 1)))
    print("传统 CV 检出 %d（命中 %d）平均耗时 %.1f ms/张" %
          (tot["cv"], tot["cv_hit"], tot["cv_ms"] / max(tot["n"], 1)))
    print("传统 CV 召回率：%.1f %%  精确率：%.1f %%" %
          (tot["cv_hit"] / max(tot["ref"], 1) * 100,
           tot["cv_hit"] / max(tot["cv"], 1) * 100 if tot["cv"] else 0))

    print("\n---------------- 传统 CV 漏检原因分类（%d 个） ----------------" %
          sum(reason_total.values()))
    for rsn, cnt in sorted(reason_total.items(), key=lambda kv: -kv[1]):
        print("  %-46s : %d 个" % (REASON_TEXT.get(rsn, rsn), cnt))

    if reason_total.get("green_unripe"):
        print("\n统计发现传统 CV 漏检了 %d 个绿色未熟番茄（颜色分割失效），"
              % reason_total["green_unripe"])
    if reason_total.get("occlusion"):
        print("漏检了 %d 个重叠遮挡番茄（圆度特征被破坏），" % reason_total["occlusion"])
    geom = sum(reason_total.get(k, 0) for k in ("circularity", "area", "aspect"))
    if geom:
        print("另有 %d 个成熟番茄因形状/面积被几何规则过滤。" % geom)

    print("\n对比图：%s" % OUT_DIR)
    print("统计数据：%s" % CSV_PATH)


if __name__ == "__main__":
    main()
