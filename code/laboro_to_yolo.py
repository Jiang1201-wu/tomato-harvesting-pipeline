# -*- coding: utf-8 -*-
"""
Laboro Tomato 数据集 -> YOLO 格式转换

输入：官方压缩包解压后的目录（内含 train/ 与 test/，每个子目录一张 annotations.json，
      COCO 格式，6 个类别：b_/l_ × fully_ripened / half_ripened / green）。
输出：data/laboro_yolo/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt      YOLO 归一化 bbox
        data.yaml                          3 类：Fully-ripe / Semi-ripe / Unripe

类别合并策略：b_（big）与 l_（little）只是果实大小，与采摘决策无关，
统一按成熟度合并为 3 类，与现有 model_hub_n.pt 的 0/1/2 保持一致。

图片用硬链接写入（同盘符秒级完成），不额外占用磁盘。

用法：
    python code/laboro_to_yolo.py --src data/laboro_raw --dst data/laboro_yolo
"""

import argparse
import hashlib
import json
import os
import shutil

# 键为 COCO 类别名中的关键字，值为合并后的 YOLO 类别号与名称
RIPENESS_KEYWORDS = [
    ("fully_ripened", 0, "Fully-ripe"),
    ("half_ripened", 1, "Semi-ripe"),
    ("green", 2, "Unripe"),
]
CLASS_NAMES = ["Fully-ripe", "Semi-ripe", "Unripe"]


def map_category(name):
    """把 b_fully_ripened / l_half_ripened / green 之类的名字映射到 0~2。"""
    low = name.lower()
    for key, idx, _ in RIPENESS_KEYWORDS:
        if key in low:
            return idx
    return None


def find_annotation_jsons(src):
    """递归找出所有 COCO 标注文件（文件名含 annotation 或位于 annotations 目录下）。"""
    found = []
    for root, _, files in os.walk(src):
        in_ann_dir = "annotation" in os.path.basename(root).lower()
        for f in files:
            if not f.lower().endswith(".json"):
                continue
            if "annot" in f.lower() or in_ann_dir:
                found.append(os.path.join(root, f))
    return sorted(found)


def convert_split(ann_path, dst_dir, split, val_ratio=0.1):
    """
    把一个 COCO 标注文件转成 YOLO txt。
    train 按文件名哈希划出 val（可复现），test 原样保留。
    返回 (train_n, val_n, skipped_n)。
    """
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 官方目录结构为 annotations/{train,test}.json + train/ + test/，
    # 因此图片目录通常在 json 同级的上一层的同名文件夹里。
    ann_dir = os.path.dirname(ann_path)
    root_dir = os.path.dirname(ann_dir)
    split_key = os.path.splitext(os.path.basename(ann_path))[0].lower()
    img_dirs = [os.path.join(root_dir, split_key), os.path.join(root_dir, "images", split_key), ann_dir]
    cat_id2yolo = {}
    for cat in data.get("categories", []):
        y = map_category(cat["name"])
        if y is not None:
            cat_id2yolo[cat["id"]] = y

    # image_id -> (file_name, width, height)
    images = {}
    for im in data.get("images", []):
        images[im["id"]] = (im["file_name"], im.get("width"), im.get("height"))

    # image_id -> [标注行]
    anns = {}
    for a in data.get("annotations", []):
        y = cat_id2yolo.get(a["category_id"])
        if y is None:
            continue
        anns.setdefault(a["image_id"], []).append((y, a["bbox"]))

    train_n = val_n = skipped = 0
    for img_id, (file_name, width, height) in images.items():
        src_img = None
        for d in img_dirs:
            cand = os.path.join(d, file_name)
            if os.path.exists(cand):
                src_img = cand
                break
        if src_img is None:
            skipped += 1
            continue
        if not width or not height:
            continue

        # 划分 train / val（按文件名哈希，稳定可复现）
        if split == "train":
            h = int(hashlib.md5(os.path.basename(file_name).encode()).hexdigest(), 16)
            sub = "val" if (h % 100) < val_ratio * 100 else "train"
        else:
            sub = split

        stem = os.path.splitext(os.path.basename(file_name))[0]
        dst_img = os.path.join(dst_dir, "images", sub, os.path.basename(file_name))
        dst_lbl = os.path.join(dst_dir, "labels", sub, stem + ".txt")
        os.makedirs(os.path.dirname(dst_img), exist_ok=True)
        os.makedirs(os.path.dirname(dst_lbl), exist_ok=True)

        # 硬链接优先，失败再复制
        if not os.path.exists(dst_img):
            try:
                os.link(src_img, dst_img)
            except OSError:
                shutil.copy2(src_img, dst_img)

        with open(dst_lbl, "w", encoding="utf-8") as f:
            for y, (x, yy, w, hh) in anns.get(img_id, []):
                if w <= 1 or hh <= 1:
                    continue
                cx = (x + w / 2.0) / width
                cy = (yy + hh / 2.0) / height
                nw = w / float(width)
                nh = hh / float(height)
                f.write("%d %.6f %.6f %.6f %.6f\n" % (y, cx, cy, nw, nh))

        if sub == "val":
            val_n += 1
        else:
            train_n += 1

    return train_n, val_n, skipped


def main():
    ap = argparse.ArgumentParser(description="Laboro Tomato -> YOLO 格式")
    ap.add_argument("--src", default=os.path.join("data", "laboro_raw"), help="解压后的数据集根目录")
    ap.add_argument("--dst", default=os.path.join("data", "laboro_yolo"), help="输出目录")
    args = ap.parse_args()

    # 自动定位真正的数据根目录（压缩包常多套一层同名目录）
    src = args.src
    if not find_annotation_jsons(src):
        for entry in os.listdir(src):
            sub = os.path.join(src, entry)
            if os.path.isdir(sub) and find_annotation_jsons(sub):
                src = sub
                break

    jsons = find_annotation_jsons(src)
    if not jsons:
        raise RuntimeError("在 %s 下没找到 COCO 标注 json" % args.src)
    print("找到 %d 个标注文件：" % len(jsons))
    for j in jsons:
        print("  " + j)

    if os.path.exists(args.dst):
        print("输出目录已存在，先清空：%s" % args.dst)
        shutil.rmtree(args.dst)
    os.makedirs(args.dst, exist_ok=True)

    totals = {}
    for j in jsons:
        stem = os.path.splitext(os.path.basename(j))[0].lower()
        split = "test" if "test" in stem else "train"
        tr, va, sk = convert_split(j, args.dst, split)
        totals[split] = totals.get(split, (0, 0, 0))
        totals[split] = (totals[split][0] + tr, totals[split][1] + va, totals[split][2] + sk)
        print("%-6s <- %s : train %d, val %d, 缺失图 %d" % (split, os.path.basename(j), tr, va, sk))

    # data.yaml
    yaml_path = os.path.join(args.dst, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("path: %s\n" % os.path.abspath(args.dst).replace("\\", "/"))
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("nc: %d\n" % len(CLASS_NAMES))
        f.write("names: %s\n" % json.dumps(CLASS_NAMES, ensure_ascii=False))

    print("\n输出目录：%s" % os.path.abspath(args.dst))
    for split, (tr, va, sk) in totals.items():
        print("  %-5s 训练 %d / 验证 %d / 缺失 %d" % (split, tr, va, sk))
    print("data.yaml 已写入：%s" % yaml_path)


if __name__ == "__main__":
    main()
