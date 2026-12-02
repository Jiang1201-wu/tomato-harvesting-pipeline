# -*- coding: utf-8 -*-
"""
传统计算机视觉番茄检测器（HSV 颜色分割 + 几何特征过滤）

来源与升级说明：
    基础逻辑来自开源项目 HSV_tomatoes_selection-main（codes/HSV_segmentation.py）：
    先把 BGR 转 HSV，再用 inRange 提取成熟番茄的红色区域。
    本项目在其基础上做两点升级：
        1) 补全 OpenCV 中红色的环绕区间（Hue 0~10 与 170~180），
           否则偏紫红的成熟番茄会整片漏掉；
        2) 对 findContours 得到的每个轮廓施加几何约束：
              面积 > 500 px
              圆度 = 4*pi*area / perimeter^2 > 0.6
              长宽比 = w/h 属于 [0.7, 1.4]
           三者同时满足才判为番茄。

被剔除的轮廓会记录原因（area / circularity / aspect），
供对比实验统计"传统 CV 为什么漏检"。
"""

import math
import os
import time

import cv2
import numpy as np

# ------------------------- 颜色阈值（沿用原项目，补齐红色环绕区间） -------------------------
LOWER_BOUND_1 = np.array([0, 100, 100], dtype=np.uint8)
UPPER_BOUND_1 = np.array([10, 255, 255], dtype=np.uint8)
LOWER_BOUND_2 = np.array([170, 100, 100], dtype=np.uint8)   # 升级：红色在 HSV 中跨越 0 点
UPPER_BOUND_2 = np.array([180, 255, 255], dtype=np.uint8)

# ------------------------- 几何特征阈值 -------------------------
MIN_AREA = 500.0
MIN_CIRCULARITY = 0.6
MIN_ASPECT = 0.7
MAX_ASPECT = 1.4
MIN_AREA_NOISE = 50.0        # 小于此面积的轮廓视为噪点，不参与统计

# 形态学核：先开运算去椒盐噪点，再闭运算填补番茄内部反光造成的空洞
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class TomatoCVDetector(object):
    """传统 CV 番茄检测器，接口与 YOLO 推理保持一致（传入 BGR 图，返回检测列表）。"""

    def __init__(self, min_area=MIN_AREA, min_circularity=MIN_CIRCULARITY,
                 min_aspect=MIN_ASPECT, max_aspect=MAX_ASPECT,
                 h_lo1=0, h_hi1=10, h_lo2=170, h_hi2=180,
                 s_min=100, v_min=100, kernel_size=5):
        self.min_area = min_area
        self.min_circularity = min_circularity
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.h_lo1 = h_lo1
        self.h_hi1 = h_hi1
        self.h_lo2 = h_lo2
        self.h_hi2 = h_hi2
        self.s_min = s_min
        self.v_min = v_min
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                (kernel_size, kernel_size))

    # ------------------------------------------------------------------
    def build_mask(self, image_bgr):
        """HSV 阈值分割，得到成熟番茄的二值掩膜。"""
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        lower1 = np.array([self.h_lo1, self.s_min, self.v_min], dtype=np.uint8)
        upper1 = np.array([self.h_hi1, 255, 255], dtype=np.uint8)
        lower2 = np.array([self.h_lo2, self.s_min, self.v_min], dtype=np.uint8)
        upper2 = np.array([self.h_hi2, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower1, upper1)
        mask |= cv2.inRange(hsv, lower2, upper2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        return mask

    # ------------------------------------------------------------------
    def detect(self, image_bgr):
        """
        返回 dict：
            count        : 通过全部几何约束的番茄数量
            detections   : [{'x','y','w','h','area','circularity','aspect'}, ...]
            rejected     : [{'x','y','w','h','reason'}, ...] 被几何条件剔除的候选
            elapsed_ms   : 本张图的处理耗时
        """
        t0 = time.perf_counter()
        mask = self.build_mask(image_bgr)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections, rejected = [], []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA_NOISE:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4.0 * math.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0
            aspect = float(w) / float(h) if h > 0 else 0.0

            # ---- 三条件同时满足才算番茄 ----
            if area <= self.min_area:
                rejected.append(dict(x=x, y=y, w=w, h=h, area=area, reason="area"))
            elif circularity <= self.min_circularity:
                rejected.append(dict(x=x, y=y, w=w, h=h, area=area, reason="circularity"))
            elif not (self.min_aspect <= aspect <= self.max_aspect):
                rejected.append(dict(x=x, y=y, w=w, h=h, area=area, reason="aspect"))
            else:
                detections.append(dict(x=x, y=y, w=w, h=h, area=area,
                                       circularity=circularity, aspect=aspect))

        # 大目标排前面，便于阅读
        detections.sort(key=lambda d: d["area"], reverse=True)
        return dict(count=len(detections), detections=detections,
                    rejected=rejected, mask=mask,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------
    def draw(self, image_bgr, detections, thickness=2):
        """把检测结果画到图上（供可视化与并排对比使用）。"""
        vis = image_bgr.copy()
        for d in detections:
            cv2.rectangle(vis, (d["x"], d["y"]),
                          (d["x"] + d["w"], d["y"] + d["h"]), (0, 200, 0), thickness)
            label = "%.1f" % d["circularity"]
            cv2.putText(vis, label, (d["x"] + 2, max(d["y"] - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
        cv2.putText(vis, "Traditional CV: %d" % len(detections), (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2, cv2.LINE_AA)
        return vis


# ------------------------- 独立运行时的自检 -------------------------
def _self_test():
    """直接运行本文件时，对 data/images 下所有图片做一次统计，方便快速验证阈值。"""
    here = os.path.dirname(os.path.abspath(__file__))
    project = os.path.dirname(here) if os.path.basename(here) == "code" else here
    img_dir = os.path.join(project, "data", "images")

    detector = TomatoCVDetector()
    files = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print("共 %d 张测试图：%s\n" % (len(files), img_dir))
    total = 0
    for name in files:
        img = cv2.imread(os.path.join(img_dir, name))
        r = detector.detect(img)
        reasons = {}
        for item in r["rejected"]:
            reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
        total += r["count"]
        print("%-26s 检出 %2d 个，剔除 %2d 个（%s），耗时 %.1f ms"
              % (name, r["count"], len(r["rejected"]), reasons or "无", r["elapsed_ms"]))
    print("\n合计检出：%d 个" % total)


if __name__ == "__main__":
    _self_test()
