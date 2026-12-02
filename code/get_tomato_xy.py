from ultralytics import YOLO
import csv  # 引入处理表格的库
import os   # 用于按项目目录结构定位文件

# 目录约定：code/ 放脚本，data/ 放模型与图片，输出也写回 data/
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_DIR, 'data', 'models', 'model_hub_n.pt')
IMAGE_PATH = os.path.join(PROJECT_DIR, 'data', 'images', 'tomato_sample_1.jpg')
OUTPUT_PATH = os.path.join(PROJECT_DIR, 'data', 'tomato_coordinates.csv')

model = YOLO(MODEL_PATH)
results = model(IMAGE_PATH)

# 打开一个叫 tomato_coordinates.csv 的表格文件准备写入
with open(OUTPUT_PATH, mode='w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    # 写入表头
    writer.writerow(['目标编号', '类别ID', '置信度', '左上X', '左上Y', '右下X', '右下Y', '中心X', '中心Y'])

    for r in results:
        boxes = r.boxes
        print(f"共检测到 {len(boxes)} 个目标，已保存到表格。")
        
        for i, box in enumerate(boxes):
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            
            x_center = (xyxy[0] + xyxy[2]) / 2
            y_center = (xyxy[1] + xyxy[3]) / 2
            
            # 把数据写入表格的一行
            writer.writerow([i+1, class_id, round(confidence, 2), 
                             round(xyxy[0], 1), round(xyxy[1], 1), 
                             round(xyxy[2], 1), round(xyxy[3], 1), 
                             round(x_center, 1), round(y_center, 1)])

print("数据已成功保存到 %s 文件中！" % OUTPUT_PATH)