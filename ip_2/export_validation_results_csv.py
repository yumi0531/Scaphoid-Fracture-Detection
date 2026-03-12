from ultralytics import YOLO
import pandas as pd

# 載入 YOLOv11s 模型
model = YOLO('runs/obb/train9/weights/best.pt')

# 驗證
model.val(data='scaphoid_fracture_detection/ip_2/dataset.yaml')
