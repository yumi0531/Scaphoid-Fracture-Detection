import numpy as np
from ultralytics import YOLO
import cv2
import os
from calculate_iou import calculate_iou


def detection(img_file_name, fracture_folder, gt_annotation):
    
    # Load a model
    # model = YOLO("yolo11s-obb.pt")  # load an official model
    # model = YOLO("runs/obb/train9/weights/best.pt")  # load a custom model
    model = YOLO("runs/obb/train17/weights/best.pt")  # load a custom model
    
    img_path = os.path.join(fracture_folder, img_file_name)
    image = cv2.imread(img_path)
 
 
    if image is None:
        print("無法讀取圖片，請檢查檔案格式或路徑。")
    
    output_image_filepath = "scaphoid_fracture_detection/ip_homework_demo/fracture_detection/output_image"
    

    # 指定推理來源（圖像、影片或資料夾）
    results = model.predict(
        source=img_path,  # 圖像或影片路徑
        conf=0.5,                 # 設定置信度閾值
        device='cuda:0'           # 使用 GPU (若無 GPU，設置 'cpu')
    )
    obb = results[0].obb

    # print(obb.xyxyxyxy)
    # print(obb.conf)
    # print(obb.cls)




    if obb is not None and len(obb.xyxyxyxy) > 0:
        # 找到置信度最高的邊界框 (OBB)
        highest_conf_index = obb.conf.argmax()  # 找到置信度最高的索引
        
        # 提取最高置信度的 OBB 邊界框
        highest_conf_box = obb.xyxyxyxy[highest_conf_index]  # 取得 OBB 四點座標
        conf = float(obb.conf[highest_conf_index])  # 取得置信度
        print("-"*100)
        print("Fracture Confidence:", conf)
        

        
        # 將座標轉換為整數
        points = highest_conf_box.cpu().numpy().astype(int)
        
        # draw the predict OBB
        cv2.polylines(image, [points], isClosed=True, color=(0, 0, 255), thickness=3)
        label = f'Fracture {conf:.2f}'
        cv2.putText(image, label, (points[0][0], points[0][1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), thickness=2)
        print("Predict：Fracture")

    else:
        print("Predict：No fracture")  

    
    
    # draw the GT bbox
    if gt_annotation[0]["bbox"] is not None:
        gt_bbox = gt_annotation[0]["bbox"]  # 四點座標
        # print("GT BBox:", gt_bbox)
        
        # 將 GT 邊界框座標轉換為 NumPy 格式
        gt_points = np.array(gt_bbox, dtype=np.int32)
        
        # 繪製 GT 邊界框（綠色多邊形）
        cv2.polylines(image, [gt_points], isClosed=True, color=(0, 255, 0), thickness=3)
        
        # 標註 "Ground Truth"
        label = "GT Fracture"
        cv2.putText(image, label, (gt_points[0][0], gt_points[0][1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), thickness=2)
        print("GT：Fracture")
    else:
        # 如果沒有 GT 註解，顯示訊息
        cv2.putText(image, "No fracture (GT)", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), thickness=2)
        print("GT：No fracture")

    
    # Save the output image
    base_name = os.path.splitext(img_file_name)[0]
    output_file_name = f"{base_name}_frac_output.jpg"
    output_image_save_path = os.path.join(output_image_filepath, output_file_name)
    cv2.imwrite(output_image_save_path, image)



    # Calculate IOU
    if obb is not None and len(obb.xyxyxyxy) > 0 and gt_annotation[0]["bbox"] is not None:
        highest_conf_index = obb.conf.argmax()
        pred_points = obb.xyxyxyxy[highest_conf_index].cpu().numpy().astype(np.int32)
        iou = calculate_iou(pred_points, gt_points)
        
        print(f"IoU: {iou:.2f}")
    else:
        iou = 0.0
        print("無法計算 IoU，因為沒有偵測到 OBB。")
        
        
    
        

    
    # 計算 Accuracy, Precision, Recall
    metrics = calculate_metrics(obb, gt_annotation)
    
    print("Metrics:")
    print(f"Accuracy: {metrics['Accuracy']:.2f}")
    print(f"Precision: {metrics['Precision']:.2f}")
    print(f"Recall: {metrics['Recall']:.2f}")
    print("-"*100)
    


    
    return output_image_save_path, iou, metrics


# img_file_name = "09765339-AP0.jpg"
# gt = [{"name": "Fracture", "bbox": [[77.08757019042969, 63.200035095214844], [142.91357421875, 71.65718078613281], [138.91244506835938, 102.79996490478516], [73.08643341064453, 94.34281921386719]]}]
# bbox = gt[0]["bbox"]
# frac_folder = "scaphoid_fracture_detection/ip_homework_demo/fracture_detection/extract_img"

# output_image_save_path, IOU = detection(img_file_name, frac_folder, bbox)


def calculate_metrics(obb, gt_annotation):
    TP = 0
    FP = 0
    FN = 0
    TN = 0
    
    # Ground Truth bbox
    gt_bbox = np.array(gt_annotation[0]["bbox"], dtype=np.int32) if gt_annotation[0]["bbox"] is not None else None
    
    if obb is not None and len(obb.xyxyxyxy) > 0:
        for i in range(len(obb.xyxyxyxy)):
            print(f"obb 數：{len(obb.xyxyxyxy)}")
            pred_points = obb.xyxyxyxy[i].cpu().numpy().astype(np.int32)
            iou = calculate_iou(pred_points, gt_bbox) if gt_bbox is not None else 0.0
            
            if iou > 0.5:
                TP += 1  # IoU > 0.5 視為 True Positive
            else:
                FP += 1  # IoU <= 0.5 視為 False Positive
    
    if gt_bbox is not None and (obb is None or len(obb.xyxyxyxy) == 0):
        FN += 1  # Ground Truth 存在但未被偵測到
    
    # 物件偵測中通常 TN 很少被計算
    TN = 0  
    
    Accuracy = (TP + TN) / (TP + FP + FN + TN) if (TP + FP + FN + TN) > 0 else 0
    Precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    Recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    
    metrics = {
        "Accuracy": Accuracy,
        "Precision": Precision,
        "Recall": Recall,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN
    }
    print("-" * 100)
    print(f"Metrics: {metrics}")
    print("-" * 100)
    return metrics