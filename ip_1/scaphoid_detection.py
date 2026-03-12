import os
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
from torchvision.io import read_image
from torchvision import tv_tensors,transforms
from torchvision.transforms.functional import to_pil_image

from ip_1.model import get_model_instance_segmentation
from PIL import Image

import torch

from calculate_iou import calculate_iou



def detection(img_file_name, img_path, gt_annotation):


    gt_bbox = gt_annotation[0]["bbox"]
    gt_bbox = torch.tensor(gt_bbox)
    # gt_label = gt_annotation["name"]
    
    
    # img_path = "/home/yumi/image_processing/scaphoid_fracture_detection/custom_dataset/scaphoid_detection/images"
    # img_restored_path = "scaphoid_fracture_detection/dataset_after_ip_1"
    
    output_image_filepath = "scaphoid_fracture_detection/ip_homework_demo/scaphoid_detection/output_image"

    
    image = Image.open(img_path).convert("L")


    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    eval_transform = transforms.ToTensor()

    checkpoint = torch.load('scaphoid_fracture_detection/ip_1/state_dict/best_RCNNmodel.pth')

    model = get_model_instance_segmentation(2)
    model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()


    with torch.no_grad():
        x = eval_transform(image)
        # convert RGBA -> RGB and move to device
        x = x[:3, ...].to(device)
        predictions = model([x, ])
        pred = predictions[0]
        image = x


    # image = image_copy
    # image = (255.0 * (image - image.min()) / (image.max() - image.min())).to(torch.uint8)
    image = (255.0 * image).to(torch.uint8)

    # image = image[:3, ...]
    # pred_labels = [f"pedestrian: {score:.3f}" for label, score in zip(pred["labels"], pred["scores"])]
    
    
    # confidence score
    pred_scores = pred["scores"] 
    i = torch.argmax(pred_scores, dim=0)
    # print(pred_scores)
    # print(i)
    pred_boxes = pred["boxes"].long()
    # print(pred_boxes)
    # exit(0)

    # print(pred_boxes[i])
    # print(pred_scores[i])
    
    
    # predict bbox
    output_image = draw_bounding_boxes(image, pred_boxes[i].unsqueeze(0), [f"Score {pred_scores[i]:.3f}"], colors="red",width=10, font_size=15,font="/usr/share/fonts/truetype/ubuntu/UbuntuMono-BI.ttf")
    
    # GT bbox
    output_image = draw_bounding_boxes(output_image, gt_bbox.unsqueeze(0), colors="green",width=10)
    
    
    # calculate IOU
    # print(pred_boxes[i].cpu().numpy())
    # print(gt_bbox.cpu().numpy())
    # exit(0)
    
    # 將預測框轉換為四點格式
    pred_box_points = convert_bbox_to_points(pred_boxes[i].cpu().numpy())
    gt_box_points = convert_bbox_to_points(gt_bbox.cpu().numpy())

    # 計算 IoU
    # print("-"*100)
    # print("Predicted Box Points:", pred_box_points)
    # print("Ground Truth Box Points:", gt_box_points)
    # print("-"*100)
    # exit(0)
    
    iou = calculate_iou(pred_box_points, gt_box_points)

    # save output image
    base_name = os.path.splitext(img_file_name)[0]
    output_file_name = f"{base_name}_scap_output.jpg"
    output_image_save_path = os.path.join(output_image_filepath, output_file_name)
    
    
    # masks = (pred["masks"] > 0.7).squeeze(1)
    # output_image = draw_segmentation_masks(output_image, masks, alpha=0.5, colors="blue")


    plt.figure(figsize=(12, 12))

    plt.imsave(output_image_save_path, output_image.permute(1, 2, 0).cpu().numpy())
    
    print("-"*100)
    print(f"輸出圖片已保存至: {output_image_save_path}")
    
   
    
    # 計算 Accuracy, Precision, Recall
    metrics = calculate_metrics(pred_boxes, pred_scores, gt_bbox)
    
    print("Metrics:")
    print(f"Accuracy: {metrics['Accuracy']:.2f}")
    print(f"Precision: {metrics['Precision']:.2f}")
    print(f"Recall: {metrics['Recall']:.2f}")
    print("-"*100)

    return output_image_save_path, iou, metrics



def convert_bbox_to_points(bbox):
    """
    將 (x1, y1, x2, y2) 格式的邊界框轉換為四點格式。
    :param bbox: 包含 (x1, y1, x2, y2) 的邊界框
    :return: 四個角點的座標列表 [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    """
    x1, y1, x2, y2 = bbox
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def calculate_metrics(pred_boxes, pred_scores, gt_bbox):
    TP = 0
    FP = 0
    FN = 0
    TN = 0
    
    if len(pred_boxes) > 0:
        for i in range(len(pred_boxes)):
            pred_box_points = convert_bbox_to_points(pred_boxes[i].cpu().numpy())
            gt_box_points = convert_bbox_to_points(gt_bbox.cpu().numpy())
            iou = calculate_iou(pred_box_points, gt_box_points) if gt_bbox is not None else 0.0
            
            if iou > 0.5:
                TP += 1  # IoU > 0.5 視為 True Positive
            else:
                FP += 1  # IoU <= 0.5 視為 False Positive
    
    if gt_bbox is not None and len(pred_boxes) == 0:
        FN += 1  # Ground Truth 存在但未被偵測到
    
    # 物件偵測中 TN 很少被計算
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