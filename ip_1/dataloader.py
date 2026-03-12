import os
import json
import torch
from torch.utils.data import Dataset, DataLoader

from torchvision.transforms.v2 import functional as F
from PIL import Image
import numpy as np
from torchvision import tv_tensors,transforms



# 加載圖片與標註數據並進行分割
def LoadImageData(image_path, annotation_path):
    """
    Args:
    - image_path: 圖片文件夾路徑
    - annotation_path: 標註文件夾路徑

    return:
    - train_data: [(image_file, annotation_file), ...]
    - val_data: [(image_file, annotation_file), ...]
    """
    image_files = sorted(os.listdir(image_path))  # 獲取所有圖片文件名
    annotation_files = sorted(os.listdir(annotation_path))  # 獲取所有標註文件名

    # 確保圖片與標註文件名稱的基礎部分匹配
    paired_data = []
    for img_file in image_files:
        base_name = os.path.splitext(img_file)[0]  # 提取文件名
        annotation_file = f"{base_name}.json"  # 對應的標註文件名
        if annotation_file in annotation_files:
            paired_data.append((os.path.join(image_path, img_file),
                                os.path.join(annotation_path, annotation_file)))


    split_index = int(0.8 * len(paired_data))  # 80% train
    train_data = paired_data[:split_index]
    val_data = paired_data[split_index:]

    return train_data, val_data



# Dataset
class XRayDataset(Dataset):

    def __init__(self, data_paths_list,transforms=None):

        self.data_paths_list = data_paths_list
        self.transforms = transforms


    def __len__(self):
        """'return the size of dataset"""
        return len(self.data_paths_list)



    def __getitem__(self, idx):
        """
        根據 index return 一個 data 樣本

        Args:
        - index: dataset index

        返回:
        - img: 圖片 (處理後的張量格式)
        - target: 包含 `boxes` 和 `labels` 的字典
        """

        img_path = self.data_paths_list[idx][0]
        annotation_path = self.data_paths_list[idx][1]
        
        # print("------",{img_path})
        

        # Image (grayLevel)
        img = Image.open(img_path).convert("L")
        
        # (width, height) = img.size()
        # print(img.size)

        # annotation
        with open(annotation_path, 'r') as f:
            annotations = json.load(f) # [{'name': 'Scaphoid', 'bbox': [751, 794, 873, 945]}]
        
        # there is only one class
        labels = torch.ones((1,), dtype=torch.int64)

        boxes = annotations[0]['bbox']
        boxes = list(map(int, boxes))
        boxes = torch.tensor([boxes], dtype=torch.float64)

    

        # print(boxes.shape)
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        # suppose all instances are not crowd
        iscrowd = torch.zeros((1,), dtype=torch.int64)

        target = {}
        target["boxes"] = tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=F.get_size(img))
        target["labels"] = labels
        target["image_id"] = idx
        target["area"] = area
        target["iscrowd"] = iscrowd
    
       
        if self.transforms is not None:
            img = self.transforms(img)
            # target = target
  
        return img, target


# def get_transform(train):
#     transforms = []
#     if train:
#         transforms.append(T.RandomHorizontalFlip(0.5))
#     transforms.append(T.ToDtype(torch.float, scale=True))
#     transforms.append(T.ToPureTensor())
#     return T.Compose(transforms)



if __name__ == '__main__':
    # file path
    scaphoid_images_path = "scaphoid_fracture_detection/custom_dataset/scaphoid_detection/images"
    scaphoid_annotations_path = "scaphoid_fracture_detection/custom_dataset/scaphoid_detection/annotations/"
    fracture_annotations_path = "./custom_dataset/scaphoid_detection/annotations/"


    train_data, val_data = LoadImageData(scaphoid_images_path,scaphoid_annotations_path)

    train_dataset = XRayDataset(train_data,transforms=transforms.Compose([transforms.ToTensor(),transforms.Resize([1200,500])]))
    
    train_dataloader = DataLoader(train_dataset, batch_size = 4, shuffle = True)

    xray_iter = iter(train_dataloader)
    xx, xxx = next(xray_iter)
    print(xx.shape)
    print(xxx['boxes'].shape)
    print(xxx)
    # print(next(xray_iter))









    '''
        
        boxes, labels, masks = [], [], []

        for ann in annotations:
            name = ann["name"]
            bbox = ann["bbox"]

            if name == "Scaphoid":
                labels.append(1)  # 舟狀骨類別標籤
                boxes.append([float(coord) for coord in bbox]) 

            elif name == "Fracture":
                labels.append(2)
                if self.use_masks:
                    # 將四邊形轉為 mask
                    mask = self._polygon_to_mask(img.size, bbox)
                    masks.append(mask)
                else:
                    # 四邊形轉為邊界框
                    x_coords = [pt[0] for pt in bbox]
                    y_coords = [pt[1] for pt in bbox]
                    boxes.append([min(x_coords), min(y_coords), max(x_coords), max(y_coords)])

        # 如果有 masks，需轉為 tensor
        if masks:
            masks = torch.stack(masks)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }

        if self.use_masks and masks:
            target["masks"] = masks

        # 應用圖片增強
        if self.transforms:
            img = self.transforms(img)

        return img, target
    '''



