import os
from PIL import Image

# 設定資料夾路徑
images_dir = "scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/val/images"
labels_dir = "scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/val/labels"

# 確保標籤檔案存在且與圖片名稱匹配
image_files = [f for f in os.listdir(images_dir) if f.endswith(".jpg")]
label_files = [f.replace(".jpg", ".txt") for f in image_files]

# 檢查並處理每個標籤檔案
for image_file, label_file in zip(image_files, label_files):
    image_path = os.path.join(images_dir, image_file)
    label_path = os.path.join(labels_dir, label_file)
    
    # 確認標籤文件存在
    if not os.path.exists(label_path):
        print(f"警告：標籤文件缺失 {label_path}")
        continue

    # 獲取圖片大小
    with Image.open(image_path) as img:
        img_width, img_height = img.size

    '''
    讀取標籤文件並正規化座標
    x = x/w
    y = y/h        
    '''
    normalized_lines = []
    with open(label_path, "r") as file:
        lines = file.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 9:
                print(f"錯誤：{label_path} 中的標籤格式不正確，跳過處理")
                continue
            class_index = parts[0]
            coords = list(map(float, parts[1:]))
            
            # 正規化座標
            normalized_coords = []
            for i, coord in enumerate(coords):
                if i % 2 == 0:  # x 座標
                    normalized_coords.append(coord / img_width)
                else:           # y 座標
                    normalized_coords.append(coord / img_height)

            # 將正規化後的結果加入清單
            normalized_line = f"{class_index} " + " ".join(f"{c:.6f}" for c in normalized_coords)
            normalized_lines.append(normalized_line)

    # 覆寫標籤文件
    with open(label_path, "w") as file:
        file.write("\n".join(normalized_lines) + "\n")

print("正規化完成！")
