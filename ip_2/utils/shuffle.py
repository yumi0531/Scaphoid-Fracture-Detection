import os
import random
import shutil

# 設定資料夾路徑
source_folder_img = '/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/images'  # 請替換成你的圖片資料夾路徑
source_folder_txt = '/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/annotations'  # 請替換成你的圖片資料夾路徑

train_folder = '/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/train'
val_folder = '/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/val'

# 確保 train 和 val 資料夾存在
os.makedirs(train_folder, exist_ok=True)
os.makedirs(val_folder, exist_ok=True)

# 獲取所有圖片檔案
all_img_files = [f for f in os.listdir(source_folder_img) if os.path.isfile(os.path.join(source_folder_img, f))]

# 隨機打亂圖片順序
random.shuffle(all_img_files)

# 計算 80% 訓練集和 20% 驗證集的分割點
split_index = int(0.8 * len(all_img_files))


# 分割並將圖片移動到相應的資料夾
for i, file in enumerate(all_img_files):
    source_path_img = os.path.join(source_folder_img, file)
    source_path_txt = os.path.join(source_folder_txt, file.replace('.jpg', '.txt'))
    
    if i < split_index:
        shutil.move(source_path_img, os.path.join(os.path.join(train_folder, "images"), file))
        shutil.move(source_path_txt, os.path.join(os.path.join(train_folder, "labels"), file.replace('.jpg', '.txt')))
        
    else:
        shutil.move(source_path_img, os.path.join(os.path.join(val_folder, "images"), file))
        shutil.move(source_path_txt, os.path.join(os.path.join(val_folder, "labels"), file.replace('.jpg', '.txt')))

print(f"Total images: {len(all_img_files)}")
print(f"Training images: {len(all_img_files) - split_index}")
print(f"Validation images: {split_index}")
