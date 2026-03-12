import os
import shutil

# 定義路徑
annotation_dir = "/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt/fracture_detection/annotations"  # annotation 資料夾路徑
image_dir = "/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt/fracture_detection/train/images"     # train/images 資料夾路徑
label_dir = "/home/yumi/image_processing/scaphoid_fracture_detection/ip_2/custom_dataset_txt/fracture_detection/train/labels"     # train/labels 資料夾路徑

# 確保 labels 資料夾存在
os.makedirs(label_dir, exist_ok=True)
# 獲取 images_folder 中所有圖片的檔名（不含副檔名）
image_filenames = {os.path.splitext(f)[0] for f in os.listdir(image_dir) if f.endswith('.jpg')}

# 遍歷 annotation 資料夾中的檔案
for file in os.listdir(annotation_dir):
    if file.endswith('.txt'):
        # 取得檔名（不含副檔名）
        filename_without_ext = os.path.splitext(file)[0]
        # 檢查檔名是否存在於圖片檔名集合中
        if filename_without_ext in image_filenames:
            # 檔案的完整路徑
            src_path = os.path.join(annotation_dir, file)
            dest_path = os.path.join(label_dir, file)
            # 移動檔案
            shutil.move(src_path, dest_path)
            print(f"Moved: {file}")

print("檔案移動完成！")

# Get a list of files in the directory
files_1 = [f for f in os.listdir(image_dir) if os.path.isfile(os.path.join(image_dir, f))]
files_2 = [f for f in os.listdir(label_dir) if os.path.isfile(os.path.join(label_dir, f))]

# Print the number of files
print(f"Number of files: {len(files_1)}")
print(f"Number of files: {len(files_2)}")
