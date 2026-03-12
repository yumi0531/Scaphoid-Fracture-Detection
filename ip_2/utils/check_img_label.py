import os

# 資料集路徑
dataset_path = "scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/val"
images_dir = os.path.join(dataset_path, "images")
labels_dir = os.path.join(dataset_path, "labels")

# 檢查圖片和標籤文件
image_files = [f.replace(".jpg", "") for f in os.listdir(images_dir) if f.endswith(".jpg")]
label_files = [f.replace(".txt", "") for f in os.listdir(labels_dir) if f.endswith(".txt")]


missing_labels = [img for img in image_files if img not in label_files]


# # 刪除缺少標籤的影像檔案
# for img in missing_labels:
#     img_path = os.path.join(images_dir, img+".jpg")
#     try:
#         os.remove(img_path)
#         print(f"已刪除缺少標籤的影像檔案: {img_path}")
#     except Exception as e:
#         print(f"無法刪除 {img_path}: {e}")

if missing_labels:
    print(f"缺少標籤的圖片: {missing_labels}")
else:
    print(len(image_files))
    print(len(label_files))
    print("所有圖片都有標籤！")
