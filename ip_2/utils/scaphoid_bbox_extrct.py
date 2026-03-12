import os
import json
import shutil
from PIL import Image

# 設定路徑
ANNOTATIONS_PATH = 'scaphoid_fracture_detection/ip_homework_demo/scaphoid_detection/annotations'
IMAGES_PATH = 'scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/train/images'
OUTPUT_PATH = 'scaphoid_fracture_detection/ip_2/custom_dataset_txt_final/fracture_detection/train/images'


# 確保輸出資料夾存在
os.makedirs(OUTPUT_PATH, exist_ok=True)

# 讀取 JSON 標註
def load_annotations(annotation_file):
    with open(annotation_file, 'r') as f:
        annotations = json.load(f)
    return annotations


# 複製原始圖片到 OUTPUT_PATH
def copy_image_to_output(image_path, output_path):
    output_image_path = os.path.join(output_path, os.path.basename(image_path))
    shutil.copy(image_path, output_image_path)
    return output_image_path

# 裁剪圖片
def crop_image(image_path, bboxes):
    with Image.open(image_path) as img:
        for i, bbox in enumerate(bboxes):
            x_min, y_min, x_max, y_max = map(int, bbox)
            cropped_img = img.crop((x_min, y_min, x_max, y_max))
            cropped_img.save(image_path)  # 覆蓋複製到 OUTPUT_PATH 的圖片
            print(f"已裁剪並保存: {image_path}")

# 主函數
def main():
    for annotation_file in os.listdir(ANNOTATIONS_PATH):
        
        if annotation_file.endswith('.json'):
            annotation_path = os.path.join(ANNOTATIONS_PATH, annotation_file)
            annotations = load_annotations(annotation_path)
            
            image_name = os.path.splitext(annotation_file)[0] + '.jpg'
            image_path = os.path.join(IMAGES_PATH, image_name)
            
            if not os.path.exists(image_path):
                print(f"找不到圖片: {image_path}")
                continue
            
            # 複製圖片到輸出資料夾
            output_image_path = copy_image_to_output(image_path, OUTPUT_PATH)
            
            # 從複製的圖片進行裁剪
            bboxes = [obj['bbox'] for obj in annotations if 'bbox' in obj]
            crop_image(output_image_path, bboxes)

    print("✅ 所有圖片已成功裁剪並保存到 OUTPUT_PATH！")


if __name__ == '__main__':
    main()