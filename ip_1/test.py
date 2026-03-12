from dataloader import LoadImageData
import csv

# file path
scaphoid_images_path = "./ip_homework_data/scaphoid_detection/images/"
scaphoid_annotations_path = "./ip_homework_data/fracture_detection/annotations/"
fracture_annotations_path = "./ip_homework_data/scaphoid_detection/annotations/"

train_data, val_data = LoadImageData(scaphoid_images_path,scaphoid_annotations_path)

# 存為 CSV 文件
with open('train.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(train_data)

with open('val.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(val_data)

print("CSV ok！")