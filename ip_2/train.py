from ultralytics import YOLO

# Load a pretrained model
model = YOLO("yolo11n-obb.pt")

# Train the model
results = model.train(data="scaphoid_fracture_detection/ip_2/dataset.yaml", epochs=500, imgsz=(320, 640))

# 10814408-AP0.jpg
# 09722809-LA0  
# 10176555 L 46M LAT0.jpg
# 09722809-AP0.jpg

