import json
from PIL import Image, ImageDraw
image = Image.open('/home/yumi/image_processing/scaphoid_fracture_detection/ip_homework_data/scaphoid_detection/images/18345938-OB0.jpg').convert('RGB')
with open('/home/yumi/image_processing/scaphoid_fracture_detection/ip_homework_data/scaphoid_detection/annotations/18345938-AP0.json') as file:
    annotation = [int(box) for box in json.load(file)[0]['bbox']]
draw = ImageDraw.Draw(image)
draw.rectangle(annotation, outline='green', width=5)
# Save the image
image.save("output_image.png")