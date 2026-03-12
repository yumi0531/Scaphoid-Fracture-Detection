import os

from matplotlib import pyplot as plt
from engine import train_one_epoch, evaluate
from dataloader import LoadImageData, XRayDataset
from torch.utils.data import Dataset, DataLoader
from torchvision import tv_tensors,transforms
from model import get_model_instance_segmentation
import torch
import utils


scaphoid_images_path = "scaphoid_fracture_detection/custom_dataset/scaphoid_detection/images"
scaphoid_annotations_path = "scaphoid_fracture_detection/custom_dataset/scaphoid_detection/annotations/"


# 目錄設置
plot_dir = "scaphoid_fracture_detection/ip_1/plots"
save_dir = "scaphoid_fracture_detection/ip_1/state_dict"



# train on the GPU or on the CPU, if a GPU is not available
# device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
device = torch.device('cuda:1')

# our dataset has two classes only - background and person
num_classes = 2

# define training and validation data loaders
train_data, val_data = LoadImageData(scaphoid_images_path,scaphoid_annotations_path)

train_dataset = XRayDataset(train_data,transforms=transforms.Compose([transforms.ToTensor()]))
val_dataset = XRayDataset(val_data,transforms=transforms.Compose([transforms.ToTensor()]))

train_dataloader = DataLoader(train_dataset, batch_size = 4, shuffle = True,collate_fn=utils.collate_fn)
val_dataloader = DataLoader(val_dataset, batch_size = 4, shuffle = True,collate_fn=utils.collate_fn)

model = get_model_instance_segmentation(num_classes)

# move model to the right device
model.to(device)

# construct an optimizer
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(
    params,
    lr=0.005,
    momentum=0.9,
    weight_decay=0.0005
)

# and a learning rate scheduler
lr_scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=3,
    gamma=0.1
)

# let's train 
num_epochs = 100

# 初始化最佳指標
best_mAP = 0.0  
best_model_path = os.path.join(save_dir, "best_RCNNmodel_2.pth")

# 用於儲存各個 epoch 的指標
mAP_list = []

if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    
    
# save loss & precision & recall
train_losses = []
val_maps = []
val_precisions = []
val_recalls = []


for epoch in range(num_epochs):
    
    # file_path = os.path.join(save_dir, f"scaphoid_fracture_detection_{epoch}.pth")
    
    # train for one epoch, printing every 10 iterations
    metric_logger = train_one_epoch(model, optimizer, train_dataloader, device, epoch, print_freq=10)

    # update the learning rate
    lr_scheduler.step()
    
    # 記錄 train loss
    train_loss = metric_logger.meters['loss'].global_avg
    train_losses.append(train_loss)
    
    # evaluate on the test dataset
    # evaluate(model, val_dataloader, device=device)

    # 評估模型
    coco_evaluator = evaluate(model, val_dataloader, device=device)
        
    stats = coco_evaluator.coco_eval['bbox'].stats
    current_mAP = stats[0]  # mAP@0.5:0.95
    current_precision = stats[1]  # mAP@0.5
    current_recall = stats[8]  # AR (Average Recall)
    
    val_maps.append(current_mAP)
    val_precisions.append(current_precision)
    val_recalls.append(current_recall)
    
    print(f"Train Loss: {train_loss:.4f}, mAP: {current_mAP:.4f}, Precision: {current_precision:.4f}, Recall: {current_recall:.4f}")
    
    
    # torch.save(model.state_dict(), file_path)
    # 保存最佳模型
    if current_mAP > best_mAP:
        best_mAP = current_mAP
        torch.save(model.state_dict(), best_model_path)
        print(f"Saved Best Model at Epoch {epoch} with mAP: {best_mAP:.4f}")
    


# 訓練結束
print("Training Complete. Best mAP:", best_mAP)

"""
可視化結果並保存為圖檔
"""

# 訓練損失曲線
plt.figure(figsize=(12, 6))
plt.plot(range(1, num_epochs+1), train_losses, label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.savefig(os.path.join(plot_dir, 'train_loss.png'))
plt.close()

# 評估指標曲線
plt.figure(figsize=(12, 6))
plt.plot(range(1, num_epochs+1), val_maps, label='mAP@0.5:0.95')
plt.plot(range(1, num_epochs+1), val_precisions, label='Precision (mAP@0.5)')
plt.plot(range(1, num_epochs+1), val_recalls, label='Recall (AR)')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.title('Evaluation Metrics Over Epochs')
plt.legend()
plt.savefig(os.path.join(plot_dir, 'evaluation_metrics.png'))
plt.close()

# 收斂與過度擬合檢測
plt.figure(figsize=(12, 6))
plt.plot(range(1, num_epochs+1), train_losses, label='Train Loss')
plt.plot(range(1, num_epochs+1), val_maps, label='Validation mAP')
plt.xlabel('Epoch')
plt.ylabel('Loss / mAP')
plt.title('Training Loss vs Validation mAP')
plt.legend()
plt.savefig(os.path.join(plot_dir, 'convergence_overfitting.png'))
plt.close()
