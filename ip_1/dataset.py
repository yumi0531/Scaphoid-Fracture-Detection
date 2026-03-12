import os
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image

class ScaphoidDataset(Dataset): 
      def __init__(self, root, transforms):
        # load all image files, sorting them to
        # ensure that they are aligned
        self.imgs = list(sorted(os.listdir(os.path.join(root, "scaphoid_fracture_detection/ip_homework_data/scaphoid_detection/images"))))

