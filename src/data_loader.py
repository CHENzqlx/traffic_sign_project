import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

class TrafficSignDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, mode='train'):
        self.img_dir = img_dir
        self.transform = transform
        self.mode = mode
        
        # 读取标注文件 - 使用你发现的 'category' 列
        self.annotations = pd.read_csv(annotations_file)
        
        # 【关键修改】这里必须用 'category'，而不是 'class'
        self.labels = self.annotations['category'].values  # <-- 已修改为 'category'
        
        # 获取图像路径
        self.image_paths = []
        for idx, row in self.annotations.iterrows():
            img_name = row['file_name']
            img_path = os.path.join(img_dir, img_name)
            if os.path.exists(img_path):
                self.image_paths.append(img_path)
            else:
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                    alt_path = os.path.join(img_dir, os.path.splitext(img_name)[0] + ext)
                    if os.path.exists(alt_path):
                        self.image_paths.append(alt_path)
                        break
        
        # 类别数量 (应为58)
        self.num_classes = len(np.unique(self.labels))
        print(f"数据集加载: {len(self.image_paths)} 张图片, {self.num_classes} 个类别")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            import cv2
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_data_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def create_dataloaders(annotations_file, img_dir, batch_size=32, test_size=0.2, val_size=0.1, random_state=42):
    dataset = TrafficSignDataset(annotations_file, img_dir, transform=None, mode='all')
    
    indices = list(range(len(dataset)))
    
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=random_state, 
        stratify=dataset.labels
    )
    
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_size/(1-test_size), random_state=random_state,
        stratify=dataset.labels[train_val_idx]
    )
    
    train_transform, val_transform = get_data_transforms()
    
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    train_dataset.dataset.transform = train_transform
    
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    val_dataset.dataset.transform = val_transform
    
    test_dataset = torch.utils.data.Subset(dataset, test_idx)
    test_dataset.dataset.transform = val_transform
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    print(f"训练集: {len(train_dataset)} 张")
    print(f"验证集: {len(val_dataset)} 张")
    print(f"测试集: {len(test_dataset)} 张")
    
    return train_loader, val_loader, test_loader, dataset.num_classes