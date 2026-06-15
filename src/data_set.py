# ~/traffic_sign_project/src/data_set.py
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import os
import numpy as np

class TrafficSignDataset(Dataset):
    def __init__(self, split='train', transform=None, img_size=224):
        """
        Args:
            split: 'train', 'val', 或 'test'
            transform: 数据增强变换
            img_size: 图像大小
        """
        self.split = split
        self.data_dir = './data'
        self.csv_path = os.path.join(self.data_dir, f'{split}_annotations.csv')
        self.img_dir = os.path.join(self.data_dir, split)
        self.img_size = img_size
        
        # 读取标注文件
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"标注文件不存在: {self.csv_path}")
        
        self.df = pd.read_csv(self.csv_path)
        
        # 获取所有类别
        self.classes = sorted(self.df['class'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        # 设置变换
        if transform is None:
            self.transform = self.get_default_transform()
        else:
            self.transform = transform
        
        print(f"加载 {split} 数据集: {len(self.df)} 张图片, {len(self.classes)} 个类别")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['file_name']
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            # 加载图片
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"警告: 无法加载图片 {img_path}, 错误: {e}")
            # 创建空白图片作为占位符
            image = Image.new('RGB', (self.img_size, self.img_size), color='gray')
        
        # 获取标签 (从0开始的类别ID)
        label = row['class']  # 注意：这里直接使用，因为类别已经是0-57
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_default_transform(self):
        """获取默认的数据变换"""
        if self.split == 'train':
            transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        
        return transform
    
    def get_class_distribution(self):
        """获取类别分布"""
        return self.df['class'].value_counts().sort_index()


def create_dataloaders(batch_size=32, img_size=224, num_workers=4):
    """创建训练、验证、测试数据加载器"""
    
    # 创建数据集
    train_dataset = TrafficSignDataset(split='train', img_size=img_size)
    val_dataset = TrafficSignDataset(split='val', img_size=img_size)
    test_dataset = TrafficSignDataset(split='test', img_size=img_size)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, test_loader, train_dataset.classes