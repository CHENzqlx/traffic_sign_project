# ~/traffic_sign_project/train_resnet18_standalone.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import sys
from datetime import datetime

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_set import TrafficSignDataset
from torch.utils.data import DataLoader
import torchvision.models as models

def train_resnet18():
    """独立训练ResNet18模型"""
    print("=" * 70)
    print("RESNET18 MODEL TRAINING")
    print("=" * 70)
    
    # 参数设置
    BATCH_SIZE = 32         # 批量大小
    IMG_SIZE = 224          # 图像尺寸
    EPOCHS = 50              # 训练轮数
    LEARNING_RATE = 0.001   # 学习率
    NUM_CLASSES = 58        # 类别数量（根据数据集调整）
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Number of classes: {NUM_CLASSES}")
    
    # 创建数据加载器
    print("\nCreating data loaders...")
    try:
        train_dataset = TrafficSignDataset(split='train', img_size=IMG_SIZE)
        val_dataset = TrafficSignDataset(split='val', img_size=IMG_SIZE)
        test_dataset = TrafficSignDataset(split='test', img_size=IMG_SIZE)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"Training set: {len(train_dataset)} images")
        print(f"Validation set: {len(val_dataset)} images")
        print(f"Test set: {len(test_dataset)} images")
        print(f"Number of classes: {len(train_dataset.classes)}")
        
    except Exception as e:
        print(f"Error creating data loaders: {e}")
        return
    
    # 创建模型
    print("\nCreating ResNet18 model...")
    try:
        # 使用预训练的ResNet18
        model = models.resnet18(weights='DEFAULT')  # 使用新的weights参数
        
        # 冻结前面的卷积层
        for param in model.parameters():
            param.requires_grad = False
        
        # 替换最后一层
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, NUM_CLASSES)
        
        # 只有最后一层需要训练
        for param in model.fc.parameters():
            param.requires_grad = True
        
        model = model.to(device)
        
        # 计算参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
    except Exception as e:
        print(f"Error creating model: {e}")
        return
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                          lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)
    
    # 训练历史记录
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    lr_history = []
    
    # 创建保存目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = f'./checkpoints/resnet18_{timestamp}'
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\nSave directory: {save_dir}")
    print(f"Starting training for {EPOCHS} epochs...")
    print("-" * 70)
    
    best_val_acc = 0.0      # 记录最佳验证准确率
    best_epoch = 0          # 记录最佳epoch
    patience_counter = 0    # 早停计数器
    patience = 10           # 早停耐心值
    
    import time
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        epoch_start = time.time()
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        
        # 训练阶段
        model.train()       # 设置为训练模式
        train_loss = 0.0    # 训练损失
        train_correct = 0   # 训练正确数
        train_total = 0     # 训练总数
        # 每个batch打印一次进度
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()               # 清零梯度
            outputs = model(images)             # 前向传播
            loss = criterion(outputs, labels)   # 计算损失
            loss.backward()                     # 反向传播
            optimizer.step()                    # 更新参数
            
            train_loss += loss.item()           # 累加损失
            _, predicted = outputs.max(1)       # 预测结果
            train_total += labels.size(0)       # 累加总数
            train_correct += predicted.eq(labels).sum().item()  # 累加正确数
            
            if batch_idx % 20 == 0:
                batch_acc = 100. * train_correct / train_total if train_total > 0 else 0
                print(f'  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, Acc: {batch_acc:.2f}%')
        
        train_accuracy = 100. * train_correct / train_total     # 计算训练准确率
        avg_train_loss = train_loss / len(train_loader)         # 计算平均训练损失
        train_losses.append(avg_train_loss)                     # 记录训练损失
        train_accs.append(train_accuracy)                       # 记录训练准确率
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_accuracy = 100. * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        val_accs.append(val_accuracy)
        
        # 记录学习率
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(current_lr)
        
        # 学习率调度
        scheduler.step(val_accuracy)
        
        # 计算epoch用时
        epoch_time = time.time() - epoch_start
        
        # 保存最佳模型
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_epoch = epoch + 1
            patience_counter = 0
            
            # 保存检查点
            checkpoint_path = os.path.join(save_dir, 'best_model.pth')
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_accuracy,
                'epoch': epoch,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accs': train_accs,
                'val_accs': val_accs,
                'lr_history': lr_history,
                'model_name': 'resnet18',
                'config': {
                    'batch_size': BATCH_SIZE,
                    'img_size': IMG_SIZE,
                    'learning_rate': LEARNING_RATE,
                    'num_classes': NUM_CLASSES
                }
            }, checkpoint_path)
            print(f"✓ Saved best model, validation accuracy: {val_accuracy:.2f}%")
        else:
            patience_counter += 1
        
        # 打印进度
        print(f"Training loss: {avg_train_loss:.4f}, Training accuracy: {train_accuracy:.2f}%")
        print(f"Validation loss: {avg_val_loss:.4f}, Validation accuracy: {val_accuracy:.2f}%")
        print(f"Best validation accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
        print(f"Learning rate: {current_lr:.6f}")
        print(f"Epoch time: {epoch_time:.1f} seconds")
        
        # 早停检查
        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
        
        # 每5个epoch保存一次检查点
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_accuracy,
                'epoch': epoch,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accs': train_accs,
                'val_accs': val_accs,
                'lr_history': lr_history
            }, checkpoint_path)
            print(f"Saved checkpoint at epoch {epoch+1}")
    
    # 训练完成
    total_time = time.time() - start_time
    
    # 保存最终模型
    final_path = os.path.join(save_dir, 'final_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'val_acc': best_val_acc,
        'epoch': EPOCHS,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'lr_history': lr_history,
        'model_name': 'resnet18'
    }, final_path)
    
    # 保存训练历史
    history_data = {
        'epochs': list(range(1, len(train_losses) + 1)),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'lr_history': lr_history
    }
    
    import json
    history_path = os.path.join(save_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history_data, f, indent=2)
    
    # 绘制训练曲线
    plot_training_curves(save_dir, train_losses, val_losses, train_accs, val_accs, lr_history)
    
    print(f"\n" + "=" * 70)
    print("RESNET18 TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Best validation accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print(f"Total training time: {total_time/60:.1f} minutes")
    print(f"Models saved to: {save_dir}")
    print("=" * 70)
    
    return best_val_acc

def plot_training_curves(save_dir, train_losses, val_losses, train_accs, val_accs, lr_history):
    """绘制训练曲线"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
    
    epochs = range(1, len(train_losses) + 1)
    
    if lr_history:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes = [axes]
    
    # 损失曲线
    axes[0][0].plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
    axes[0][0].plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss')
    axes[0][0].set_xlabel('Epoch')
    axes[0][0].set_ylabel('Loss')
    axes[0][0].set_title('ResNet18 - Loss Curves')
    axes[0][0].legend()
    axes[0][0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[0][1].plot(epochs, train_accs, 'b-', linewidth=2, label='Training Accuracy')
    axes[0][1].plot(epochs, val_accs, 'r-', linewidth=2, label='Validation Accuracy')
    axes[0][1].set_xlabel('Epoch')
    axes[0][1].set_ylabel('Accuracy (%)')
    axes[0][1].set_title('ResNet18 - Accuracy Curves')
    axes[0][1].legend()
    axes[0][1].grid(True, alpha=0.3)
    
    # 学习率变化
    if lr_history and len(axes) > 1:
        axes[1][0].plot(epochs, lr_history, 'g-', linewidth=2)
        axes[1][0].set_xlabel('Epoch')
        axes[1][0].set_ylabel('Learning Rate')
        axes[1][0].set_title('ResNet18 - Learning Rate Schedule')
        axes[1][0].set_yscale('log')
        axes[1][0].grid(True, alpha=0.3)
        
        # 准确率差值
        if train_accs and val_accs:
            acc_diff = [train - val for train, val in zip(train_accs, val_accs)]
            axes[1][1].plot(epochs, acc_diff, 'purple', linewidth=2)
            axes[1][1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[1][1].set_xlabel('Epoch')
            axes[1][1].set_ylabel('Accuracy Gap (%)')
            axes[1][1].set_title('ResNet18 - Training-Validation Gap')
            axes[1][1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图表
    plot_path = os.path.join(save_dir, 'resnet18_training_curves.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Training curves saved to: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    train_resnet18()