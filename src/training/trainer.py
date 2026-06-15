
import os
import torch
import torch.nn as nn
import torch.optim as optim
import time
import argparse
from datetime import datetime
import sys

# 添加路径以便导入其他模块
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from src.data_loader import create_dataloaders
from src.models import create_model

# 训练模型的主函数
def train_model(args):
    
    print("=" * 60)
    print(f"开始训练 {args.model} 模型")
    print("=" * 60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu')
    print(f"使用设备: {device}")
    
    # 1. 准备数据
    print("\n1. 准备数据加载器...")
    train_loader, val_loader, test_loader, num_classes = create_dataloaders(
        annotations_file='data/raw/annotations.csv',
        img_dir='data/raw/images',
        batch_size=args.batch_size,
        test_size=0.1,
        val_size=0.1
    )
    
    print(f"  类别数: {num_classes}")
    print(f"  训练集: {len(train_loader.dataset)} 张图片")
    print(f"  验证集: {len(val_loader.dataset)} 张图片")
    print(f"  测试集: {len(test_loader.dataset)} 张图片")
    
    # 2. 创建模型
    print(f"\n2. 创建模型 {args.model}...")
    model = create_model(
        model_name=args.model,
        num_classes=num_classes,
        pretrained=args.pretrained
    )
    model = model.to(device)
    
    # 3. 设置优化器和损失函数
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # 记录训练历史
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    best_val_acc = 0.0
    best_model_path = None
    
    print(f"\n3. 开始训练...")
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        # 训练模式
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # 每50个batch显示一次进度
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | '
                      f'Loss: {loss.item():.4f} | Acc: {100.*correct/total:.2f}%')
        
        # 计算epoch的平均损失和准确率
        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = 100. * correct / total
        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)
        
        # 验证模式
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
        
        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = 100. * val_correct / val_total
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)
        
        print(f'\nEpoch {epoch}/{args.epochs} 结果:')
        print(f'  训练损失: {epoch_train_loss:.4f}, 训练准确率: {epoch_train_acc:.2f}%')
        print(f'  验证损失: {epoch_val_loss:.4f}, 验证准确率: {epoch_val_acc:.2f}%')
        
        # 保存最佳模型
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_path = f"checkpoints/{args.model}_best_epoch{epoch}_acc{epoch_val_acc:.2f}.pth"
            
            # 确保checkpoints目录存在
            os.makedirs("checkpoints", exist_ok=True)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': epoch_val_acc,
                'args': vars(args)
            }, best_model_path)
            print(f"  ✅ 保存新的最佳模型到: {best_model_path}")
    
    # 训练完成
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"总训练时间: {total_time/60:.1f}分钟")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"最佳模型: {best_model_path}")
    print(f"{'='*60}")
    
    # 4. 测试最终模型
    print(f"\n4. 在测试集上评估最佳模型...")
    
    # 加载最佳模型
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()
    
    test_loss = test_loss / len(test_loader)
    test_acc = 100. * test_correct / test_total
    
    print(f"{'='*40}")
    print(f"测试集最终结果:")
    print(f"  测试损失: {test_loss:.4f}")
    print(f"  测试准确率: {test_acc:.2f}%")
    print(f"  正确数: {test_correct}/{test_total}")
    print(f"{'='*40}")
    
    return {
        'model': args.model,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'training_time': total_time,
        'best_model_path': best_model_path,
        'train_history': {
            'train_loss': train_losses,
            'train_acc': train_accs,
            'val_loss': val_losses,
            'val_acc': val_accs
        }
    }

def main():
    parser = argparse.ArgumentParser(description='交通标志识别训练脚本')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='simple_cnn',
                       choices=['simple_cnn', 'alexnet', 'vgg16', 'resnet18'],
                       help='选择模型架构')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='是否使用预训练权重')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=20,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批量大小')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='学习率')
    
    # 其他
    parser.add_argument('--use_cuda', action='store_true', default=True,
                       help='是否使用CUDA')
    
    args = parser.parse_args()
    
    # 开始训练
    results = train_model(args)
    
    print(f"\n✅ 训练实验完成!")
    print(f"   模型: {results['model']}")
    print(f"   最佳验证准确率: {results['best_val_acc']:.2f}%")
    print(f"   测试准确率: {results['test_acc']:.2f}%")
    print(f"   训练时间: {results['training_time']/60:.1f}分钟")
    print(f"   模型保存: {results['best_model_path']}")

if __name__ == '__main__':
    main()
