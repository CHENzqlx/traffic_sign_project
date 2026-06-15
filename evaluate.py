# ~/traffic_sign_project/evaluate_all_models_visual_fixed_english.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models
import numpy as np
import os
import sys
import json
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
import seaborn as sns
import pandas as pd
from datetime import datetime
import glob

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.data_set import TrafficSignDataset

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def get_model_paths():
    """
    Get model paths based on your file structure
    Your file structure:
    checkpoints/
    ├── alexnet_20251230_204426
    ├── alexnet_20251231_120712
    ├── resnet18_20251230_205304
    ├── resnet18_20251231_111227
    ├── vgg16_20251230_202411
    └── vgg16_20251231_121032
    """
    # Manually specify paths based on your actual structure
    model_paths = {
        'ResNet18': './checkpoints/resnet18_20251231_111227/best_model.pth',  # Use newer training result
        'AlexNet': './checkpoints/alexnet_20251231_120712/best_model.pth',    # Use newer training result
        'VGG16': './checkpoints/vgg16_20251231_121032/best_model.pth'         # Use newer training result
    }
    
    # Check if files exist
    for model_name, path in model_paths.items():
        if os.path.exists(path):
            print(f"✓ {model_name}: {path}")
        else:
            print(f"✗ {model_name}: {path} not found")
            # Try to find other possible files
            if 'resnet' in model_name.lower():
                folders = glob.glob('./checkpoints/resnet18*')
            elif 'alex' in model_name.lower():
                folders = glob.glob('./checkpoints/alexnet*')
            elif 'vgg' in model_name.lower():
                folders = glob.glob('./checkpoints/vgg16*')
            else:
                folders = []
            
            if folders:
                # Select the latest folder
                latest_folder = max(folders, key=os.path.getmtime)
                potential_path = os.path.join(latest_folder, 'best_model.pth')
                if os.path.exists(potential_path):
                    model_paths[model_name] = potential_path
                    print(f"  Using alternative path: {potential_path}")
                else:
                    # Try final_model.pth
                    potential_path = os.path.join(latest_folder, 'final_model.pth')
                    if os.path.exists(potential_path):
                        model_paths[model_name] = potential_path
                        print(f"  Using alternative path: {potential_path}")
    
    return model_paths

def load_model(model_name, checkpoint_path, num_classes=58):
    """Load pretrained model"""
    print(f"Loading {model_name}...")
    
    if not os.path.exists(checkpoint_path):
        print(f"✗ Model file not found: {checkpoint_path}")
        return None
    
    # Select architecture based on model name
    model_name_lower = model_name.lower()
    
    try:
        if 'resnet' in model_name_lower:
            model = models.resnet18(weights=None)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
        
        elif 'alex' in model_name_lower:
            model = models.alexnet(weights=None)
            model.classifier[6] = nn.Linear(4096, num_classes)
        
        elif 'vgg' in model_name_lower:
            model = models.vgg16(weights=None)
            model.classifier[6] = nn.Linear(4096, num_classes)
        
        else:
            print(f"✗ Unsupported model: {model_name}")
            return None
        
        # Load model weights
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # If checkpoint contains model state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded {model_name} weights successfully")
            
            # If there's validation accuracy info, print it
            if 'val_acc' in checkpoint:
                print(f"  Best validation accuracy during training: {checkpoint['val_acc']:.2f}%")
        else:
            # If checkpoint is directly the model state dict
            model.load_state_dict(checkpoint)
            print(f"✓ Loaded {model_name} weights successfully")
        
        return model
        
    except Exception as e:
        print(f"✗ Failed to load {model_name} weights: {e}")
        import traceback
        traceback.print_exc()
        return None

def evaluate_single_model(model, test_loader, device, model_name):
    """Evaluate a single model"""
    model = model.to(device)
    model.eval()
    
    # Initialize statistics
    total = 0
    correct = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Get predictions
            _, predicted = outputs.max(1)
            
            # Update statistics
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Save results
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate accuracy
    accuracy = 100.0 * correct / total
    
    print(f"  {model_name} evaluation completed: Accuracy {accuracy:.2f}% ({correct}/{total})")
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels)
    }

def calculate_model_metrics(model):
    """Calculate model parameters and FLOPs"""
    # Calculate parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'total_params_m': total_params / 1e6,  # million
        'trainable_params_m': trainable_params / 1e6
    }

def plot_accuracy_comparison_bar(results, save_dir):
    """Plot accuracy comparison bar chart (bar chart you need)"""
    # Prepare data
    model_names = [r['model_name'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    
    # Set colors
    colors = ['#4e79a7', '#f28e2c', '#e15759']  # blue, orange, red
    
    # Create bar chart
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies, color=colors, width=0.6, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Set chart properties
    plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title('Accuracy Comparison of Three Models on Traffic Sign Dataset', fontsize=16, fontweight='bold', pad=20)
    plt.ylim([0, 105])
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save image
    save_path = os.path.join(save_dir, '1_accuracy_comparison_bar.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return save_path

def plot_confusion_matrices(results, class_names, save_dir):
    """Plot confusion matrices for all models (diagonal form)"""
    for result in results:
        model_name = result['model_name']
        predictions = result['predictions']
        labels = result['labels']
        
        # Calculate confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        # Create normalized confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Plot normalized confusion matrix
        plt.figure(figsize=(12, 10))
        
        # Use seaborn to plot heatmap
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names[:len(np.unique(labels))],
                    yticklabels=class_names[:len(np.unique(labels))])
        
        plt.title(f'{model_name} - Normalized Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        
        # Adjust label orientation
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save image
        save_path = os.path.join(save_dir, f'2_{model_name}_confusion_matrix_normalized.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ {model_name} normalized confusion matrix saved")
        
        # Plot raw confusion matrix
        plt.figure(figsize=(12, 10))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names[:len(np.unique(labels))],
                    yticklabels=class_names[:len(np.unique(labels))])
        
        plt.title(f'{model_name} - Raw Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, f'3_{model_name}_confusion_matrix_raw.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ {model_name} raw confusion matrix saved")

def plot_model_size_vs_accuracy(results, save_dir):
    """Plot model size vs accuracy relationship"""
    # Prepare data
    model_names = [r['model_name'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    total_params = [r['metrics']['total_params_m'] for r in results]
    
    # Create scatter plot
    plt.figure(figsize=(10, 6))
    
    # Plot scatter points
    scatter = plt.scatter(total_params, accuracies, s=300, 
                          color=['#4e79a7', '#f28e2c', '#e15759'], 
                          alpha=0.8, edgecolors='black', linewidth=2)
    
    # Add model labels
    for i, (model, param, acc) in enumerate(zip(model_names, total_params, accuracies)):
        plt.annotate(model, (param, acc), 
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    # Set chart properties
    plt.xlabel('Model Parameters (Million)', fontsize=14, fontweight='bold')
    plt.ylabel('Test Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title('Model Size vs Performance Relationship', fontsize=16, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save image
    save_path = os.path.join(save_dir, '4_model_size_vs_accuracy.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return save_path

def generate_detailed_report(results, test_dataset, save_dir):
    """Generate detailed evaluation report"""
    # Create summary table
    summary_data = []
    
    for result in results:
        summary_data.append({
            'Model': result['model_name'],
            'Accuracy(%)': round(result['accuracy'], 2),
            'Correct/Total': f"{result['correct']}/{result['total']}",
            'Total Params(M)': round(result['metrics']['total_params_m'], 2),
            'Trainable Params(M)': round(result['metrics']['trainable_params_m'], 2)
        })
    
    # Sort by accuracy
    summary_data.sort(key=lambda x: x['Accuracy(%)'], reverse=True)
    
    # Convert to DataFrame
    df_summary = pd.DataFrame(summary_data)
    
    # Save as CSV
    csv_path = os.path.join(save_dir, '5_model_performance_summary.csv')
    df_summary.to_csv(csv_path, index=False, encoding='utf-8')
    
    # Try to save as Excel (handle openpyxl error)
    try:
        # Try to import openpyxl
        import openpyxl
        
        # Save as Excel
        excel_path = os.path.join(save_dir, '5_model_performance_summary.xlsx')
        df_summary.to_excel(excel_path, index=False)
        print(f"✓ Excel summary saved: {excel_path}")
        
    except ImportError:
        print("✗ openpyxl not installed. Skipping Excel export.")
        print("  Install with: pip install openpyxl")
        
        # Create a text file explaining how to install
        install_note = os.path.join(save_dir, 'install_openpyxl_note.txt')
        with open(install_note, 'w') as f:
            f.write("To save Excel files, install openpyxl:\n")
            f.write("pip install openpyxl\n")
            f.write("Or use conda: conda install openpyxl\n")
        
    except Exception as e:
        print(f"✗ Error saving Excel file: {e}")
    
    # Generate detailed report
    report = {
        'evaluation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_info': {
            'total_samples': len(test_dataset),
            'num_classes': len(test_dataset.classes),
            'class_names': test_dataset.classes if hasattr(test_dataset, 'classes') else []
        },
        'model_results': []
    }
    
    for result in results:
        try:
            model_report = {
                'model_name': result['model_name'],
                'accuracy': float(result['accuracy']),
                'correct': int(result['correct']),
                'total': int(result['total']),
                'metrics': result['metrics'],
                'classification_report': classification_report(
                    result['labels'], result['predictions'],
                    target_names=[f'Class_{i}' for i in range(len(np.unique(result['labels'])))],
                    output_dict=True
                )
            }
            report['model_results'].append(model_report)
        except Exception as e:
            print(f"✗ Error generating report for {result['model_name']}: {e}")
            # Add basic info even if classification report fails
            model_report = {
                'model_name': result['model_name'],
                'accuracy': float(result['accuracy']),
                'correct': int(result['correct']),
                'total': int(result['total']),
                'metrics': result['metrics'],
                'classification_report': {'error': str(e)}
            }
            report['model_results'].append(model_report)
    
    # Save JSON report
    json_path = os.path.join(save_dir, '6_detailed_evaluation_report.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # Print summary table
    print("\n" + "="*80)
    print("Model Performance Summary")
    print("="*80)
    print(df_summary.to_string(index=False))
    
    print(f"\n✓ CSV summary saved: {csv_path}")
    print(f"✓ Detailed report saved: {json_path}")
    
    return df_summary

def main():
    """Main function"""
    print("=" * 80)
    print("Traffic Sign Recognition Model Evaluation System")
    print("=" * 80)
    
    # Get model paths
    print("\nGetting model paths...")
    model_paths = get_model_paths()
    
    # Check if there are available models
    available_models = {k: v for k, v in model_paths.items() if os.path.exists(v)}
    if not available_models:
        print("✗ No available model files")
        return None, None
    
    print(f"\nAvailable models: {list(available_models.keys())}")
    
    # Configuration parameters
    BATCH_SIZE = 32
    IMG_SIZE = 224
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load test dataset
    print("\nLoading test dataset...")
    try:
        test_dataset = TrafficSignDataset(split='test', img_size=IMG_SIZE)
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        class_names = test_dataset.classes if hasattr(test_dataset, 'classes') else []
        print(f"✓ Test dataset loaded successfully")
        print(f"  Number of images: {len(test_dataset)}")
        print(f"  Number of classes: {len(class_names)}")
        
    except Exception as e:
        print(f"✗ Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()
        return None, None
    
    # Create save directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = f'./evaluation_results/model_comparison_{timestamp}'
    os.makedirs(save_dir, exist_ok=True)
    print(f"\nSave directory: {save_dir}")
    
    # Evaluate each model
    all_results = []
    
    for model_name, checkpoint_path in available_models.items():
        print(f"\n{'='*60}")
        print(f"Evaluating {model_name}...")
        print(f"{'='*60}")
        
        # Load model
        model = load_model(model_name, checkpoint_path)
        if model is None:
            continue
        
        # Calculate model metrics
        metrics = calculate_model_metrics(model)
        print(f"  Total parameters: {metrics['total_params_m']:.2f}M")
        print(f"  Trainable parameters: {metrics['trainable_params_m']:.2f}M")
        
        # Evaluate model
        result = evaluate_single_model(model, test_loader, device, model_name)
        if result is None:
            continue
        
        # Add model metrics
        result['metrics'] = metrics
        all_results.append(result)
    
    # If no model evaluated successfully, exit
    if not all_results:
        print("\n✗ No model evaluated successfully")
        return None, None
    
    print(f"\n{'='*60}")
    print("Generating visualization results...")
    print(f"{'='*60}")
    
    # 1. Plot accuracy comparison bar chart
    print("1. Generating accuracy comparison bar chart...")
    plot_accuracy_comparison_bar(all_results, save_dir)
    
    # 2. Plot confusion matrices
    print("2. Generating confusion matrices...")
    if hasattr(test_dataset, 'classes'):
        plot_confusion_matrices(all_results, class_names, save_dir)
    else:
        # Use generic class names
        generic_class_names = [f'Class_{i}' for i in range(58)]
        plot_confusion_matrices(all_results, generic_class_names, save_dir)
    
    # 3. Plot model size vs accuracy relationship
    print("3. Generating model size vs accuracy relationship chart...")
    plot_model_size_vs_accuracy(all_results, save_dir)
    
    # 4. Generate detailed report
    print("4. Generating detailed evaluation report...")
    df_summary = generate_detailed_report(all_results, test_dataset, save_dir)
    
    # 5. Display best model
    if all_results:
        best_result = max(all_results, key=lambda x: x['accuracy'])
        print(f"\n{'='*80}")
        print("Evaluation Complete!")
        print("=" * 80)
        print(f"Best Model: {best_result['model_name']}")
        print(f"Best Accuracy: {best_result['accuracy']:.2f}%")
        print(f"Total Parameters: {best_result['metrics']['total_params_m']:.2f}M")
        print(f"All results saved to: {save_dir}")
    
    return all_results, save_dir

if __name__ == "__main__":
    # Run evaluation
    results, save_dir = main()
    
    if results and save_dir:
        print(f"\nGenerated files list:")
        print(f"1. Accuracy comparison bar chart: 1_accuracy_comparison_bar.png")
        print(f"2. Confusion matrices: 2_*_confusion_matrix_normalized.png")
        print(f"3. Confusion matrices: 3_*_confusion_matrix_raw.png")
        print(f"4. Model size vs accuracy chart: 4_model_size_vs_accuracy.png")
        print(f"5. Performance summary table: 5_model_performance_summary.csv")
        print(f"6. Detailed evaluation report: 6_detailed_evaluation_report.json")
    else:
        print("\nEvaluation failed, please check model files and dataset")