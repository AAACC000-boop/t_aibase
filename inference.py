import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from datetime import datetime
import json
import glob
import argparse
from typing import List, Dict, Tuple, Optional

import config
from dataset import get_full_dataset_loader, read_csv_with_encoding
from model import load_model, export_to_onnx


def run_inference(model, data_loader, device):
    """运行推理"""
    model.eval()
    
    all_predictions = [[] for _ in range(config.NUM_TASKS)]
    all_targets = [[] for _ in range(config.NUM_TASKS)]
    all_image_names = []
    all_probs = [[] for _ in range(config.NUM_TASKS)]
    
    with torch.no_grad():
        pbar = tqdm(data_loader, desc="Inference")
        for images, labels, img_names in pbar:
            images = images.to(device)
            
            outputs = model(images)
            
            for i, output in enumerate(outputs):
                probs = torch.softmax(output, dim=1)
                all_predictions[i].append(output.cpu().numpy())
                all_probs[i].append(probs.cpu().numpy())
            
            for i, label in enumerate(labels):
                all_targets[i].append(label.numpy())
            
            all_image_names.extend(img_names)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_probs = [np.concatenate(p, axis=0) for p in all_probs]
    all_targets = [np.concatenate(t, axis=0) for t in all_targets]
    
    pred_labels = [np.argmax(p, axis=1) for p in all_predictions]
    
    # 处理缺失标签
    valid_masks = [t >= 0 for t in all_targets]
    
    return pred_labels, all_targets, valid_masks, all_image_names, all_probs, all_predictions


def compute_all_metrics(pred_labels, target_labels, valid_masks):
    """计算所有任务的指标"""
    all_metrics = []
    per_class_metrics = []
    
    for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)):
        task_def = config.TASK_DEFINITIONS[i]
        num_classes = task_def['num_classes']
        
        if mask.sum() == 0:
            all_metrics.append({
                'accuracy': 0.0,
                'f1': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'valid_samples': 0
            })
            per_class_metrics.append(None)
            continue
        
        pred_valid = pred[mask]
        target_valid = target[mask]
        
        metrics = {
            'accuracy': accuracy_score(target_valid, pred_valid),
            'f1': f1_score(target_valid, pred_valid, average='weighted', zero_division=0),
            'precision': precision_score(target_valid, pred_valid, average='weighted', zero_division=0),
            'recall': recall_score(target_valid, pred_valid, average='weighted', zero_division=0),
            'valid_samples': int(mask.sum())
        }
        
        # 每个类别的指标
        per_class_f1 = f1_score(target_valid, pred_valid, average=None, zero_division=0, labels=list(range(num_classes)))
        per_class_prec = precision_score(target_valid, pred_valid, average=None, zero_division=0, labels=list(range(num_classes)))
        per_class_rec = recall_score(target_valid, pred_valid, average=None, zero_division=0, labels=list(range(num_classes)))
        
        per_class = {
            'f1': per_class_f1.tolist(),
            'precision': per_class_prec.tolist(),
            'recall': per_class_rec.tolist()
        }
        
        all_metrics.append(metrics)
        per_class_metrics.append(per_class)
    
    return all_metrics, per_class_metrics


def save_confusion_matrices(pred_labels, target_labels, valid_masks, output_dir):
    """保存混淆矩阵"""
    cm_dir = output_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)
    
    for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)):
        task_def = config.TASK_DEFINITIONS[i]
        num_classes = task_def['num_classes']
        
        if mask.sum() == 0:
            continue
        
        pred_valid = pred[mask]
        target_valid = target[mask]
        
        cm = confusion_matrix(target_valid, pred_valid, labels=list(range(num_classes)))
        
        cm_df = pd.DataFrame(
            cm,
            index=task_def['classes'],
            columns=task_def['classes']
        )
        cm_df.to_csv(cm_dir / f"{task_def['name']}_confusion_matrix.csv", encoding='utf-8-sig')
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues')
        plt.title(f"{task_def['name_cn']} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(cm_dir / f"{task_def['name']}_confusion_matrix.png", dpi=150)
        plt.close()


def save_predictions(pred_labels, target_labels, valid_masks, image_names, all_probs, output_dir):
    """保存预测结果"""
    predictions_data = []
    
    for idx, img_name in enumerate(image_names):
        row = {'image_name': img_name}
        
        for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)):
            task_def = config.TASK_DEFINITIONS[i]
            
            row[f"{task_def['name']}_pred"] = pred[idx]
            row[f"{task_def['name']}_pred_label"] = task_def['classes'][pred[idx]]
            row[f"{task_def['name']}_confidence"] = float(all_probs[i][idx][pred[idx]])
            
            if mask[idx]:
                row[f"{task_def['name']}_true"] = target[idx]
                row[f"{task_def['name']}_true_label"] = task_def['classes'][target[idx]]
                row[f"{task_def['name']}_correct"] = (pred[idx] == target[idx])
            else:
                row[f"{task_def['name']}_true"] = -1
                row[f"{task_def['name']}_true_label"] = "缺失"
                row[f"{task_def['name']}_correct"] = False
        
        predictions_data.append(row)
    
    df = pd.DataFrame(predictions_data)
    df.to_csv(output_dir / "predictions.csv", index=False, encoding='utf-8-sig')
    
    return df


def create_visualization_samples(pred_labels, target_labels, valid_masks, image_names, output_dir, num_samples=20):
    """创建可视化样本"""
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    
    # 计算每个样本的正确预测数
    correct_counts = []
    for idx in range(len(image_names)):
        correct = sum(
            1 for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks))
            if mask[idx] and pred[idx] == target[idx]
        )
        total_valid = sum(1 for mask in valid_masks if mask[idx])
        correct_counts.append((idx, correct, total_valid))
    
    # 按正确率排序
    correct_counts.sort(key=lambda x: (x[1] / x[2] if x[2] > 0 else 0))
    
    # 选择最难的样本
    sample_indices = [idx for idx, _, _ in correct_counts[:num_samples]]
    
    for sample_idx, img_idx in enumerate(sample_indices):
        img_name = image_names[img_idx]
        img_path = config.IMAGE_DIR / img_name
        
        if not img_path.exists():
            continue
        
        try:
            img = Image.open(img_path).convert('RGB')
            
            info_text = f"Image: {img_name}\n\n"
            
            for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)):
                task_def = config.TASK_DEFINITIONS[i]
                
                if mask[img_idx]:
                    pred_label = task_def['classes'][pred[img_idx]]
                    true_label = task_def['classes'][target[img_idx]]
                    status = "✓" if pred[img_idx] == target[img_idx] else "✗"
                    info_text += f"{task_def['name_cn']}: Pred={pred_label}, True={true_label} {status}\n"
                else:
                    pred_label = task_def['classes'][pred[img_idx]]
                    info_text += f"{task_def['name_cn']}: Pred={pred_label}, True=缺失\n"
            
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title(info_text, fontsize=10, loc='left', wrap=True)
            plt.tight_layout()
            plt.savefig(vis_dir / f"sample_{sample_idx:03d}.png", dpi=100, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Error visualizing {img_name}: {e}")


def export_results_summary(metrics, per_class_metrics, output_dir):
    """导出结果摘要"""
    summary = {
        'overall': {
            'average_accuracy': float(np.mean([m['accuracy'] for m in metrics])),
            'average_f1': float(np.mean([m['f1'] for m in metrics])),
            'average_precision': float(np.mean([m['precision'] for m in metrics])),
            'average_recall': float(np.mean([m['recall'] for m in metrics]))
        },
        'per_task': []
    }
    
    for i, (task_def, task_metrics, task_per_class) in enumerate(zip(config.TASK_DEFINITIONS, metrics, per_class_metrics)):
        task_summary = {
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'accuracy': task_metrics['accuracy'],
            'f1': task_metrics['f1'],
            'precision': task_metrics['precision'],
            'recall': task_metrics['recall'],
            'valid_samples': task_metrics['valid_samples']
        }
        
        if task_per_class:
            task_summary['per_class'] = {
                cls: {
                    'f1': task_per_class['f1'][j],
                    'precision': task_per_class['precision'][j],
                    'recall': task_per_class['recall'][j]
                }
                for j, cls in enumerate(task_def['classes'])
            }
        
        summary['per_task'].append(task_summary)
    
    with open(output_dir / "results_summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    return summary


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载模型
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_files = list(config.CHECKPOINT_DIR.glob("*.pth"))
        if not checkpoint_files:
            print("No checkpoint found! Please run train.py first.")
            return
        checkpoint_path = max(checkpoint_files, key=os.path.getmtime)
    
    print(f"Loading checkpoint: {checkpoint_path}")
    model = load_model(str(checkpoint_path), device)
    
    # 导出ONNX（如果请求）
    if args.export_onnx:
        onnx_path = config.OUTPUT_DIR / f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.onnx"
        export_to_onnx(model, str(onnx_path), device=str(device))
        if args.export_only:
            return
    
    # 创建数据加载器
    data_loader = get_full_dataset_loader(
        csv_path=str(config.CSV_PATH),
        image_dir=str(config.IMAGE_DIR),
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )
    
    print(f"Running inference on {len(data_loader.dataset)} samples...")
    pred_labels, target_labels, valid_masks, image_names, all_probs, all_predictions = run_inference(
        model, data_loader, device
    )
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.OUTPUT_DIR / f"inference_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 计算指标
    metrics, per_class_metrics = compute_all_metrics(pred_labels, target_labels, valid_masks)
    
    # 打印结果
    print("\n" + "=" * 80)
    print("Per-task Metrics:")
    print("=" * 80)
    print(f"{'Task':<20} {'Accuracy':>10} {'F1':>10} {'Precision':>10} {'Recall':>10} {'Samples':>8}")
    print("-" * 80)
    
    for i, (task_def, task_metrics) in enumerate(zip(config.TASK_DEFINITIONS, metrics)):
        print(f"{task_def['name_cn']:<20} "
              f"{task_metrics['accuracy']:>10.4f} "
              f"{task_metrics['f1']:>10.4f} "
              f"{task_metrics['precision']:>10.4f} "
              f"{task_metrics['recall']:>10.4f} "
              f"{task_metrics['valid_samples']:>8d}")
    
    print("-" * 80)
    avg_accuracy = np.mean([m['accuracy'] for m in metrics])
    avg_f1 = np.mean([m['f1'] for m in metrics])
    avg_precision = np.mean([m['precision'] for m in metrics])
    avg_recall = np.mean([m['recall'] for m in metrics])
    print(f"{'Average':<20} {avg_accuracy:>10.4f} {avg_f1:>10.4f} {avg_precision:>10.4f} {avg_recall:>10.4f}")
    print("=" * 80)
    
    # 保存结果
    print("\nSaving results...")
    
    # 保存混淆矩阵
    print("  - Confusion matrices...")
    save_confusion_matrices(pred_labels, target_labels, valid_masks, output_dir)
    
    # 保存预测结果
    print("  - Predictions...")
    save_predictions(pred_labels, target_labels, valid_masks, image_names, all_probs, output_dir)
    
    # 创建可视化
    if args.visualize:
        print("  - Visualization samples...")
        create_visualization_samples(pred_labels, target_labels, valid_masks, image_names, output_dir)
    
    # 导出摘要
    print("  - Results summary...")
    summary = export_results_summary(metrics, per_class_metrics, output_dir)
    
    # 保存指标表格
    metrics_df = pd.DataFrame([
        {
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'accuracy': m['accuracy'],
            'f1': m['f1'],
            'precision': m['precision'],
            'recall': m['recall'],
            'valid_samples': m['valid_samples']
        }
        for task_def, m in zip(config.TASK_DEFINITIONS, metrics)
    ])
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False, encoding='utf-8-sig')
    
    print(f"\nInference completed!")
    print(f"Results saved to: {output_dir}")
    print(f"  - predictions.csv")
    print(f"  - metrics_summary.csv")
    print(f"  - results_summary.json")
    print(f"  - confusion_matrices/")
    if args.visualize:
        print(f"  - visualizations/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run inference on tongue diagnosis model')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (default: latest)')
    parser.add_argument('--export-onnx', action='store_true',
                        help='Export model to ONNX format')
    parser.add_argument('--export-only', action='store_true',
                        help='Only export ONNX, skip inference')
    parser.add_argument('--visualize', action='store_true',
                        help='Create visualization samples')
    
    args = parser.parse_args()
    main(args)
