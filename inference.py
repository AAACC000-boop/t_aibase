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

import config
from dataset import get_full_dataset_loader, read_csv_with_encoding
from model import load_model


def run_inference(model, data_loader, device):
    model.eval()
    
    all_predictions = [[] for _ in range(config.NUM_TASKS)]
    all_targets = [[] for _ in range(config.NUM_TASKS)]
    all_image_names = []
    
    with torch.no_grad():
        pbar = tqdm(data_loader, desc="Inference")
        for images, labels, img_names in pbar:
            images = images.to(device)
            
            outputs = model(images)
            
            for i, output in enumerate(outputs):
                all_predictions[i].append(output.cpu().numpy())
            
            for i, label in enumerate(labels):
                all_targets[i].append(label.numpy())
            
            all_image_names.extend(img_names)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_targets = [np.concatenate(t, axis=0) for t in all_targets]
    
    def softmax(x, axis=1):
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
    
    pred_labels = [np.argmax(p, axis=1) for p in all_predictions]
    pred_probs = [softmax(p, axis=1) for p in all_predictions]
    target_labels = [t for t in all_targets]
    valid_masks = [t >= 0 for t in all_targets]
    
    return pred_labels, pred_probs, target_labels, valid_masks, all_image_names


def compute_all_metrics(pred_labels, target_labels, valid_masks):
    all_metrics = []
    
    for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)):
        if mask.sum() == 0:
            all_metrics.append({
                'accuracy': 0.0,
                'f1_weighted': 0.0,
                'f1_macro': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'valid_samples': 0
            })
            continue
        
        pred_valid = pred[mask]
        target_valid = target[mask]
        
        metrics = {
            'accuracy': accuracy_score(target_valid, pred_valid),
            'f1_weighted': f1_score(target_valid, pred_valid, average='weighted', zero_division=0),
            'f1_macro': f1_score(target_valid, pred_valid, average='macro', zero_division=0),
            'precision': precision_score(target_valid, pred_valid, average='weighted', zero_division=0),
            'recall': recall_score(target_valid, pred_valid, average='weighted', zero_division=0),
            'valid_samples': int(mask.sum())
        }
        all_metrics.append(metrics)
    
    return all_metrics


def save_confusion_matrices(pred_labels, target_labels, valid_masks, output_dir):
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


def save_predictions(pred_labels, pred_probs, target_labels, valid_masks, image_names, output_dir):
    predictions_data = []
    
    for idx, img_name in enumerate(image_names):
        row = {'image_name': img_name}
        
        for i, (pred, prob, target, mask) in enumerate(zip(pred_labels, pred_probs, target_labels, valid_masks)):
            task_def = config.TASK_DEFINITIONS[i]
            
            row[f"{task_def['name']}_pred"] = int(pred[idx])
            row[f"{task_def['name']}_pred_label"] = task_def['classes'][pred[idx]]
            row[f"{task_def['name']}_prob"] = float(prob[idx, pred[idx]])
            
            if mask[idx]:
                row[f"{task_def['name']}_true"] = int(target[idx])
                row[f"{task_def['name']}_true_label"] = task_def['classes'][target[idx]]
            else:
                row[f"{task_def['name']}_true"] = -1
                row[f"{task_def['name']}_true_label"] = "缺失"
        
        predictions_data.append(row)
    
    df = pd.DataFrame(predictions_data)
    df.to_csv(output_dir / "predictions.csv", index=False, encoding='utf-8-sig')
    
    return df


def save_classification_reports(pred_labels, target_labels, valid_masks, output_dir):
    report_dir = output_dir / "classification_reports"
    report_dir.mkdir(exist_ok=True)
    
    all_reports = {}
    
    for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)):
        task_def = config.TASK_DEFINITIONS[i]
        
        if mask.sum() == 0:
            continue
        
        pred_valid = pred[mask]
        target_valid = target[mask]
        
        report = classification_report(
            target_valid, pred_valid,
            target_names=task_def['classes'],
            zero_division=0,
            output_dict=True
        )
        
        all_reports[task_def['name']] = report
        
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(report_dir / f"{task_def['name']}_report.csv", encoding='utf-8-sig')
    
    return all_reports


def create_visualization_samples(pred_labels, target_labels, valid_masks, image_names, output_dir, num_samples=20):
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    
    correct_counts = []
    for idx in range(len(image_names)):
        correct = sum(
            1 for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks))
            if mask[idx] and pred[idx] == target[idx]
        )
        total_valid = sum(1 for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)) if mask[idx])
        correct_counts.append((idx, correct, total_valid))
    
    correct_counts.sort(key=lambda x: (x[1], -x[2]))
    
    sample_indices = [idx for idx, _, _ in correct_counts[:num_samples]]
    
    for sample_idx, img_idx in enumerate(sample_indices):
        img_name = image_names[img_idx]
        img_path = config.IMAGE_DIR / img_name
        
        if not img_path.exists():
            continue
        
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


def main():
    parser = argparse.ArgumentParser(description='Inference and Evaluation for Multi-Task Tongue Classification')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint file')
    parser.add_argument('--csv', type=str, default=str(config.CSV_PATH), help='Path to CSV file')
    parser.add_argument('--image-dir', type=str, default=str(config.IMAGE_DIR), help='Path to image directory')
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE, help='Batch size')
    parser.add_argument('--num-samples', type=int, default=20, help='Number of visualization samples')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_files = list(config.CHECKPOINT_DIR.glob("*.pth"))
        if not checkpoint_files:
            print("No checkpoint found! Please run train.py first or specify --checkpoint.")
            return
        checkpoint_path = max(checkpoint_files, key=os.path.getmtime)
    
    print(f"Loading checkpoint: {checkpoint_path}")
    
    model = load_model(str(checkpoint_path), device)
    
    data_loader = get_full_dataset_loader(
        csv_path=args.csv,
        image_dir=args.image_dir,
        batch_size=args.batch_size,
        num_workers=config.NUM_WORKERS
    )
    
    print(f"Running inference on {len(data_loader.dataset)} samples...")
    pred_labels, pred_probs, target_labels, valid_masks, image_names = run_inference(model, data_loader, device)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.OUTPUT_DIR / f"inference_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics = compute_all_metrics(pred_labels, target_labels, valid_masks)
    
    print("\n" + "=" * 70)
    print("Per-task Metrics:")
    print("=" * 70)
    
    metrics_summary = []
    for i, (task_def, task_metrics) in enumerate(zip(config.TASK_DEFINITIONS, metrics)):
        print(f"\n{task_def['name_cn']} ({task_def['name']}):")
        print(f"  Accuracy:     {task_metrics['accuracy']:.4f}")
        print(f"  F1 (weighted):{task_metrics['f1_weighted']:.4f}")
        print(f"  F1 (macro):   {task_metrics['f1_macro']:.4f}")
        print(f"  Precision:    {task_metrics['precision']:.4f}")
        print(f"  Recall:       {task_metrics['recall']:.4f}")
        print(f"  Valid Samples:{task_metrics['valid_samples']}")
        
        metrics_summary.append({
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'accuracy': task_metrics['accuracy'],
            'f1_weighted': task_metrics['f1_weighted'],
            'f1_macro': task_metrics['f1_macro'],
            'precision': task_metrics['precision'],
            'recall': task_metrics['recall'],
            'valid_samples': task_metrics['valid_samples']
        })
    
    avg_accuracy = np.mean([m['accuracy'] for m in metrics])
    avg_f1_weighted = np.mean([m['f1_weighted'] for m in metrics])
    avg_f1_macro = np.mean([m['f1_macro'] for m in metrics])
    avg_precision = np.mean([m['precision'] for m in metrics])
    avg_recall = np.mean([m['recall'] for m in metrics])
    
    print("\n" + "=" * 70)
    print("Overall Metrics:")
    print("=" * 70)
    print(f"Average Accuracy:     {avg_accuracy:.4f}")
    print(f"Average F1 (weighted):{avg_f1_weighted:.4f}")
    print(f"Average F1 (macro):   {avg_f1_macro:.4f}")
    print(f"Average Precision:    {avg_precision:.4f}")
    print(f"Average Recall:       {avg_recall:.4f}")
    
    overall_metrics = {
        'average_accuracy': avg_accuracy,
        'average_f1_weighted': avg_f1_weighted,
        'average_f1_macro': avg_f1_macro,
        'average_precision': avg_precision,
        'average_recall': avg_recall,
        'checkpoint': str(checkpoint_path),
        'num_samples': len(image_names)
    }
    
    metrics_df = pd.DataFrame(metrics_summary)
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False, encoding='utf-8-sig')
    
    with open(output_dir / "overall_metrics.json", 'w', encoding='utf-8') as f:
        json.dump(overall_metrics, f, indent=2, ensure_ascii=False)
    
    print("\nSaving confusion matrices...")
    save_confusion_matrices(pred_labels, target_labels, valid_masks, output_dir)
    
    print("Saving classification reports...")
    save_classification_reports(pred_labels, target_labels, valid_masks, output_dir)
    
    print("Saving predictions...")
    save_predictions(pred_labels, pred_probs, target_labels, valid_masks, image_names, output_dir)
    
    print("Creating visualization samples...")
    create_visualization_samples(pred_labels, target_labels, valid_masks, image_names, output_dir, args.num_samples)
    
    print(f"\n{'='*70}")
    print("Inference completed!")
    print(f"{'='*70}")
    print(f"Results saved to: {output_dir}")
    print(f"  - predictions.csv")
    print(f"  - metrics_summary.csv")
    print(f"  - overall_metrics.json")
    print(f"  - confusion_matrices/")
    print(f"  - classification_reports/")
    print(f"  - visualizations/")


if __name__ == "__main__":
    main()
