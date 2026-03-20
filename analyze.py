import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from datetime import datetime
import glob
import argparse
from typing import Dict, List, Tuple

import config
from dataset import get_full_dataset_loader, read_csv_with_encoding, analyze_class_distribution
from model import load_model


def analyze_label_distribution(csv_path: str, output_dir):
    """分析标签分布并可视化"""
    df = read_csv_with_encoding(csv_path)
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    dist_dir = output_dir / "label_distribution"
    dist_dir.mkdir(exist_ok=True)
    
    distribution_data = []
    
    for i, col in enumerate(label_cols):
        task_def = config.TASK_DEFINITIONS[i]
        num_classes = task_def['num_classes']
        
        valid_labels = df[col][df[col] != config.MISSING_LABEL]
        valid_labels = valid_labels.dropna()
        
        if len(valid_labels) == 0:
            continue
        
        label_counts = valid_labels.value_counts().sort_index()
        
        # 确保所有类别都有条目
        full_counts = {j: int(label_counts.get(j, 0)) for j in range(num_classes)}
        
        distribution_data.append({
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'total_samples': len(df),
            'valid_samples': len(valid_labels),
            'missing_samples': len(df) - len(valid_labels),
            'distribution': full_counts,
            'imbalance_ratio': max(full_counts.values()) / max(min(full_counts.values()), 1)
        })
        
        # 绘制分布图
        plt.figure(figsize=(12, 6))
        x_labels = task_def['classes']
        counts = [full_counts[j] for j in range(num_classes)]
        bars = plt.bar(x_labels, counts, color='steelblue', edgecolor='black')
        plt.title(f"{task_def['name_cn']} Distribution", fontsize=14, fontweight='bold')
        plt.xlabel("Class", fontsize=12)
        plt.ylabel("Count", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
        # 添加数值标签
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{count}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(dist_dir / f"{task_def['name']}_distribution.png", dpi=150)
        plt.close()
    
    # 保存汇总表
    summary_df = pd.DataFrame([{
        'Task': d['task_name_cn'],
        'Total': d['total_samples'],
        'Valid': d['valid_samples'],
        'Missing': d['missing_samples'],
        'Imbalance Ratio': f"{d['imbalance_ratio']:.2f}",
        'Class Distribution': str(d['distribution'])
    } for d in distribution_data])
    summary_df.to_csv(dist_dir / "distribution_summary.csv", index=False, encoding='utf-8-sig')
    
    return distribution_data


def visualize_class_samples(csv_path: str, image_dir: str, output_dir, samples_per_class: int = 5):
    """可视化每个类别的样本图像"""
    df = read_csv_with_encoding(csv_path)
    
    vis_dir = output_dir / "class_samples"
    vis_dir.mkdir(exist_ok=True)
    
    for task_idx, task_def in enumerate(config.TASK_DEFINITIONS):
        col = df.columns[1 + task_idx]
        
        task_vis_dir = vis_dir / task_def['name']
        task_vis_dir.mkdir(exist_ok=True)
        
        for class_idx, class_name in enumerate(task_def['classes']):
            class_samples = df[df[col] == class_idx]
            
            if len(class_samples) == 0:
                continue
            
            sample_images = class_samples.sample(min(samples_per_class, len(class_samples)))
            
            n_samples = len(sample_images)
            fig, axes = plt.subplots(1, n_samples, figsize=(3*n_samples, 3))
            if n_samples == 1:
                axes = [axes]
            
            for ax, (_, row) in zip(axes, sample_images.iterrows()):
                img_name = row.iloc[0]
                img_path = os.path.join(image_dir, img_name)
                
                if os.path.exists(img_path):
                    try:
                        img = Image.open(img_path)
                        ax.imshow(img)
                    except Exception as e:
                        ax.text(0.5, 0.5, 'Error', ha='center', va='center')
                ax.axis('off')
                ax.set_title(img_name[:15] + '...' if len(img_name) > 15 else img_name, fontsize=8)
            
            plt.suptitle(f"{task_def['name_cn']} - {class_name}", fontsize=12, fontweight='bold')
            plt.tight_layout()
            plt.savefig(task_vis_dir / f"class_{class_idx}_{class_name}.png", dpi=150)
            plt.close()


def extract_features(model, data_loader, device):
    """提取特征"""
    model.eval()
    
    all_features = []
    all_labels = [[] for _ in range(config.NUM_TASKS)]
    all_image_names = []
    
    with torch.no_grad():
        pbar = tqdm(data_loader, desc="Extracting features")
        for images, labels, img_names in pbar:
            images = images.to(device)
            
            features = model.get_features(images)
            
            all_features.append(features.cpu().numpy())
            
            for i, label in enumerate(labels):
                all_labels[i].append(label.numpy())
            
            all_image_names.extend(img_names)
    
    all_features = np.concatenate(all_features, axis=0)
    all_labels = [np.concatenate(l, axis=0) for l in all_labels]
    
    return all_features, all_labels, all_image_names


def visualize_features(features, labels, output_dir, method='tsne'):
    """可视化特征"""
    vis_dir = output_dir / "feature_visualization"
    vis_dir.mkdir(exist_ok=True)
    
    print(f"Running {method.upper()}...")
    
    if method == 'pca':
        reducer = PCA(n_components=2)
        features_2d = reducer.fit_transform(features)
        explained_var = reducer.explained_variance_ratio_
        title_suffix = f" (Explained Var: {explained_var.sum():.2%})"
    else:  # tsne
        from sklearn.manifold import TSNE
        perplexity = min(30, len(features) - 1)
        reducer = TSNE(n_components=2, random_state=config.SEED, perplexity=perplexity)
        features_2d = reducer.fit_transform(features)
        title_suffix = ""
    
    # 为每个任务创建可视化
    for i, task_def in enumerate(config.TASK_DEFINITIONS):
        target = labels[i]
        valid_mask = target >= 0
        
        if valid_mask.sum() < 2:
            continue
        
        valid_features = features_2d[valid_mask]
        valid_labels = target[valid_mask]
        
        plt.figure(figsize=(12, 10))
        
        # 为每个类别绘制散点
        for class_idx, class_name in enumerate(task_def['classes']):
            class_mask = valid_labels == class_idx
            if class_mask.sum() > 0:
                plt.scatter(
                    valid_features[class_mask, 0],
                    valid_features[class_mask, 1],
                    label=class_name,
                    alpha=0.6,
                    s=30
                )
        
        plt.title(f"{task_def['name_cn']} - {method.upper()}{title_suffix}", fontsize=14, fontweight='bold')
        plt.xlabel(f"{method.upper()} 1", fontsize=12)
        plt.ylabel(f"{method.upper()} 2", fontsize=12)
        plt.legend(title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(vis_dir / f"{task_def['name']}_{method}.png", dpi=150, bbox_inches='tight')
        plt.close()


def analyze_error_patterns(pred_labels, target_labels, valid_masks, output_dir):
    """分析错误模式"""
    error_dir = output_dir / "error_analysis"
    error_dir.mkdir(exist_ok=True)
    
    error_stats = []
    
    for i, (pred, target, mask) in enumerate(zip(pred_labels, target_labels, valid_masks)):
        task_def = config.TASK_DEFINITIONS[i]
        
        if mask.sum() == 0:
            continue
        
        pred_valid = pred[mask]
        target_valid = target[mask]
        
        # 计算错误率
        errors = pred_valid != target_valid
        error_rate = errors.mean()
        
        # 计算每个类别的错误率
        class_error_rates = {}
        for class_idx in range(task_def['num_classes']):
            class_mask = target_valid == class_idx
            if class_mask.sum() > 0:
                class_error_rate = (pred_valid[class_mask] != target_valid[class_mask]).mean()
                class_error_rates[task_def['classes'][class_idx]] = class_error_rate
        
        error_stats.append({
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'overall_error_rate': error_rate,
            'class_error_rates': class_error_rates
        })
        
        # 绘制每个类别的错误率
        if class_error_rates:
            plt.figure(figsize=(10, 6))
            classes = list(class_error_rates.keys())
            rates = list(class_error_rates.values())
            bars = plt.bar(classes, rates, color='coral', edgecolor='black')
            plt.title(f"{task_def['name_cn']} - Error Rate by Class", fontsize=14, fontweight='bold')
            plt.xlabel("Class", fontsize=12)
            plt.ylabel("Error Rate", fontsize=12)
            plt.xticks(rotation=45, ha='right')
            plt.ylim(0, 1)
            
            # 添加数值标签
            for bar, rate in zip(bars, rates):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{rate:.2%}',
                        ha='center', va='bottom', fontsize=10)
            
            plt.tight_layout()
            plt.savefig(error_dir / f"{task_def['name']}_error_rate.png", dpi=150)
            plt.close()
    
    # 保存错误统计
    error_df = pd.DataFrame([
        {
            'Task': s['task_name_cn'],
            'Overall Error Rate': f"{s['overall_error_rate']:.2%}",
            'Class Error Rates': str(s['class_error_rates'])
        }
        for s in error_stats
    ])
    error_df.to_csv(error_dir / "error_statistics.csv", index=False, encoding='utf-8-sig')
    
    return error_stats


def analyze_feature_statistics(features, labels, output_dir):
    """分析特征统计"""
    stats_dir = output_dir / "feature_statistics"
    stats_dir.mkdir(exist_ok=True)
    
    # 特征分布
    plt.figure(figsize=(12, 6))
    plt.hist(features.flatten(), bins=100, color='steelblue', edgecolor='black', alpha=0.7)
    plt.title("Feature Value Distribution", fontsize=14, fontweight='bold')
    plt.xlabel("Feature Value", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.axvline(features.mean(), color='red', linestyle='--', label=f'Mean: {features.mean():.4f}')
    plt.axvline(features.std(), color='green', linestyle='--', label=f'Std: {features.std():.4f}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(stats_dir / "feature_distribution.png", dpi=150)
    plt.close()
    
    # 特征统计
    stats = {
        'mean': float(features.mean()),
        'std': float(features.std()),
        'min': float(features.min()),
        'max': float(features.max()),
        'shape': list(features.shape)
    }
    
    import json
    with open(stats_dir / "feature_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    return stats


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.OUTPUT_DIR / f"analysis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 分析标签分布
    print("\n" + "=" * 60)
    print("1. Analyzing label distribution...")
    print("=" * 60)
    distribution_data = analyze_label_distribution(str(config.CSV_PATH), output_dir)
    
    # 2. 可视化类别样本
    if args.visualize_samples:
        print("\n" + "=" * 60)
        print("2. Visualizing class samples...")
        print("=" * 60)
        visualize_class_samples(str(config.CSV_PATH), str(config.IMAGE_DIR), output_dir, args.samples_per_class)
    
    # 检查是否有模型检查点
    checkpoint_files = list(config.CHECKPOINT_DIR.glob("*.pth"))
    
    if checkpoint_files and not args.data_only:
        if args.checkpoint:
            latest_checkpoint = args.checkpoint
        else:
            latest_checkpoint = max(checkpoint_files, key=os.path.getmtime)
        
        print(f"\nLoading checkpoint: {latest_checkpoint}")
        model = load_model(str(latest_checkpoint), device)
        
        data_loader = get_full_dataset_loader(
            csv_path=str(config.CSV_PATH),
            image_dir=str(config.IMAGE_DIR),
            batch_size=config.BATCH_SIZE,
            num_workers=config.NUM_WORKERS
        )
        
        # 3. 提取特征
        print("\n" + "=" * 60)
        print("3. Extracting features...")
        print("=" * 60)
        features, labels, image_names = extract_features(model, data_loader, device)
        
        # 4. 特征统计
        print("\n" + "=" * 60)
        print("4. Analyzing feature statistics...")
        print("=" * 60)
        feature_stats = analyze_feature_statistics(features, labels, output_dir)
        print(f"Feature shape: {feature_stats['shape']}")
        print(f"Feature mean: {feature_stats['mean']:.4f}, std: {feature_stats['std']:.4f}")
        
        # 5. 特征可视化
        if args.visualize_features:
            print("\n" + "=" * 60)
            print("5. Visualizing features (PCA)...")
            print("=" * 60)
            visualize_features(features, labels, output_dir, method='pca')
            
            print("\n" + "=" * 60)
            print("6. Visualizing features (t-SNE)...")
            print("=" * 60)
            visualize_features(features, labels, output_dir, method='tsne')
        
        # 6. 推理分析错误模式
        if args.analyze_errors:
            print("\n" + "=" * 60)
            print("7. Running inference for error analysis...")
            print("=" * 60)
            
            model.eval()
            all_predictions = [[] for _ in range(config.NUM_TASKS)]
            all_targets = [[] for _ in range(config.NUM_TASKS)]
            
            with torch.no_grad():
                for images, batch_labels, _ in tqdm(data_loader, desc="Inference"):
                    images = images.to(device)
                    outputs = model(images)
                    
                    for i, output in enumerate(outputs):
                        all_predictions[i].append(output.cpu().numpy())
                    
                    for i, label in enumerate(batch_labels):
                        all_targets[i].append(label.numpy())
            
            all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
            all_targets = [np.concatenate(t, axis=0) for t in all_targets]
            
            pred_labels = [np.argmax(p, axis=1) for p in all_predictions]
            valid_masks = [t >= 0 for t in all_targets]
            
            print("\n" + "=" * 60)
            print("8. Analyzing error patterns...")
            print("=" * 60)
            error_stats = analyze_error_patterns(pred_labels, all_targets, valid_masks, output_dir)
            
            # 打印错误统计
            for stat in error_stats:
                print(f"\n{stat['task_name_cn']}:")
                print(f"  Overall Error Rate: {stat['overall_error_rate']:.2%}")
    else:
        print("\nNo checkpoint found or data-only mode. Skipping feature extraction and error analysis.")
        print("Run train.py first to generate a checkpoint.")
    
    print(f"\n{'=' * 60}")
    print(f"Analysis completed!")
    print(f"Results saved to: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Analyze tongue diagnosis dataset and model')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (default: latest)')
    parser.add_argument('--data-only', action='store_true',
                        help='Only analyze data, skip model-based analysis')
    parser.add_argument('--visualize-samples', action='store_true',
                        help='Visualize sample images for each class')
    parser.add_argument('--visualize-features', action='store_true',
                        help='Visualize features using PCA and t-SNE')
    parser.add_argument('--analyze-errors', action='store_true',
                        help='Analyze error patterns')
    parser.add_argument('--samples-per-class', type=int, default=5,
                        help='Number of samples to visualize per class')
    
    args = parser.parse_args()
    main(args)
