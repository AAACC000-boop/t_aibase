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
import json
import argparse

import config
from dataset import get_full_dataset_loader, read_csv_with_encoding, compute_class_distribution, compute_class_weights
from model import load_model


def analyze_label_distribution(csv_path: str, output_dir):
    df = read_csv_with_encoding(csv_path)
    
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    dist_dir = output_dir / "label_distribution"
    dist_dir.mkdir(exist_ok=True)
    
    distribution_data = []
    
    for i, col in enumerate(label_cols):
        task_def = config.TASK_DEFINITIONS[i]
        
        valid_labels = df[col][df[col] != config.MISSING_LABEL]
        valid_labels = valid_labels.dropna()
        
        if len(valid_labels) == 0:
            distribution_data.append({
                'task_name': task_def['name'],
                'task_name_cn': task_def['name_cn'],
                'total_samples': len(df),
                'valid_samples': 0,
                'missing_samples': len(df),
                'distribution': {},
                'imbalance_ratio': 0.0
            })
            continue
        
        label_counts = valid_labels.value_counts().to_dict()
        
        counts = [label_counts.get(j, 0) for j in range(task_def['num_classes'])]
        max_count = max(counts) if counts else 1
        min_count = min([c for c in counts if c > 0], default=1)
        imbalance_ratio = max_count / min_count if min_count > 0 else 0.0
        
        distribution_data.append({
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'total_samples': len(df),
            'valid_samples': len(valid_labels),
            'missing_samples': len(df) - len(valid_labels),
            'distribution': {task_def['classes'][j]: label_counts.get(j, 0) for j in range(task_def['num_classes'])},
            'imbalance_ratio': imbalance_ratio
        })
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        x_labels = [task_def['classes'][idx] if idx < len(task_def['classes']) else f'Class_{idx}' 
                    for idx in range(task_def['num_classes'])]
        counts_sorted = [label_counts.get(j, 0) for j in range(task_def['num_classes'])]
        
        ax1 = axes[0]
        bars = ax1.bar(x_labels, counts_sorted)
        ax1.set_title(f"{task_def['name_cn']} Distribution")
        ax1.set_xlabel("Class")
        ax1.set_ylabel("Count")
        ax1.tick_params(axis='x', rotation=45)
        
        for bar, count in zip(bars, counts_sorted):
            if count > 0:
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                        str(count), ha='center', va='bottom', fontsize=9)
        
        ax2 = axes[1]
        percentages = [c / sum(counts_sorted) * 100 if sum(counts_sorted) > 0 else 0 for c in counts_sorted]
        ax2.pie(percentages, labels=x_labels, autopct='%1.1f%%', startangle=90)
        ax2.set_title(f"{task_def['name_cn']} Percentage")
        
        plt.tight_layout()
        plt.savefig(dist_dir / f"{task_def['name']}_distribution.png", dpi=150)
        plt.close()
    
    summary_df = pd.DataFrame([{
        'Task': d['task_name_cn'],
        'Task Name': d['task_name'],
        'Total': d['total_samples'],
        'Valid': d['valid_samples'],
        'Missing': d['missing_samples'],
        'Imbalance Ratio': d['imbalance_ratio'],
        'Class Distribution': str(d['distribution'])
    } for d in distribution_data])
    summary_df.to_csv(dist_dir / "distribution_summary.csv", index=False, encoding='utf-8-sig')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    tasks = [d['task_name_cn'] for d in distribution_data]
    imbalance_ratios = [d['imbalance_ratio'] for d in distribution_data]
    
    bars = ax.bar(tasks, imbalance_ratios, color='coral')
    ax.set_title('Class Imbalance Ratio by Task')
    ax.set_xlabel('Task')
    ax.set_ylabel('Imbalance Ratio (Max/Min)')
    ax.tick_params(axis='x', rotation=45)
    
    for bar, ratio in zip(bars, imbalance_ratios):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{ratio:.1f}', ha='center', va='bottom', fontsize=9)
    
    plt.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='High imbalance threshold (10)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(dist_dir / "imbalance_overview.png", dpi=150)
    plt.close()
    
    return distribution_data


def analyze_class_weights(csv_path: str, output_dir):
    df = read_csv_with_encoding(csv_path)
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    weights_dir = output_dir / "class_weights"
    weights_dir.mkdir(exist_ok=True)
    
    class_weights = compute_class_weights(df, label_cols, mode='inverse_freq')
    
    all_weights = []
    for i, (task_def, weights) in enumerate(zip(config.TASK_DEFINITIONS, class_weights)):
        task_weights = {
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'weights': {task_def['classes'][j]: float(weights[j]) for j in range(task_def['num_classes'])}
        }
        all_weights.append(task_weights)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        x_labels = task_def['classes']
        weight_values = [float(w) for w in weights]
        
        bars = ax.bar(x_labels, weight_values, color='steelblue')
        ax.set_title(f"{task_def['name_cn']} Class Weights")
        ax.set_xlabel("Class")
        ax.set_ylabel("Weight")
        ax.tick_params(axis='x', rotation=45)
        
        for bar, w in zip(bars, weight_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{w:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(weights_dir / f"{task_def['name']}_weights.png", dpi=150)
        plt.close()
    
    with open(weights_dir / "class_weights.json", 'w', encoding='utf-8') as f:
        json.dump(all_weights, f, ensure_ascii=False, indent=2)
    
    return class_weights


def visualize_task_samples(csv_path: str, image_dir: str, output_dir, samples_per_class: int = 3):
    df = read_csv_with_encoding(csv_path)
    
    samples_dir = output_dir / "task_samples"
    samples_dir.mkdir(exist_ok=True)
    
    for task_idx, task_def in enumerate(config.TASK_DEFINITIONS):
        col = df.columns[1 + task_idx]
        
        task_dir = samples_dir / task_def['name']
        task_dir.mkdir(exist_ok=True)
        
        for class_idx, class_name in enumerate(task_def['classes']):
            class_samples = df[df[col] == class_idx]
            
            if len(class_samples) == 0:
                continue
            
            sample_images = class_samples.sample(min(samples_per_class, len(class_samples)))
            
            fig, axes = plt.subplots(1, len(sample_images), figsize=(4 * len(sample_images), 4))
            if len(sample_images) == 1:
                axes = [axes]
            
            for ax, (_, row) in zip(axes, sample_images.iterrows()):
                img_name = row.iloc[0]
                img_path = os.path.join(image_dir, img_name)
                
                if os.path.exists(img_path):
                    img = Image.open(img_path)
                    ax.imshow(img)
                ax.axis('off')
                ax.set_title(img_name[:20] + '...' if len(img_name) > 20 else img_name, fontsize=8)
            
            plt.suptitle(f"{task_def['name_cn']} - {class_name} (Class {class_idx})", fontsize=12)
            plt.tight_layout()
            plt.savefig(task_dir / f"class_{class_idx}_{class_name}.png", dpi=150)
            plt.close()


def extract_features(model, data_loader, device):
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


def visualize_pca_tsne(features, labels, output_dir):
    vis_dir = output_dir / "feature_visualization"
    vis_dir.mkdir(exist_ok=True)
    
    print("Running PCA...")
    pca = PCA(n_components=2)
    features_pca = pca.fit_transform(features)
    print(f"  PCA explained variance ratio: {pca.explained_variance_ratio_}")
    
    print("Running t-SNE...")
    perplexity = min(30, max(5, len(features) // 10))
    tsne = TSNE(n_components=2, random_state=config.SEED, perplexity=perplexity)
    features_tsne = tsne.fit_transform(features)
    
    target_labels = labels
    valid_masks = [l >= 0 for l in labels]
    
    for i, (task_def, target, mask) in enumerate(zip(config.TASK_DEFINITIONS, target_labels, valid_masks)):
        if mask.sum() < 2:
            continue
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        for ax, features_2d, title in zip(axes, [features_pca, features_tsne], ['PCA', 't-SNE']):
            valid_features = features_2d[mask]
            valid_labels = target[mask]
            
            scatter = ax.scatter(
                valid_features[:, 0],
                valid_features[:, 1],
                c=valid_labels,
                cmap='tab10',
                alpha=0.6,
                s=10
            )
            ax.set_title(f"{task_def['name_cn']} - {title}")
            ax.set_xlabel(f"{title} 1")
            ax.set_ylabel(f"{title} 2")
            
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_ticks(range(task_def['num_classes']))
            cbar.set_ticklabels(task_def['classes'])
        
        plt.tight_layout()
        plt.savefig(vis_dir / f"{task_def['name']}_pca_tsne.png", dpi=150)
        plt.close()


def export_error_analysis(pred_labels, target_labels, valid_masks, image_names, output_dir):
    error_dir = output_dir / "error_analysis"
    error_dir.mkdir(exist_ok=True)
    
    error_summary = []
    
    for task_idx, (task_def, pred, target, mask) in enumerate(zip(config.TASK_DEFINITIONS, pred_labels, target_labels, valid_masks)):
        if mask.sum() == 0:
            continue
        
        error_indices = np.where((mask) & (pred != target))[0]
        
        if len(error_indices) == 0:
            continue
        
        error_data = []
        for idx in error_indices:
            error_data.append({
                'image_name': image_names[idx],
                'true_class': task_def['classes'][target[idx]],
                'true_idx': int(target[idx]),
                'pred_class': task_def['classes'][pred[idx]],
                'pred_idx': int(pred[idx])
            })
        
        error_df = pd.DataFrame(error_data)
        error_df.to_csv(error_dir / f"{task_def['name']}_errors.csv", index=False, encoding='utf-8-sig')
        
        error_summary.append({
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'total_valid': int(mask.sum()),
            'total_errors': len(error_indices),
            'error_rate': len(error_indices) / mask.sum() if mask.sum() > 0 else 0
        })
    
    if error_summary:
        summary_df = pd.DataFrame(error_summary)
        summary_df.to_csv(error_dir / "error_summary.csv", index=False, encoding='utf-8-sig')
        
        fig, ax = plt.subplots(figsize=(12, 6))
        tasks = [e['task_name_cn'] for e in error_summary]
        error_rates = [e['error_rate'] * 100 for e in error_summary]
        
        bars = ax.bar(tasks, error_rates, color='salmon')
        ax.set_title('Error Rate by Task')
        ax.set_xlabel('Task')
        ax.set_ylabel('Error Rate (%)')
        ax.tick_params(axis='x', rotation=45)
        
        for bar, rate in zip(bars, error_rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{rate:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(error_dir / "error_rate_overview.png", dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Analyze Multi-Task Tongue Classification Dataset')
    parser.add_argument('--csv', type=str, default=str(config.CSV_PATH), help='Path to CSV file')
    parser.add_argument('--image-dir', type=str, default=str(config.IMAGE_DIR), help='Path to image directory')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint for feature extraction')
    parser.add_argument('--samples-per-class', type=int, default=3, help='Number of samples to visualize per class')
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.OUTPUT_DIR / f"analysis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("1. Analyzing label distribution...")
    print("=" * 60)
    distribution_data = analyze_label_distribution(args.csv, output_dir)
    
    print("\n" + "=" * 60)
    print("2. Computing class weights...")
    print("=" * 60)
    class_weights = analyze_class_weights(args.csv, output_dir)
    
    print("\n" + "=" * 60)
    print("3. Visualizing task samples...")
    print("=" * 60)
    visualize_task_samples(args.csv, args.image_dir, output_dir, args.samples_per_class)
    
    if args.checkpoint or (config.CHECKPOINT_DIR / "best_model_convnextv2_tiny.pth").exists():
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nUsing device: {device}")
        
        checkpoint_path = args.checkpoint
        if checkpoint_path is None:
            checkpoint_files = list(config.CHECKPOINT_DIR.glob("*.pth"))
            if checkpoint_files:
                checkpoint_path = str(max(checkpoint_files, key=os.path.getmtime))
        
        if checkpoint_path:
            print(f"\nLoading checkpoint: {checkpoint_path}")
            
            model = load_model(checkpoint_path, device)
            
            data_loader = get_full_dataset_loader(
                csv_path=args.csv,
                image_dir=args.image_dir,
                batch_size=config.BATCH_SIZE,
                num_workers=config.NUM_WORKERS
            )
            
            print("\n" + "=" * 60)
            print("4. Extracting features and visualizing PCA/t-SNE...")
            print("=" * 60)
            features, labels, image_names = extract_features(model, data_loader, device)
            visualize_pca_tsne(features, labels, output_dir)
            
            print("\n" + "=" * 60)
            print("5. Running inference for error analysis...")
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
            target_labels = [t for t in all_targets]
            valid_masks = [t >= 0 for t in all_targets]
            
            export_error_analysis(pred_labels, target_labels, valid_masks, image_names, output_dir)
        else:
            print("\nNo checkpoint found. Skipping feature extraction and error analysis.")
    else:
        print("\nNo checkpoint found. Skipping feature extraction and error analysis.")
        print("Run train.py first to generate a checkpoint.")
    
    print(f"\n{'='*60}")
    print("Analysis completed!")
    print(f"{'='*60}")
    print(f"Results saved to: {output_dir}")
    print(f"  - label_distribution/")
    print(f"  - class_weights/")
    print(f"  - task_samples/")
    print(f"  - feature_visualization/ (if checkpoint available)")
    print(f"  - error_analysis/ (if checkpoint available)")


if __name__ == "__main__":
    main()
