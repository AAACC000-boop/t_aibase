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
import json

import config
from dataset import get_full_dataset_loader, read_csv_auto_encoding, compute_class_distribution
from model import load_model


def analyze_label_distribution(csv_path: str, output_dir):
    df = read_csv_auto_encoding(csv_path)
    
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    dist_dir = output_dir / "label_distribution"
    dist_dir.mkdir(exist_ok=True)
    
    distribution_data, class_weights = compute_class_distribution(df)
    
    for dist in distribution_data:
        task_name = dist['task_name']
        task_name_cn = dist['task_name_cn']
        dist_dict = dist['distribution']
        num_classes = dist['num_classes']
        
        task_def = next(t for t in config.TASK_DEFINITIONS if t['name'] == task_name)
        
        x_labels = task_def['classes']
        counts = [dist_dict[i] for i in range(num_classes)]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(x_labels, counts)
        plt.title(f"{task_name_cn} Distribution\nTotal: {dist['total_valid']} samples")
        plt.xlabel("Class")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha='right')
        
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 2,
                     f'{count}',
                     ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(dist_dir / f"{task_name}_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    summary_data = []
    for dist in distribution_data:
        row = {
            'Task': dist['task_name_cn'],
            'Task English': dist['task_name'],
            'Total Samples': dist['total_valid'],
            'Number of Classes': dist['num_classes'],
        }
        
        task_def = next(t for t in config.TASK_DEFINITIONS if t['name'] == dist['task_name'])
        for i in range(dist['num_classes']):
            class_name = task_def['classes'][i]
            row[f'Class {i}: {class_name}'] = dist['distribution'][i]
        
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(dist_dir / "distribution_summary.csv", index=False, encoding='utf-8-sig')
    
    imbalance_report = []
    for dist in distribution_data:
        counts = np.array([v for v in dist['distribution'].values()])
        counts = counts[counts > 0]
        
        if len(counts) <= 1:
            continue
        
        max_count = counts.max()
        min_count = counts.min()
        imbalance_ratio = max_count / min_count
        
        imbalance_report.append({
            'Task': dist['task_name_cn'],
            'Max Class Count': int(max_count),
            'Min Class Count': int(min_count),
            'Imbalance Ratio (Max/Min)': round(imbalance_ratio, 2)
        })
    
    imbalance_df = pd.DataFrame(imbalance_report)
    imbalance_df.to_csv(dist_dir / "class_imbalance.csv", index=False, encoding='utf-8-sig')
    
    print("\nClass Imbalance Report:")
    print(imbalance_df.to_string(index=False))
    
    return distribution_data, class_weights


def visualize_tongue_color_samples(csv_path: str, image_dir: str, output_dir, samples_per_class: int = 5):
    df = read_csv_auto_encoding(csv_path)
    
    color_col = df.columns[1]
    task_def = config.TASK_DEFINITIONS[0]
    
    vis_dir = output_dir / "tongue_color_samples"
    vis_dir.mkdir(exist_ok=True)
    
    for class_idx, class_name in enumerate(task_def['classes']):
        class_samples = df[df[color_col] == class_idx]
        
        if len(class_samples) == 0:
            print(f"Warning: No samples found for {class_name}")
            continue
        
        sample_images = class_samples.sample(min(samples_per_class, len(class_samples)))
        
        fig, axes = plt.subplots(1, len(sample_images), figsize=(15, 3))
        if len(sample_images) == 1:
            axes = [axes]
        
        for ax, (_, row) in zip(axes, sample_images.iterrows()):
            img_name = row.iloc[0]
            img_path = os.path.join(image_dir, img_name)
            
            if os.path.exists(img_path):
                img = Image.open(img_path)
                ax.imshow(img)
            ax.axis('off')
            ax.set_title(img_name[:15] + '...' if len(img_name) > 15 else img_name, fontsize=8)
        
        plt.suptitle(f"{class_name} (Class {class_idx}) - {len(class_samples)} total samples", fontsize=12)
        plt.tight_layout()
        plt.savefig(vis_dir / f"class_{class_idx}_{class_name}.png", dpi=150, bbox_inches='tight')
        plt.close()


def extract_features(model, data_loader, device):
    model.eval()
    
    all_features = []
    all_labels = []
    all_image_names = []
    
    with torch.no_grad():
        pbar = tqdm(data_loader, desc="Extracting features")
        for images, labels, img_names in pbar:
            images = images.to(device)
            
            features = model.get_features(images)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
            all_image_names.extend(img_names)
    
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    return all_features, all_labels, all_image_names


def visualize_pca_tsne(features, labels, output_dir):
    vis_dir = output_dir / "feature_visualization"
    vis_dir.mkdir(exist_ok=True)
    
    print("Running PCA...")
    pca = PCA(n_components=2)
    features_pca = pca.fit_transform(features)
    
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=config.SEED, perplexity=min(30, len(features) - 1))
    features_tsne = tsne.fit_transform(features)
    
    target_labels = labels
    valid_masks = [labels[:, i] != config.MISSING_LABEL for i in range(config.NUM_TASKS)]
    
    for i, (task_def, mask) in enumerate(zip(config.TASK_DEFINITIONS, valid_masks)):
        if mask.sum() < 2:
            continue
        
        target = target_labels[:, i]
        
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
                s=30
            )
            ax.set_title(f"{task_def['name_cn']} - {title}\nExplained variance: {pca.explained_variance_ratio_[:2].sum():.3f}" if title == 'PCA' else f"{task_def['name_cn']} - {title}")
            ax.set_xlabel(f"{title} 1")
            ax.set_ylabel(f"{title} 2")
            
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_ticks(range(task_def['num_classes']))
            cbar.set_ticklabels(task_def['classes'])
        
        plt.tight_layout()
        plt.savefig(vis_dir / f"{task_def['name']}_pca_tsne.png", dpi=150, bbox_inches='tight')
        plt.close()


def export_tongue_color_errors(pred_labels, target_labels, valid_masks, image_names, output_dir):
    task_def = config.TASK_DEFINITIONS[0]
    pred = pred_labels[0]
    target = target_labels[:, 0]
    mask = valid_masks[0]
    
    error_indices = np.where((mask) & (pred != target))[0]
    
    if len(error_indices) == 0:
        print("No errors found for tongue color task.")
        return
    
    error_dir = output_dir / "tongue_color_errors"
    error_dir.mkdir(exist_ok=True)
    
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
    error_df.to_csv(error_dir / "error_samples.csv", index=False, encoding='utf-8-sig')
    
    cm = pd.crosstab(
        pd.Series(target[mask], name='True'),
        pd.Series(pred[mask], name='Predicted'),
        dropna=False
    )
    
    cm = cm.reindex(index=range(task_def['num_classes']), columns=range(task_def['num_classes']), fill_value=0)
    cm.index = task_def['classes']
    cm.columns = task_def['classes']
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds')
    plt.title(f"{task_def['name_cn']} Confusion Matrix\n{len(error_data)} errors out of {mask.sum()} samples")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(error_dir / "tongue_color_confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    num_vis = min(20, len(error_indices))
    if num_vis > 0:
        rows = (num_vis + 4) // 5
        fig, axes = plt.subplots(rows, 5, figsize=(15, 3 * rows))
        axes = axes.flatten()
        
        for i, idx in enumerate(error_indices[:num_vis]):
            img_name = image_names[idx]
            img_path = config.IMAGE_DIR / img_name
            
            if os.path.exists(img_path):
                img = Image.open(img_path)
                axes[i].imshow(img)
            axes[i].axis('off')
            axes[i].set_title(
                f"T:{task_def['classes'][target[idx]]}\nP:{task_def['classes'][pred[idx]]}",
                fontsize=8
            )
        
        for i in range(num_vis, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle("Tongue Color Misclassified Samples (T=True, P=Pred)", fontsize=12)
        plt.tight_layout()
        plt.savefig(error_dir / "error_samples_visualization.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Exported {len(error_data)} error samples to {error_dir}")


def plot_training_history(history_path, output_dir):
    with open(history_path, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    hist_dir = output_dir / "training_history"
    hist_dir.mkdir(exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(hist_dir / "loss_curves.png", dpi=150)
    plt.close()
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['lr'], 'g-', label='Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(hist_dir / "lr_schedule.png", dpi=150)
    plt.close()
    
    tasks = config.TASK_DEFINITIONS
    for task_idx, task in enumerate(tasks):
        train_f1 = [epoch[task_idx]['f1'] for epoch in history['train_metrics']]
        val_f1 = [epoch[task_idx]['f1'] for epoch in history['val_metrics']]
        
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_f1, 'b-', label='Training F1')
        plt.plot(epochs, val_f1, 'r-', label='Validation F1')
        plt.title(f'{task["name_cn"]} - F1 Score')
        plt.xlabel('Epoch')
        plt.ylabel('F1 Score')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(hist_dir / f"{task['name']}_f1.png", dpi=150)
        plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze Multi-task Tongue Classification')
    parser.add_argument('--checkpoint', type=str, help='Path to checkpoint file')
    parser.add_argument('--history', type=str, help='Path to training history JSON file')
    parser.add_argument('--no-features', action='store_true', help='Skip feature extraction')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.OUTPUT_DIR / f"analysis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("1. Analyzing label distribution...")
    print("=" * 60)
    distribution_data, class_weights = analyze_label_distribution(str(config.CSV_PATH), output_dir)
    
    print("\n" + "=" * 60)
    print("2. Visualizing tongue color samples...")
    print("=" * 60)
    visualize_tongue_color_samples(str(config.CSV_PATH), str(config.IMAGE_DIR), output_dir)
    
    if args.history:
        print("\n" + "=" * 60)
        print("3. Plotting training history...")
        print("=" * 60)
        plot_training_history(args.history, output_dir)
    
    if args.checkpoint and not args.no_features:
        print(f"\nLoading checkpoint: {args.checkpoint}")
        model = load_model(args.checkpoint, device)
        
        data_loader = get_full_dataset_loader(
            csv_path=str(config.CSV_PATH),
            image_dir=str(config.IMAGE_DIR),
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
        
        with torch.no_grad():
            for images, _, _ in tqdm(data_loader, desc="Inference"):
                images = images.to(device)
                outputs = model(images)
                
                for i, output in enumerate(outputs):
                    all_predictions[i].append(output.cpu().numpy())
        
        all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
        pred_labels = [np.argmax(p, axis=1) for p in all_predictions]
        valid_masks = [labels[:, i] != config.MISSING_LABEL for i in range(config.NUM_TASKS)]
        
        print("\n" + "=" * 60)
        print("6. Exporting tongue color errors...")
        print("=" * 60)
        export_tongue_color_errors(pred_labels, labels, valid_masks, image_names, output_dir)
    elif not args.no_features:
        print("\nNo checkpoint provided. Skipping feature extraction and error analysis.")
        print("Run with --checkpoint to enable feature analysis.")
    
    print(f"\nAnalysis completed!")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
