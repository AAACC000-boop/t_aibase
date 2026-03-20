import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import json
from datetime import datetime
import argparse

import config
from dataset import get_dataloaders, compute_class_distribution
from model import MultiHeadTongueModel, MultiTaskLoss, save_model, export_to_onnx


def compute_metrics(
    predictions: list,
    targets: torch.Tensor,
    num_classes_list: list
):
    all_metrics = []
    
    targets_np = targets.cpu().numpy()
    
    for i, (pred, num_classes) in enumerate(zip(predictions, num_classes_list)):
        target = targets_np[:, i]
        
        valid_mask = target != config.MISSING_LABEL
        
        if valid_mask.sum() == 0:
            all_metrics.append({
                'accuracy': 0.0,
                'f1': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'valid_samples': 0
            })
            continue
        
        pred_valid = pred[valid_mask]
        target_valid = target[valid_mask]
        
        pred_labels = np.argmax(pred_valid, axis=1)
        target_labels = target_valid.astype(int)
        
        metrics = {
            'accuracy': accuracy_score(target_labels, pred_labels),
            'f1': f1_score(target_labels, pred_labels, average='weighted', zero_division=0),
            'precision': precision_score(target_labels, pred_labels, average='weighted', zero_division=0),
            'recall': recall_score(target_labels, pred_labels, average='weighted', zero_division=0),
            'valid_samples': int(valid_mask.sum())
        }
        all_metrics.append(metrics)
    
    return all_metrics


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs):
    model.train()
    total_loss = 0.0
    all_predictions = [[] for _ in range(config.NUM_TASKS)]
    all_targets = []
    
    pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{num_epochs}")
    for images, labels, _ in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        loss = criterion(outputs, labels)
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        
        for i, output in enumerate(outputs):
            all_predictions[i].append(output.detach().cpu().numpy())
        
        all_targets.append(labels.detach().cpu())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_targets = torch.cat(all_targets, dim=0)
    
    metrics = compute_metrics(all_predictions, all_targets, config.NUM_CLASSES_PER_TASK)
    
    return avg_loss, metrics


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_predictions = [[] for _ in range(config.NUM_TASKS)]
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating")
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            for i, output in enumerate(outputs):
                all_predictions[i].append(output.cpu().numpy())
            
            all_targets.append(labels.cpu())
    
    avg_loss = total_loss / len(val_loader)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_targets = torch.cat(all_targets, dim=0)
    
    metrics = compute_metrics(all_predictions, all_targets, config.NUM_CLASSES_PER_TASK)
    
    return avg_loss, metrics


def print_metrics(metrics, title="Metrics"):
    print(f"\n{title}")
    print("-" * 60)
    
    avg_acc = np.mean([m['accuracy'] for m in metrics])
    avg_f1 = np.mean([m['f1'] for m in metrics])
    
    for i, (task_def, m) in enumerate(zip(config.TASK_DEFINITIONS, metrics)):
        print(f"{task_def['name_cn']}: Acc={m['accuracy']:.4f}, F1={m['f1']:.4f}, Samples={m['valid_samples']}")
    
    print(f"\nAverage: Acc={avg_acc:.4f}, F1={avg_f1:.4f}")
    
    return avg_acc, avg_f1


def main():
    parser = argparse.ArgumentParser(description='Train Multi-task Tongue Classification Model')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE, help='Batch size')
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE, help='Learning rate')
    parser.add_argument('--focal_loss', action='store_true', help='Use focal loss')
    parser.add_argument('--focal_gamma', type=float, default=2.0, help='Focal loss gamma')
    parser.add_argument('--no_weighted_sampler', action='store_true', help='Disable weighted sampler')
    parser.add_argument('--no_class_weights', action='store_true', help='Disable class weights')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parser.add_argument('--pretrained', action='store_true', default=True, help='Use pretrained backbone')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    print(f"Model: convnextv2_tiny")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Focal loss: {'Enabled (gamma=' + str(args.focal_gamma) + ')' if args.focal_loss else 'Disabled'}")
    print(f"Weighted sampler: {'Disabled' if args.no_weighted_sampler else 'Enabled'}")
    print(f"Class weights: {'Disabled' if args.no_class_weights else 'Enabled'}")
    print(f"Dropout rate: {args.dropout}")
    print(f"Pretrained: {args.pretrained}")
    print("=" * 60)
    
    train_loader, val_loader, class_weights = get_dataloaders(
        csv_path=str(config.CSV_PATH),
        image_dir=str(config.IMAGE_DIR),
        batch_size=args.batch_size,
        val_split=config.VAL_SPLIT,
        num_workers=config.NUM_WORKERS,
        seed=config.SEED,
        use_weighted_sampler=not args.no_weighted_sampler
    )
    
    if args.no_class_weights:
        class_weights = None
    
    model = MultiHeadTongueModel(
        model_name="convnextv2_tiny",
        pretrained=args.pretrained,
        num_classes_per_task=config.NUM_CLASSES_PER_TASK,
        dropout=args.dropout
    )
    model = model.to(device)
    
    criterion = MultiTaskLoss(
        class_weights=class_weights,
        use_focal_loss=args.focal_loss,
        focal_gamma=args.focal_gamma
    )
    
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY
    )
    
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    best_f1 = 0.0
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': [],
        'val_metrics': [],
        'lr': []
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = config.CHECKPOINT_DIR / f"run_{timestamp}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = checkpoint_dir / "best_model.pth"
    last_checkpoint_path = checkpoint_dir / "last_model.pth"
    
    print(f"\nStarting training for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch + 1}/{args.epochs}, LR: {current_lr:.6f}")
        print("-" * 50)
        
        train_loss, train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch, args.epochs)
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        print(f"\nTrain Loss: {train_loss:.4f}")
        _, avg_train_f1 = print_metrics(train_metrics, "Training Metrics")
        
        print(f"\nVal Loss: {val_loss:.4f}")
        avg_val_acc, avg_val_f1 = print_metrics(val_metrics, "Validation Metrics")
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_metrics'].append(train_metrics)
        history['val_metrics'].append(val_metrics)
        history['lr'].append(current_lr)
        
        save_model(model, optimizer, epoch, avg_val_f1, str(last_checkpoint_path))
        
        if avg_val_f1 > best_f1:
            best_f1 = avg_val_f1
            save_model(model, optimizer, epoch, best_f1, str(best_checkpoint_path))
            print(f"\nNew best model saved! F1: {best_f1:.4f}")
    
    history_path = checkpoint_dir / "training_history.json"
    with open(history_path, 'w', encoding='utf-8') as f:
        serializable_history = {
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            'lr': history['lr'],
            'train_metrics': [[{k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in m.items()} for m in metrics] for metrics in history['train_metrics']],
            'val_metrics': [[{k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in m.items()} for m in metrics] for metrics in history['val_metrics']]
        }
        json.dump(serializable_history, f, ensure_ascii=False, indent=2)
    
    onnx_path = checkpoint_dir / "model.onnx"
    export_to_onnx(model, str(onnx_path), device)
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Best model saved to: {best_checkpoint_path}")
    print(f"Last model saved to: {last_checkpoint_path}")
    print(f"ONNX model exported to: {onnx_path}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    main()
