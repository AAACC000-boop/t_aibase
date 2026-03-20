import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import json
from datetime import datetime
import argparse

import config
from dataset import get_dataloaders
from model import MultiHeadTongueModel, create_loss_function, save_model


def compute_metrics(predictions: list, targets: list, num_classes_list: list):
    all_metrics = []
    
    for i, (pred, target, num_classes) in enumerate(zip(predictions, targets, num_classes_list)):
        valid_mask = target >= 0
        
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
        target_labels = target_valid
        
        metrics = {
            'accuracy': accuracy_score(target_labels, pred_labels),
            'f1': f1_score(target_labels, pred_labels, average='weighted', zero_division=0),
            'f1_macro': f1_score(target_labels, pred_labels, average='macro', zero_division=0),
            'precision': precision_score(target_labels, pred_labels, average='weighted', zero_division=0),
            'recall': recall_score(target_labels, pred_labels, average='weighted', zero_division=0),
            'valid_samples': int(valid_mask.sum())
        }
        all_metrics.append(metrics)
    
    return all_metrics


def train_epoch(model, train_loader, criterion, optimizer, device, scheduler=None):
    model.train()
    total_loss = 0.0
    all_predictions = [[] for _ in range(config.NUM_TASKS)]
    all_targets = [[] for _ in range(config.NUM_TASKS)]
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels, _ in pbar:
        images = images.to(device)
        labels = [label.to(device) for label in labels]
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        loss = criterion(outputs, labels)
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
        
        for i, (output, label) in enumerate(zip(outputs, labels)):
            all_predictions[i].append(output.detach().cpu().numpy())
            all_targets[i].append(label.detach().cpu().numpy())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_targets = [np.concatenate(t, axis=0) for t in all_targets]
    
    metrics = compute_metrics(all_predictions, all_targets, config.NUM_CLASSES_PER_TASK)
    
    return avg_loss, metrics


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_predictions = [[] for _ in range(config.NUM_TASKS)]
    all_targets = [[] for _ in range(config.NUM_TASKS)]
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating")
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = [label.to(device) for label in labels]
            
            outputs = model(images)
            
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            for i, (output, label) in enumerate(zip(outputs, labels)):
                all_predictions[i].append(output.cpu().numpy())
                all_targets[i].append(label.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_targets = [np.concatenate(t, axis=0) for t in all_targets]
    
    metrics = compute_metrics(all_predictions, all_targets, config.NUM_CLASSES_PER_TASK)
    
    return avg_loss, metrics


def print_epoch_summary(epoch, num_epochs, train_loss, val_loss, train_metrics, val_metrics):
    print(f"\nEpoch {epoch + 1}/{num_epochs}")
    print("-" * 60)
    
    avg_train_f1 = np.mean([m['f1'] for m in train_metrics])
    avg_val_f1 = np.mean([m['f1'] for m in val_metrics])
    avg_train_acc = np.mean([m['accuracy'] for m in train_metrics])
    avg_val_acc = np.mean([m['accuracy'] for m in val_metrics])
    avg_train_f1_macro = np.mean([m['f1_macro'] for m in train_metrics])
    avg_val_f1_macro = np.mean([m['f1_macro'] for m in val_metrics])
    
    print(f"Train Loss: {train_loss:.4f}, Acc: {avg_train_acc:.4f}, F1: {avg_train_f1:.4f}, F1-macro: {avg_train_f1_macro:.4f}")
    print(f"Val Loss:   {val_loss:.4f}, Acc: {avg_val_acc:.4f}, F1: {avg_val_f1:.4f}, F1-macro: {avg_val_f1_macro:.4f}")
    
    print("\nPer-task validation metrics:")
    for i, (task_def, metrics) in enumerate(zip(config.TASK_DEFINITIONS, val_metrics)):
        print(f"  {task_def['name_cn']:8s}: Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}, F1-macro={metrics['f1_macro']:.4f}, N={metrics['valid_samples']}")
    
    return avg_val_f1, avg_val_f1_macro


def main():
    parser = argparse.ArgumentParser(description='Train Multi-Task Tongue Classification Model')
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE, help='Batch size')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE, help='Learning rate')
    parser.add_argument('--model-name', type=str, default=config.MODEL_NAME, help='Model backbone name')
    parser.add_argument('--no-class-weights', action='store_true', help='Disable class weights')
    parser.add_argument('--no-weighted-sampler', action='store_true', help='Disable weighted sampler')
    parser.add_argument('--no-focal-loss', action='store_true', help='Use standard CE loss instead of focal loss')
    parser.add_argument('--seed', type=int, default=config.SEED, help='Random seed')
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Model: {args.model_name}")
    
    train_loader, val_loader, class_weights, distribution = get_dataloaders(
        csv_path=str(config.CSV_PATH),
        image_dir=str(config.IMAGE_DIR),
        batch_size=args.batch_size,
        val_split=config.VAL_SPLIT,
        num_workers=config.NUM_WORKERS,
        seed=args.seed,
        use_class_weights=not args.no_class_weights,
        use_weighted_sampler=not args.no_weighted_sampler
    )
    
    model = MultiHeadTongueModel(
        model_name=args.model_name,
        pretrained=True,
        num_classes_per_task=config.NUM_CLASSES_PER_TASK
    )
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    criterion = create_loss_function(
        class_weights=class_weights if not args.no_class_weights else None,
        use_focal_loss=not args.no_focal_loss
    )
    
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY
    )
    
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    best_f1 = 0.0
    best_f1_macro = 0.0
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': [],
        'val_metrics': [],
        'lr': []
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = config.CHECKPOINT_DIR / f"best_model_{args.model_name}_{timestamp}.pth"
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Class weights: {'Enabled' if not args.no_class_weights else 'Disabled'}")
    print(f"Weighted sampler: {'Enabled' if not args.no_weighted_sampler else 'Disabled'}")
    print(f"Focal loss: {'Enabled' if not args.no_focal_loss else 'Disabled'}")
    
    for epoch in range(args.epochs):
        train_loss, train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        avg_val_f1, avg_val_f1_macro = print_epoch_summary(
            epoch, args.epochs, train_loss, val_loss, train_metrics, val_metrics
        )
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_metrics'].append(train_metrics)
        history['val_metrics'].append(val_metrics)
        history['lr'].append(current_lr)
        
        if avg_val_f1 > best_f1:
            best_f1 = avg_val_f1
            best_f1_macro = avg_val_f1_macro
            save_model(
                model, optimizer, epoch, best_f1, str(checkpoint_path),
                class_weights=class_weights,
                distribution=distribution
            )
            print(f"New best F1: {best_f1:.4f} (F1-macro: {best_f1_macro:.4f})")
    
    history_path = config.OUTPUT_DIR / f"training_history_{timestamp}.json"
    with open(history_path, 'w', encoding='utf-8') as f:
        serializable_history = {
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            'lr': history['lr'],
            'train_metrics': [[{k: float(v) if isinstance(v, (int, float)) else v for k, v in m.items()} for m in metrics] for metrics in history['train_metrics']],
            'val_metrics': [[{k: float(v) if isinstance(v, (int, float)) else v for k, v in m.items()} for m in metrics] for metrics in history['val_metrics']],
            'config': {
                'model_name': args.model_name,
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'learning_rate': args.lr,
                'use_class_weights': not args.no_class_weights,
                'use_weighted_sampler': not args.no_weighted_sampler,
                'use_focal_loss': not args.no_focal_loss
            }
        }
        json.dump(serializable_history, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"{'='*60}")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Best validation F1-macro: {best_f1_macro:.4f}")
    print(f"Best model saved to: {checkpoint_path}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    main()
