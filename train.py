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
from dataset import get_dataloaders, read_csv_with_encoding, analyze_class_distribution
from model import (
    MultiHeadTongueModel, 
    MultiTaskCrossEntropyLoss, 
    compute_class_weights,
    save_model,
    get_model_info
)


def compute_metrics(predictions: list, targets: list, num_classes_list: list):
    """
    计算多任务分类指标
    
    Args:
        predictions: List of prediction arrays [num_samples, num_classes]
        targets: List of target arrays [num_samples] (class indices)
        num_classes_list: List of number of classes per task
    """
    all_metrics = []
    
    for i, (pred, target, num_classes) in enumerate(zip(predictions, targets, num_classes_list)):
        # 处理缺失标签 (-1)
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
        
        metrics = {
            'accuracy': accuracy_score(target_valid, pred_labels),
            'f1': f1_score(target_valid, pred_labels, average='weighted', zero_division=0),
            'precision': precision_score(target_valid, pred_labels, average='weighted', zero_division=0),
            'recall': recall_score(target_valid, pred_labels, average='weighted', zero_division=0),
            'valid_samples': int(valid_mask.sum())
        }
        
        # 计算每个类别的F1
        per_class_f1 = f1_score(target_valid, pred_labels, average=None, zero_division=0, labels=list(range(num_classes)))
        metrics['per_class_f1'] = per_class_f1.tolist()
        
        all_metrics.append(metrics)
    
    return all_metrics


def train_epoch(model, train_loader, criterion, optimizer, device, scheduler=None):
    """训练一个epoch"""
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
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        if scheduler is not None and isinstance(scheduler, OneCycleLR):
            scheduler.step()
        
        total_loss += loss.item()
        
        for i, (output, label) in enumerate(zip(outputs, labels)):
            all_predictions[i].append(output.detach().cpu().numpy())
            all_targets[i].append(label.detach().cpu().numpy())
        
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{current_lr:.2e}'})
    
    avg_loss = total_loss / len(train_loader)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_targets = [np.concatenate(t, axis=0) for t in all_targets]
    
    metrics = compute_metrics(all_predictions, all_targets, config.NUM_CLASSES_PER_TASK)
    
    return avg_loss, metrics


def validate(model, val_loader, criterion, device):
    """验证"""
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
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(val_loader)
    
    all_predictions = [np.concatenate(p, axis=0) for p in all_predictions]
    all_targets = [np.concatenate(t, axis=0) for t in all_targets]
    
    metrics = compute_metrics(all_predictions, all_targets, config.NUM_CLASSES_PER_TASK)
    
    return avg_loss, metrics


def print_metrics_table(metrics, split='Validation'):
    """打印格式化的指标表格"""
    print(f"\n{split} Metrics:")
    print("-" * 80)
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
    avg_acc = np.mean([m['accuracy'] for m in metrics])
    avg_f1 = np.mean([m['f1'] for m in metrics])
    avg_prec = np.mean([m['precision'] for m in metrics])
    avg_rec = np.mean([m['recall'] for m in metrics])
    print(f"{'Average':<20} {avg_acc:>10.4f} {avg_f1:>10.4f} {avg_prec:>10.4f} {avg_rec:>10.4f}")
    print("-" * 80)


def main(args):
    # 设置随机种子
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 分析类别分布
    if args.analyze_distribution:
        print("\nAnalyzing class distribution...")
        analyze_class_distribution(str(config.CSV_PATH))
    
    # 读取数据以计算类别权重
    print("\nLoading data and computing class weights...")
    df = read_csv_with_encoding(str(config.CSV_PATH))
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    # 计算类别权重
    class_weights = None
    if config.USE_CLASS_WEIGHTS:
        print("\nComputing class weights for each task:")
        class_weights = compute_class_weights(
            df, label_cols, config.NUM_CLASSES_PER_TASK
        )
    
    # 创建数据加载器
    train_loader, val_loader = get_dataloaders(
        csv_path=str(config.CSV_PATH),
        image_dir=str(config.IMAGE_DIR),
        batch_size=config.BATCH_SIZE,
        val_split=config.VAL_SPLIT,
        num_workers=config.NUM_WORKERS,
        seed=config.SEED,
        use_weighted_sampler=config.USE_WEIGHTED_SAMPLER
    )
    
    # 创建模型
    print(f"\nCreating model: {config.MODEL_NAME}")
    model = MultiHeadTongueModel(
        model_name=config.MODEL_NAME,
        pretrained=True,
        num_classes_per_task=config.NUM_CLASSES_PER_TASK,
        drop_rate=0.1
    )
    model = model.to(device)
    
    # 打印模型信息
    model_info = get_model_info(model)
    print(f"\nModel Information:")
    print(f"  Backbone: {model_info['model_name']}")
    print(f"  Number of tasks: {model_info['num_tasks']}")
    print(f"  Total parameters: {model_info['total_parameters']:,}")
    print(f"  Trainable parameters: {model_info['trainable_parameters']:,}")
    
    # 创建损失函数
    criterion = MultiTaskCrossEntropyLoss(
        num_classes_per_task=config.NUM_CLASSES_PER_TASK,
        class_weights=class_weights,
        label_smoothing=config.LABEL_SMOOTHING,
        use_focal=args.use_focal,
        device=str(device)
    )
    
    # 创建优化器
    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # 学习率调度器
    if args.use_onecycle:
        scheduler = OneCycleLR(
            optimizer,
            max_lr=config.LEARNING_RATE * 10,
            epochs=config.NUM_EPOCHS,
            steps_per_epoch=len(train_loader),
            pct_start=0.3
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS, eta_min=1e-6)
    
    # 训练历史
    best_f1 = 0.0
    best_epoch = 0
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': [],
        'val_metrics': [],
        'learning_rates': []
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = config.CHECKPOINT_DIR / f"best_model_{timestamp}.pth"
    latest_checkpoint_path = config.CHECKPOINT_DIR / f"latest_model_{timestamp}.pth"
    
    print(f"\nStarting training for {config.NUM_EPOCHS} epochs...")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Class weights: {'Enabled' if config.USE_CLASS_WEIGHTS else 'Disabled'}")
    print(f"Weighted sampler: {'Enabled' if config.USE_WEIGHTED_SAMPLER else 'Disabled'}")
    print(f"Label smoothing: {config.LABEL_SMOOTHING}")
    print(f"Focal loss: {'Enabled' if args.use_focal else 'Disabled'}")
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{config.NUM_EPOCHS}")
        print("=" * 80)
        
        # 训练
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            scheduler if isinstance(scheduler, OneCycleLR) else None
        )
        
        # 验证
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        if not isinstance(scheduler, OneCycleLR):
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rates'].append(current_lr)
        
        # 打印指标
        print_metrics_table(train_metrics, 'Training')
        print_metrics_table(val_metrics, 'Validation')
        
        # 计算平均指标
        avg_train_f1 = np.mean([m['f1'] for m in train_metrics])
        avg_val_f1 = np.mean([m['f1'] for m in val_metrics])
        
        # 保存历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_metrics'].append(train_metrics)
        history['val_metrics'].append(val_metrics)
        
        # 保存最佳模型
        if avg_val_f1 > best_f1:
            best_f1 = avg_val_f1
            best_epoch = epoch + 1
            save_model(model, optimizer, epoch, best_f1, str(checkpoint_path), class_weights)
            print(f"\n*** New best F1: {best_f1:.4f} at epoch {best_epoch} ***")
        
        # 保存最新模型
        save_model(model, optimizer, epoch, avg_val_f1, str(latest_checkpoint_path), class_weights)
    
    # 保存训练历史
    history_path = config.OUTPUT_DIR / f"training_history_{timestamp}.json"
    with open(history_path, 'w', encoding='utf-8') as f:
        serializable_history = {
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            'learning_rates': history['learning_rates'],
            'train_metrics': [[{k: float(v) if not isinstance(v, list) else v 
                               for k, v in m.items()} for m in metrics] 
                              for metrics in history['train_metrics']],
            'val_metrics': [[{k: float(v) if not isinstance(v, list) else v 
                              for k, v in m.items()} for m in metrics] 
                            for metrics in history['val_metrics']],
            'best_f1': best_f1,
            'best_epoch': best_epoch,
            'config': {
                'model_name': config.MODEL_NAME,
                'batch_size': config.BATCH_SIZE,
                'learning_rate': config.LEARNING_RATE,
                'num_epochs': config.NUM_EPOCHS,
                'use_class_weights': config.USE_CLASS_WEIGHTS,
                'use_weighted_sampler': config.USE_WEIGHTED_SAMPLER,
                'label_smoothing': config.LABEL_SMOOTHING
            }
        }
        json.dump(serializable_history, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'=' * 80}")
    print(f"Training completed!")
    print(f"Best validation F1: {best_f1:.4f} at epoch {best_epoch}")
    print(f"Best model saved to: {checkpoint_path}")
    print(f"Latest model saved to: {latest_checkpoint_path}")
    print(f"Training history saved to: {history_path}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train multi-task tongue diagnosis model')
    parser.add_argument('--analyze-distribution', action='store_true',
                        help='Analyze class distribution before training')
    parser.add_argument('--use-focal', action='store_true',
                        help='Use focal loss for hard example mining')
    parser.add_argument('--use-onecycle', action='store_true',
                        help='Use OneCycleLR scheduler instead of CosineAnnealingLR')
    
    args = parser.parse_args()
    main(args)
