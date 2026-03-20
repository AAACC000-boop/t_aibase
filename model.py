import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict
import timm
import numpy as np

import config


class MultiHeadTongueModel(nn.Module):
    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        pretrained: bool = True,
        num_classes_per_task: List[int] = None,
        drop_rate: float = 0.1
    ):
        super().__init__()
        
        if num_classes_per_task is None:
            num_classes_per_task = config.NUM_CLASSES_PER_TASK
        
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=drop_rate
        )
        
        in_features = self.backbone.num_features
        
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(drop_rate),
                nn.Linear(in_features, num_classes)
            )
            for num_classes in num_classes_per_task
        ])
        
        self.num_tasks = len(num_classes_per_task)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = self.backbone(x)
        outputs = [head(features) for head in self.heads]
        return outputs
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MultiTaskCrossEntropyLoss(nn.Module):
    """
    多任务交叉熵损失函数，支持：
    1. 缺失标签（使用 ignore_index 忽略）
    2. 类别权重（处理长尾分布）
    3. 标签平滑
    4. Focal Loss（处理难分样本）
    """
    def __init__(
        self,
        num_classes_per_task: List[int] = None,
        class_weights: Optional[List[torch.Tensor]] = None,
        label_smoothing: float = config.LABEL_SMOOTHING,
        use_focal: bool = False,
        focal_gamma: float = config.FOCAL_LOSS_GAMMA,
        focal_alpha: float = config.FOCAL_LOSS_ALPHA,
        device: str = 'cuda'
    ):
        super().__init__()
        
        if num_classes_per_task is None:
            num_classes_per_task = config.NUM_CLASSES_PER_TASK
        
        self.num_tasks = len(num_classes_per_task)
        self.label_smoothing = label_smoothing
        self.use_focal = use_focal
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.device = device
        
        # 初始化每个任务的损失函数
        self.criteria = nn.ModuleList()
        for i, num_classes in enumerate(num_classes_per_task):
            weight = None
            if class_weights is not None and i < len(class_weights):
                weight = class_weights[i].to(device)
            
            criterion = nn.CrossEntropyLoss(
                weight=weight,
                ignore_index=-1,
                label_smoothing=label_smoothing,
                reduction='none'
            )
            self.criteria.append(criterion)
    
    def forward(
        self,
        predictions: List[torch.Tensor],
        targets: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Args:
            predictions: List of logits tensors, each shape [B, num_classes]
            targets: List of label indices, each shape [B] or [B, num_classes] (one-hot)
        """
        total_loss = 0.0
        num_valid_tasks = 0
        
        for i, (pred, target) in enumerate(zip(predictions, targets)):
            # 转换 one-hot 到类别索引
            if target.dim() > 1 and target.shape[1] > 1:
                # One-hot 编码，转换为类别索引
                valid_mask = target.sum(dim=1) > 0
                target_indices = torch.full((target.shape[0],), -1, dtype=torch.long, device=target.device)
                target_indices[valid_mask] = target[valid_mask].argmax(dim=1)
            else:
                # 已经是类别索引
                target_indices = target.long()
                valid_mask = target_indices >= 0
            
            if valid_mask.sum() == 0:
                continue
            
            # 计算每个样本的损失
            loss = self.criteria[i](pred, target_indices)
            
            # 应用 Focal Loss（可选）
            if self.use_focal:
                probs = F.softmax(pred, dim=1)
                target_probs = probs.gather(1, target_indices.unsqueeze(1).clamp(min=0)).squeeze(1)
                focal_weight = (1 - target_probs) ** self.focal_gamma
                loss = loss * focal_weight
            
            # 只对有效样本求平均
            loss = loss[valid_mask].mean()
            
            total_loss += loss
            num_valid_tasks += 1
        
        if num_valid_tasks > 0:
            return total_loss / num_valid_tasks
        else:
            return torch.tensor(0.0, device=predictions[0].device)


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    def __init__(
        self,
        alpha: float = config.FOCAL_LOSS_ALPHA,
        gamma: float = config.FOCAL_LOSS_GAMMA,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=-1)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def compute_class_weights(
    df,
    label_cols,
    num_classes_per_task: List[int],
    smoothing: float = config.CLASS_WEIGHT_SMOOTHING
) -> List[torch.Tensor]:
    """
    计算每个任务的类别权重，用于处理长尾分布
    
    Args:
        df: DataFrame containing labels
        label_cols: List of label column names
        num_classes_per_task: List of number of classes per task
        smoothing: Smoothing factor to prevent extreme weights
    
    Returns:
        List of weight tensors for each task
    """
    import pandas as pd
    
    class_weights = []
    
    for i, col in enumerate(label_cols):
        num_classes = num_classes_per_task[i]
        
        # 统计有效标签
        valid_labels = df[col][df[col] != config.MISSING_LABEL]
        valid_labels = valid_labels.dropna()
        
        if len(valid_labels) == 0:
            # 如果没有有效标签，使用均匀权重
            weights = torch.ones(num_classes)
            class_weights.append(weights)
            continue
        
        # 计算每个类别的样本数
        class_counts = valid_labels.value_counts().sort_index()
        
        # 确保所有类别都有计数
        counts = np.array([class_counts.get(j, 0) for j in range(num_classes)])
        
        # 应用平滑
        counts = counts + smoothing * counts.sum()
        
        # 计算权重（逆频率归一化）
        weights = 1.0 / counts
        weights = weights / weights.sum() * num_classes
        
        class_weights.append(torch.tensor(weights, dtype=torch.float32))
        
        # 打印统计信息
        task_name = config.TASK_DEFINITIONS[i]['name_cn']
        print(f"  {task_name}: {dict(zip(range(num_classes), counts))}")
        print(f"    Weights: {weights.round(4)}")
    
    return class_weights


def compute_sample_weights(
    df,
    label_cols,
    num_classes_per_task: List[int],
    task_weights: Optional[List[float]] = None
) -> torch.Tensor:
    """
    计算每个样本的权重，用于 WeightedRandomSampler
    基于样本在所有任务中的稀有度综合计算
    
    Args:
        df: DataFrame containing labels
        label_cols: List of label column names
        num_classes_per_task: List of number of classes per task
        task_weights: Optional weights for each task (default: equal weight)
    
    Returns:
        Tensor of sample weights
    """
    import pandas as pd
    
    n_samples = len(df)
    sample_weights = np.ones(n_samples)
    
    if task_weights is None:
        task_weights = [1.0] * len(label_cols)
    
    for task_idx, col in enumerate(label_cols):
        num_classes = num_classes_per_task[task_idx]
        
        # 统计有效标签的类别分布
        valid_mask = (df[col] != config.MISSING_LABEL) & df[col].notna()
        valid_labels = df.loc[valid_mask, col].astype(int)
        
        if len(valid_labels) == 0:
            continue
        
        # 计算类别频率
        class_counts = valid_labels.value_counts()
        total_valid = len(valid_labels)
        
        # 为每个样本计算权重
        for idx in range(n_samples):
            if not valid_mask.iloc[idx]:
                # 缺失标签的样本给予中等权重
                sample_weights[idx] *= 0.5
            else:
                label = int(df.iloc[idx][col])
                if label in class_counts:
                    # 稀有类别获得更高权重
                    freq = class_counts[label] / total_valid
                    sample_weights[idx] *= (1.0 / (freq + 1e-6)) ** task_weights[task_idx]
    
    # 归一化
    sample_weights = sample_weights / sample_weights.sum() * n_samples
    
    return torch.tensor(sample_weights, dtype=torch.float32)


def load_model(
    checkpoint_path: str = None,
    device: str = 'cuda',
    model_name: str = config.MODEL_NAME,
    num_classes_per_task: List[int] = None
) -> MultiHeadTongueModel:
    """Load model from checkpoint"""
    if num_classes_per_task is None:
        num_classes_per_task = config.NUM_CLASSES_PER_TASK
    
    model = MultiHeadTongueModel(
        model_name=model_name,
        pretrained=False,
        num_classes_per_task=num_classes_per_task
    )
    
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    model = model.to(device)
    return model


def save_model(
    model: MultiHeadTongueModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_f1: float,
    checkpoint_path: str,
    class_weights: Optional[List[torch.Tensor]] = None
):
    """Save model checkpoint"""
    save_dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_f1': best_f1,
        'model_name': config.MODEL_NAME,
        'num_classes_per_task': config.NUM_CLASSES_PER_TASK
    }
    
    if class_weights is not None:
        save_dict['class_weights'] = [w.cpu() for w in class_weights]
    
    torch.save(save_dict, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")


def export_to_onnx(
    model: MultiHeadTongueModel,
    output_path: str,
    input_size: tuple = (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE),
    device: str = 'cuda'
):
    """
    导出模型为 ONNX 格式
    
    Args:
        model: PyTorch model
        output_path: Path to save ONNX model
        input_size: Input tensor size (batch, channels, height, width)
        device: Device to use
    """
    model.eval()
    model = model.to(device)
    
    # 创建 dummy input
    dummy_input = torch.randn(input_size).to(device)
    
    # 定义输出名称
    output_names = [f"output_task_{i}" for i in range(model.num_tasks)]
    
    # 导出
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=output_names,
        dynamic_axes={
            'input': {0: 'batch_size'},
            **{name: {0: 'batch_size'} for name in output_names}
        },
        opset_version=11,
        do_constant_folding=True
    )
    
    print(f"ONNX model exported to: {output_path}")
    
    # 验证导出的模型
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model validation passed!")
    except ImportError:
        print("onnx package not installed, skipping validation")
    except Exception as e:
        print(f"ONNX validation warning: {e}")


def get_model_info(model: MultiHeadTongueModel) -> Dict:
    """获取模型信息"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    info = {
        'model_name': config.MODEL_NAME,
        'num_tasks': model.num_tasks,
        'num_classes_per_task': config.NUM_CLASSES_PER_TASK,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'backbone_features': model.backbone.num_features
    }
    
    return info
