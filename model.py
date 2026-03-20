import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import timm

import config


class MultiHeadTongueModel(nn.Module):
    def __init__(
        self,
        model_name: str = "convnextv2_tiny",
        pretrained: bool = True,
        num_classes_per_task: List[int] = None,
        dropout: float = 0.5
    ):
        super().__init__()
        
        if num_classes_per_task is None:
            num_classes_per_task = config.NUM_CLASSES_PER_TASK
        
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=dropout
        )
        
        in_features = self.backbone.num_features
        
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes)
            ) for num_classes in num_classes_per_task
        ])
        
        self.num_tasks = len(num_classes_per_task)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = self.backbone(x)
        
        outputs = [head(features) for head in self.heads]
        
        return outputs
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        class_weights: Optional[List[torch.Tensor]] = None,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0
    ):
        super().__init__()
        self.class_weights = class_weights
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma
        self.num_tasks = config.NUM_TASKS
    
    def forward(
        self,
        predictions: List[torch.Tensor],
        targets: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        total_loss = 0.0
        num_valid_tasks = 0
        
        for task_idx in range(self.num_tasks):
            pred = predictions[task_idx]
            target = targets[:, task_idx]
            
            valid_mask = target != config.MISSING_LABEL
            valid_count = valid_mask.sum()
            
            if valid_count == 0:
                continue
            
            pred_valid = pred[valid_mask]
            target_valid = target[valid_mask].long()
            
            weight = None
            if self.class_weights is not None and self.class_weights[task_idx] is not None:
                weight = self.class_weights[task_idx].to(pred.device)
            
            if self.use_focal_loss:
                loss = self.focal_loss(pred_valid, target_valid, weight, self.focal_gamma)
            else:
                loss = F.cross_entropy(pred_valid, target_valid, weight=weight, reduction='none')
            
            if reduction == 'mean':
                loss = loss.mean()
            elif reduction == 'sum':
                loss = loss.sum()
            
            total_loss += loss
            num_valid_tasks += 1
        
        if num_valid_tasks > 0:
            return total_loss / num_valid_tasks
        else:
            return torch.tensor(0.0, device=predictions[0].device, requires_grad=True)
    
    @staticmethod
    def focal_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0
    ) -> torch.Tensor:
        log_probs = F.log_softmax(pred, dim=1)
        probs = torch.exp(log_probs)
        
        target_one_hot = F.one_hot(target, num_classes=pred.size(1)).float()
        
        pt = torch.sum(probs * target_one_hot, dim=1)
        log_pt = torch.sum(log_probs * target_one_hot, dim=1)
        
        focal_weight = (1 - pt) ** gamma
        
        if weight is not None:
            class_weight = weight[target]
            focal_weight = focal_weight * class_weight
        
        loss = -focal_weight * log_pt
        
        return loss


def load_model(
    checkpoint_path: str = None,
    device: str = 'cuda',
    model_name: str = "convnextv2_tiny"
) -> MultiHeadTongueModel:
    model = MultiHeadTongueModel(model_name=model_name, pretrained=False)
    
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
    checkpoint_path: str
):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_f1': best_f1
    }, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")


def export_to_onnx(
    model: MultiHeadTongueModel,
    output_path: str,
    device: str = 'cuda',
    opset_version: int = 13
):
    model.eval()
    
    dummy_input = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=[f'output_{i}' for i in range(config.NUM_TASKS)],
        dynamic_axes={
            'input': {0: 'batch_size'},
            **{f'output_{i}': {0: 'batch_size'} for i in range(config.NUM_TASKS)}
        }
    )
    
    print(f"Model exported to ONNX: {output_path}")
