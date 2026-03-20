import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import timm
import numpy as np

import config


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = 'mean',
        label_smoothing: float = 0.0
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = input.size(-1)
        
        log_probs = F.log_softmax(input, dim=-1)
        probs = torch.exp(log_probs)
        
        if self.label_smoothing > 0:
            smooth_targets = torch.zeros_like(input)
            smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, target.unsqueeze(1), 1.0 - self.label_smoothing)
            ce_loss = -torch.sum(smooth_targets * log_probs, dim=-1)
        else:
            ce_loss = F.nll_loss(log_probs, target, reduction='none', weight=self.alpha)
        
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None and self.label_smoothing == 0:
            alpha_t = self.alpha.gather(0, target)
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MultiTaskCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        class_weights: Optional[List[torch.Tensor]] = None,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1
    ):
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        
        self.class_weights = None
        if class_weights is not None:
            self.class_weights = [w.clone() for w in class_weights]
    
    def forward(
        self,
        predictions: List[torch.Tensor],
        targets: List[torch.Tensor]
    ) -> torch.Tensor:
        total_loss = 0.0
        num_valid_tasks = 0
        
        for i, (pred, target) in enumerate(zip(predictions, targets)):
            valid_mask = target >= 0
            
            if valid_mask.sum() == 0:
                continue
            
            pred_valid = pred[valid_mask]
            target_valid = target[valid_mask]
            
            weight = None
            if self.class_weights is not None and i < len(self.class_weights):
                weight = self.class_weights[i].to(pred.device)
            
            if self.use_focal_loss:
                criterion = FocalLoss(
                    gamma=self.focal_gamma,
                    alpha=weight,
                    label_smoothing=self.label_smoothing
                )
                loss = criterion(pred_valid, target_valid)
            else:
                loss = F.cross_entropy(
                    pred_valid,
                    target_valid,
                    weight=weight,
                    label_smoothing=self.label_smoothing
                )
            
            total_loss += loss
            num_valid_tasks += 1
        
        if num_valid_tasks > 0:
            return total_loss / num_valid_tasks
        else:
            return torch.tensor(0.0, device=predictions[0].device, requires_grad=True)


class MultiHeadTongueModel(nn.Module):
    def __init__(
        self,
        model_name: str = "convnextv2_tiny",
        pretrained: bool = True,
        num_classes_per_task: List[int] = None,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        
        if num_classes_per_task is None:
            num_classes_per_task = config.NUM_CLASSES_PER_TASK
        
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0
        )
        
        in_features = self.backbone.num_features
        
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_features, in_features // 2),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(in_features // 2, num_classes)
            )
            for num_classes in num_classes_per_task
        ])
        
        self.num_tasks = len(num_classes_per_task)
        self.model_name = model_name
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = self.backbone(x)
        features = self.dropout(features)
        
        outputs = [head(features) for head in self.heads]
        
        return outputs
    
    def forward_concat(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.forward(x)
        return torch.cat([F.softmax(o, dim=-1) for o in outputs], dim=-1)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
    
    def export_onnx(
        self,
        output_path: str,
        input_size: tuple = (1, 3, 224, 224),
        opset_version: int = 14,
        simplify: bool = True
    ):
        self.eval()
        
        dummy_input = torch.randn(input_size)
        
        class ONNXWrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
            
            def forward(self, x):
                outputs = self.model(x)
                return torch.cat([F.softmax(o, dim=-1) for o in outputs], dim=-1)
        
        wrapper = ONNXWrapper(self)
        
        torch.onnx.export(
            wrapper,
            dummy_input,
            output_path,
            input_names=[config.ONNX_INPUT_NAME],
            output_names=[config.ONNX_OUTPUT_NAME],
            opset_version=opset_version,
            dynamic_axes={
                config.ONNX_INPUT_NAME: {0: 'batch_size'},
                config.ONNX_OUTPUT_NAME: {0: 'batch_size'}
            },
            do_constant_folding=True,
            export_params=True
        )
        
        print(f"ONNX model exported to: {output_path}")
        
        return output_path


def load_model(
    checkpoint_path: str = None,
    device: str = 'cuda',
    model_name: str = None,
    class_weights: List[torch.Tensor] = None
) -> MultiHeadTongueModel:
    if model_name is None:
        model_name = config.MODEL_NAME
    
    model = MultiHeadTongueModel(
        model_name=model_name,
        pretrained=True if checkpoint_path is None else False,
        num_classes_per_task=config.NUM_CLASSES_PER_TASK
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
    class_weights: List[torch.Tensor] = None,
    distribution: dict = None
):
    save_dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_f1': best_f1,
        'model_name': model.model_name,
        'num_classes_per_task': config.NUM_CLASSES_PER_TASK
    }
    
    if class_weights is not None:
        save_dict['class_weights'] = [w.cpu() for w in class_weights]
    
    if distribution is not None:
        save_dict['distribution'] = distribution
    
    torch.save(save_dict, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")


def create_loss_function(
    class_weights: List[torch.Tensor] = None,
    use_focal_loss: bool = True
) -> MultiTaskCrossEntropyLoss:
    return MultiTaskCrossEntropyLoss(
        class_weights=class_weights,
        use_focal_loss=use_focal_loss,
        focal_gamma=config.FOCAL_LOSS_GAMMA,
        label_smoothing=config.LABEL_SMOOTHING
    )
