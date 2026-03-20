import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageStat
from typing import List, Tuple, Optional, Dict, Union
import numpy as np
from collections import Counter
import cv2

import config


def read_csv_with_encoding(csv_path: str, encodings: List[str] = None) -> pd.DataFrame:
    if encodings is None:
        encodings = config.CSV_ENCODINGS
    
    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            print(f"Successfully read CSV with encoding: {encoding}")
            return df
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"Error with encoding {encoding}: {e}")
            continue
    
    raise ValueError(f"Failed to read CSV file with any of the encodings: {encodings}")


class MedicalImagePreprocessing:
    @staticmethod
    def white_balance(img: Image.Image) -> Image.Image:
        img_array = np.array(img)
        result = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        avg_a = np.average(result[:, :, 1])
        avg_b = np.average(result[:, :, 2])
        result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0))
        result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0))
        result = cv2.cvtColor(result, cv2.COLOR_LAB2RGB)
        return Image.fromarray(result)
    
    @staticmethod
    def brightness_normalize(img: Image.Image, target_mean: float = 128.0) -> Image.Image:
        stat = ImageStat.Stat(img)
        current_mean = stat.mean[0]
        
        if current_mean > 0:
            factor = target_mean / current_mean
            factor = max(0.5, min(2.0, factor))
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(factor)
        
        return img
    
    @staticmethod
    def contrast_enhance(img: Image.Image, factor: float = 1.2) -> Image.Image:
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)
    
    @staticmethod
    def apply_medical_preprocessing(img: Image.Image) -> Image.Image:
        if config.WHITE_BALANCE:
            img = MedicalImagePreprocessing.white_balance(img)
        
        if config.BRIGHTNESS_NORMALIZE:
            img = MedicalImagePreprocessing.brightness_normalize(img)
        
        if config.CONTRAST_ENHANCE:
            img = MedicalImagePreprocessing.contrast_enhance(img)
        
        return img


class TongueDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        transform: Optional[transforms.Compose] = None,
        is_train: bool = True,
        use_medical_preprocessing: bool = True
    ):
        self.df = read_csv_with_encoding(csv_path)
        self.image_dir = image_dir
        self.transform = transform
        self.is_train = is_train
        self.use_medical_preprocessing = use_medical_preprocessing
        
        self.image_col = self.df.columns[0]
        self.label_cols = self.df.columns[1:1 + config.NUM_TASKS]
        
        self._validate_data()
    
    def _validate_data(self):
        valid_indices = []
        for idx in range(len(self.df)):
            img_name = self.df.iloc[idx, 0]
            img_path = os.path.join(self.image_dir, img_name)
            if os.path.exists(img_path):
                valid_indices.append(idx)
        
        if len(valid_indices) < len(self.df):
            print(f"Warning: {len(self.df) - len(valid_indices)} images not found")
            self.df = self.df.iloc[valid_indices].reset_index(drop=True)
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[torch.Tensor], str]:
        row = self.df.iloc[idx]
        img_name = row[self.image_col]
        img_path = os.path.join(self.image_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        
        if self.use_medical_preprocessing and config.USE_MEDICAL_PREPROCESSING:
            image = MedicalImagePreprocessing.apply_medical_preprocessing(image)
        
        if self.transform:
            image = self.transform(image)
        
        labels = []
        for i, col in enumerate(self.label_cols):
            label_val = row[col]
            num_classes = config.NUM_CLASSES_PER_TASK[i]
            
            if pd.isna(label_val) or label_val == config.MISSING_LABEL:
                label_tensor = torch.tensor(-1, dtype=torch.long)
            else:
                label_int = int(label_val)
                if 0 <= label_int < num_classes:
                    label_tensor = torch.tensor(label_int, dtype=torch.long)
                else:
                    label_tensor = torch.tensor(-1, dtype=torch.long)
            
            labels.append(label_tensor)
        
        return image, labels, img_name


class TongueDatasetFromDF(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        transform: Optional[transforms.Compose] = None,
        is_train: bool = True,
        use_medical_preprocessing: bool = True
    ):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform
        self.is_train = is_train
        self.use_medical_preprocessing = use_medical_preprocessing
        
        self.image_col = self.df.columns[0]
        self.label_cols = self.df.columns[1:1 + config.NUM_TASKS]
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[torch.Tensor], str]:
        row = self.df.iloc[idx]
        img_name = row[self.image_col]
        img_path = os.path.join(self.image_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        
        if self.use_medical_preprocessing and config.USE_MEDICAL_PREPROCESSING:
            image = MedicalImagePreprocessing.apply_medical_preprocessing(image)
        
        if self.transform:
            image = self.transform(image)
        
        labels = []
        for i, col in enumerate(self.label_cols):
            label_val = row[col]
            num_classes = config.NUM_CLASSES_PER_TASK[i]
            
            if pd.isna(label_val) or label_val == config.MISSING_LABEL:
                label_tensor = torch.tensor(-1, dtype=torch.long)
            else:
                label_int = int(label_val)
                if 0 <= label_int < num_classes:
                    label_tensor = torch.tensor(label_int, dtype=torch.long)
                else:
                    label_tensor = torch.tensor(-1, dtype=torch.long)
            
            labels.append(label_tensor)
        
        return image, labels, img_name


def get_transforms(is_train: bool = True) -> transforms.Compose:
    if is_train:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=config.AUGMENTATION_PROBABILITY * 0.5),
            transforms.RandomRotation(config.RANDOM_ROTATION_DEG),
            transforms.ColorJitter(
                brightness=config.COLOR_JITTER_BRIGHTNESS,
                contrast=config.COLOR_JITTER_CONTRAST,
                saturation=config.COLOR_JITTER_SATURATION,
                hue=config.COLOR_JITTER_HUE
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
        ])


def compute_class_weights(df: pd.DataFrame, label_cols: List[str], mode: str = 'inverse_freq') -> List[torch.Tensor]:
    class_weights_list = []
    
    for i, col in enumerate(label_cols):
        valid_labels = df[col][df[col] != config.MISSING_LABEL]
        valid_labels = valid_labels.dropna()
        
        num_classes = config.NUM_CLASSES_PER_TASK[i]
        
        if len(valid_labels) == 0:
            weights = torch.ones(num_classes, dtype=torch.float32)
            class_weights_list.append(weights)
            continue
        
        label_counts = valid_labels.value_counts().to_dict()
        
        total_samples = len(valid_labels)
        
        weights = []
        for class_idx in range(num_classes):
            count = label_counts.get(class_idx, 1)
            
            if mode == 'inverse_freq':
                weight = total_samples / (num_classes * count)
            elif mode == 'inverse_sqrt':
                weight = 1.0 / np.sqrt(count)
            elif mode == 'effective':
                beta = 0.9999
                effective_num = 1.0 - np.power(beta, count)
                weight = (1.0 - beta) / effective_num
            else:
                weight = 1.0
            
            weights.append(weight)
        
        weights = torch.tensor(weights, dtype=torch.float32)
        weights = weights / weights.sum() * num_classes
        
        class_weights_list.append(weights)
    
    return class_weights_list


def compute_sample_weights(df: pd.DataFrame, label_cols: List[str], aggregation: str = 'max') -> torch.Tensor:
    sample_weights = []
    
    for idx in range(len(df)):
        row = df.iloc[idx]
        task_weights = []
        
        for i, col in enumerate(label_cols):
            label_val = row[col]
            
            if pd.isna(label_val) or label_val == config.MISSING_LABEL:
                continue
            
            label_int = int(label_val)
            num_classes = config.NUM_CLASSES_PER_TASK[i]
            
            if 0 <= label_int < num_classes:
                valid_labels = df[col][df[col] != config.MISSING_LABEL].dropna()
                label_counts = valid_labels.value_counts().to_dict()
                count = label_counts.get(label_int, 1)
                
                weight = 1.0 / count
                task_weights.append(weight)
        
        if len(task_weights) == 0:
            sample_weights.append(1.0)
        elif aggregation == 'max':
            sample_weights.append(max(task_weights))
        elif aggregation == 'mean':
            sample_weights.append(np.mean(task_weights))
        elif aggregation == 'sum':
            sample_weights.append(sum(task_weights))
        else:
            sample_weights.append(max(task_weights))
    
    weights_tensor = torch.tensor(sample_weights, dtype=torch.float32)
    weights_tensor = weights_tensor / weights_tensor.sum() * len(weights_tensor)
    
    return weights_tensor


def compute_class_distribution(df: pd.DataFrame, label_cols: List[str]) -> Dict:
    distribution = {}
    
    for i, col in enumerate(label_cols):
        task_def = config.TASK_DEFINITIONS[i]
        valid_labels = df[col][df[col] != config.MISSING_LABEL]
        valid_labels = valid_labels.dropna()
        
        if len(valid_labels) == 0:
            distribution[task_def['name']] = {
                'total_samples': len(df),
                'valid_samples': 0,
                'missing_samples': len(df),
                'class_counts': {},
                'imbalance_ratio': 0.0
            }
            continue
        
        label_counts = valid_labels.value_counts().to_dict()
        
        counts = [label_counts.get(j, 0) for j in range(task_def['num_classes'])]
        max_count = max(counts) if counts else 1
        min_count = min([c for c in counts if c > 0], default=1)
        imbalance_ratio = max_count / min_count if min_count > 0 else 0.0
        
        distribution[task_def['name']] = {
            'total_samples': len(df),
            'valid_samples': len(valid_labels),
            'missing_samples': len(df) - len(valid_labels),
            'class_counts': {task_def['classes'][j]: label_counts.get(j, 0) for j in range(task_def['num_classes'])},
            'imbalance_ratio': imbalance_ratio
        }
    
    return distribution


def get_dataloaders(
    csv_path: str = str(config.CSV_PATH),
    image_dir: str = str(config.IMAGE_DIR),
    batch_size: int = config.BATCH_SIZE,
    val_split: float = config.VAL_SPLIT,
    num_workers: int = config.NUM_WORKERS,
    seed: int = config.SEED,
    use_class_weights: bool = True,
    use_weighted_sampler: bool = True
) -> Tuple[DataLoader, DataLoader, List[torch.Tensor], Dict]:
    np.random.seed(seed)
    
    full_dataset = TongueDataset(
        csv_path=csv_path,
        image_dir=image_dir,
        transform=None,
        is_train=True
    )
    
    total_size = len(full_dataset)
    indices = list(range(total_size))
    np.random.shuffle(indices)
    
    val_size = int(total_size * val_split)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    train_df = full_dataset.df.iloc[train_indices].reset_index(drop=True)
    val_df = full_dataset.df.iloc[val_indices].reset_index(drop=True)
    
    label_cols = train_df.columns[1:1 + config.NUM_TASKS]
    
    class_weights = None
    if use_class_weights and config.USE_CLASS_WEIGHTS:
        class_weights = compute_class_weights(
            train_df, label_cols, mode=config.CLASS_WEIGHT_MODE
        )
        print("Computed class weights for each task:")
        for i, (task_def, weights) in enumerate(zip(config.TASK_DEFINITIONS, class_weights)):
            print(f"  {task_def['name_cn']}: {weights.tolist()}")
    
    distribution = compute_class_distribution(train_df, label_cols)
    print("\nClass distribution analysis:")
    for task_name, dist in distribution.items():
        print(f"  {task_name}: imbalance_ratio={dist['imbalance_ratio']:.2f}")
    
    train_dataset = TongueDatasetFromDF(
        train_df, image_dir, get_transforms(is_train=True), is_train=True
    )
    val_dataset = TongueDatasetFromDF(
        val_df, image_dir, get_transforms(is_train=False), is_train=False
    )
    
    sampler = None
    if use_weighted_sampler and config.USE_WEIGHTED_SAMPLER:
        sample_weights = compute_sample_weights(
            train_df, label_cols, aggregation=config.SAMPLE_WEIGHT_AGGREGATION
        )
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True
        )
        print(f"\nUsing WeightedRandomSampler with {len(train_dataset)} samples")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\nTrain samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    return train_loader, val_loader, class_weights, distribution


def get_full_dataset_loader(
    csv_path: str = str(config.CSV_PATH),
    image_dir: str = str(config.IMAGE_DIR),
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS
) -> DataLoader:
    dataset = TongueDataset(
        csv_path=csv_path,
        image_dir=image_dir,
        transform=get_transforms(is_train=False),
        is_train=False
    )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return loader
