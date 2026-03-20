import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image, ImageOps
from typing import List, Tuple, Optional, Dict
import cv2

import config


def detect_encoding(file_path: str) -> str:
    encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                f.readline()
            return encoding
        except UnicodeDecodeError:
            continue
    
    return 'utf-8'


def read_csv_auto_encoding(file_path: str, **kwargs) -> pd.DataFrame:
    encoding = detect_encoding(file_path)
    return pd.read_csv(file_path, encoding=encoding, **kwargs)


class TongueDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        transform: Optional[transforms.Compose] = None,
        is_train: bool = True
    ):
        self.df = read_csv_auto_encoding(csv_path)
        self.image_dir = image_dir
        self.transform = transform
        self.is_train = is_train
        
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
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        img_name = row[self.image_col]
        img_path = os.path.join(self.image_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        labels = []
        for col in self.label_cols:
            label_val = row[col]
            
            if pd.isna(label_val) or label_val == config.MISSING_LABEL:
                labels.append(config.MISSING_LABEL)
            else:
                try:
                    label_int = int(float(label_val))
                    labels.append(label_int)
                except (ValueError, TypeError):
                    labels.append(config.MISSING_LABEL)
        
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        return image, labels_tensor, img_name


class TongueDatasetFromDF(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        transform: Optional[transforms.Compose] = None,
        is_train: bool = True
    ):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform
        self.is_train = is_train
        
        self.image_col = self.df.columns[0]
        self.label_cols = self.df.columns[1:1 + config.NUM_TASKS]
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        img_name = row[self.image_col]
        img_path = os.path.join(self.image_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        labels = []
        for col in self.label_cols:
            label_val = row[col]
            
            if pd.isna(label_val) or label_val == config.MISSING_LABEL:
                labels.append(config.MISSING_LABEL)
            else:
                try:
                    label_int = int(float(label_val))
                    labels.append(label_int)
                except (ValueError, TypeError):
                    labels.append(config.MISSING_LABEL)
        
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        return image, labels_tensor, img_name


class MedicalImageTransform:
    @staticmethod
    def white_balance(img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        
        l, a, b = cv2.split(img_lab)
        
        l = cv2.equalizeHist(l)
        
        img_lab = cv2.merge((l, a, b))
        img_balanced = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
        
        return Image.fromarray(img_balanced)
    
    @staticmethod
    def normalize_brightness(img: Image.Image) -> Image.Image:
        return ImageOps.autocontrast(img, cutoff=1)
    
    @staticmethod
    def color_correction(img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        
        r, g, b = cv2.split(img_np)
        
        r_mean = r.mean()
        g_mean = g.mean()
        b_mean = b.mean()
        
        overall_mean = (r_mean + g_mean + b_mean) / 3
        
        r = np.clip(r * (overall_mean / r_mean), 0, 255).astype(np.uint8)
        g = np.clip(g * (overall_mean / g_mean), 0, 255).astype(np.uint8)
        b = np.clip(b * (overall_mean / b_mean), 0, 255).astype(np.uint8)
        
        img_corrected = cv2.merge((r, g, b))
        
        return Image.fromarray(img_corrected)


class MedicalTransformPipeline:
    def __init__(
        self,
        apply_white_balance: bool = True,
        apply_brightness_norm: bool = True,
        apply_color_correction: bool = False
    ):
        self.apply_white_balance = apply_white_balance
        self.apply_brightness_norm = apply_brightness_norm
        self.apply_color_correction = apply_color_correction
    
    def __call__(self, img: Image.Image) -> Image.Image:
        if self.apply_white_balance:
            img = MedicalImageTransform.white_balance(img)
        
        if self.apply_brightness_norm:
            img = MedicalImageTransform.normalize_brightness(img)
        
        if self.apply_color_correction:
            img = MedicalImageTransform.color_correction(img)
        
        return img


def get_transforms(
    is_train: bool = True,
    medical_preprocessing: bool = True
) -> transforms.Compose:
    transform_list = []
    
    if medical_preprocessing:
        transform_list.append(MedicalTransformPipeline())
    
    transform_list.append(transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
    
    if is_train:
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        ])
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])
    
    return transforms.Compose(transform_list)


def compute_class_distribution(df: pd.DataFrame) -> Tuple[List[Dict], List[Optional[torch.Tensor]]]:
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    class_distributions = []
    class_weights = []
    
    for task_idx, col in enumerate(label_cols):
        task_def = config.TASK_DEFINITIONS[task_idx]
        num_classes = task_def['num_classes']
        
        valid_labels = df[col][df[col] != config.MISSING_LABEL]
        valid_labels = valid_labels.dropna()
        valid_labels = valid_labels.astype(int)
        
        label_counts = valid_labels.value_counts().sort_index()
        
        dist_dict = {i: 0 for i in range(num_classes)}
        for idx, count in label_counts.items():
            if 0 <= idx < num_classes:
                dist_dict[idx] = count
        
        class_distributions.append({
            'task_name': task_def['name'],
            'task_name_cn': task_def['name_cn'],
            'distribution': dist_dict,
            'total_valid': len(valid_labels),
            'num_classes': num_classes
        })
        
        if len(valid_labels) > 0:
            counts = np.array([dist_dict[i] for i in range(num_classes)], dtype=np.float32)
            counts[counts == 0] = 1
            
            weights = len(valid_labels) / (num_classes * counts)
            weights = weights / weights.sum() * num_classes
            
            class_weights.append(torch.tensor(weights, dtype=torch.float32))
        else:
            class_weights.append(None)
    
    return class_distributions, class_weights


def compute_sample_weights(
    df: pd.DataFrame,
    class_distributions: List[Dict]
) -> np.ndarray:
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    num_samples = len(df)
    sample_weights = np.ones(num_samples, dtype=np.float32)
    
    for task_idx, col in enumerate(label_cols):
        dist = class_distributions[task_idx]['distribution']
        num_classes = class_distributions[task_idx]['num_classes']
        
        task_weights = np.ones(num_samples, dtype=np.float32)
        
        for i in range(num_samples):
            label = df.iloc[i][col]
            
            if pd.isna(label) or label == config.MISSING_LABEL:
                continue
            
            try:
                label_int = int(float(label))
                if 0 <= label_int < num_classes:
                    count = dist.get(label_int, 1)
                    task_weights[i] *= 1.0 / (count + 1e-6)
            except (ValueError, TypeError):
                continue
        
        task_weights = task_weights / task_weights.sum() * num_samples
        sample_weights *= task_weights
    
    sample_weights = sample_weights / sample_weights.sum() * num_samples
    
    return sample_weights


def get_dataloaders(
    csv_path: str = str(config.CSV_PATH),
    image_dir: str = str(config.IMAGE_DIR),
    batch_size: int = config.BATCH_SIZE,
    val_split: float = config.VAL_SPLIT,
    num_workers: int = config.NUM_WORKERS,
    seed: int = config.SEED,
    use_weighted_sampler: bool = True
) -> Tuple[DataLoader, DataLoader, List[Optional[torch.Tensor]]]:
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
    
    class_distributions, class_weights = compute_class_distribution(train_df)
    
    train_dataset = TongueDatasetFromDF(
        train_df, image_dir, get_transforms(is_train=True), is_train=True
    )
    val_dataset = TongueDatasetFromDF(
        val_df, image_dir, get_transforms(is_train=False), is_train=False
    )
    
    if use_weighted_sampler and len(train_dataset) > 0:
        sample_weights = compute_sample_weights(train_df, class_distributions)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        train_shuffle = False
    else:
        sampler = None
        train_shuffle = True
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    return train_loader, val_loader, class_weights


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
