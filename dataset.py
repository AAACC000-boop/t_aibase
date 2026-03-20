import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageOps
import numpy as np
from typing import List, Tuple, Optional, Dict
import cv2
from albumentations import Compose, HorizontalFlip, Rotate, RandomBrightnessContrast
from albumentations.pytorch import ToTensorV2

import config


def read_csv_with_encoding(csv_path: str, encodings: List[str] = None) -> pd.DataFrame:
    """
    尝试多种编码读取CSV文件
    
    Args:
        csv_path: CSV文件路径
        encodings: 编码列表，默认尝试 ['utf-8', 'gbk', 'gb2312', 'gb18030']
    
    Returns:
        DataFrame
    """
    if encodings is None:
        encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030']
    
    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            print(f"Successfully read CSV with encoding: {encoding}")
            return df
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"Failed with {encoding}: {e}")
            continue
    
    raise ValueError(f"Could not read CSV file with any of the encodings: {encodings}")


class MedicalImagePreprocessor:
    """医学图像预处理工具类"""
    
    @staticmethod
    def apply_white_balance(image: Image.Image) -> Image.Image:
        """应用白平衡校正"""
        img_array = np.array(image)
        
        # 使用灰度世界假设进行白平衡
        avg_r = img_array[:, :, 0].mean()
        avg_g = img_array[:, :, 1].mean()
        avg_b = img_array[:, :, 2].mean()
        
        avg_gray = (avg_r + avg_g + avg_b) / 3.0
        
        if avg_r > 0 and avg_g > 0 and avg_b > 0:
            scale_r = avg_gray / avg_r
            scale_g = avg_gray / avg_g
            scale_b = avg_gray / avg_b
            
            img_array = img_array.astype(np.float32)
            img_array[:, :, 0] = np.clip(img_array[:, :, 0] * scale_r, 0, 255)
            img_array[:, :, 1] = np.clip(img_array[:, :, 1] * scale_g, 0, 255)
            img_array[:, :, 2] = np.clip(img_array[:, :, 2] * scale_b, 0, 255)
            img_array = img_array.astype(np.uint8)
        
        return Image.fromarray(img_array)
    
    @staticmethod
    def normalize_brightness(image: Image.Image, target_mean: float = 128.0) -> Image.Image:
        """亮度归一化"""
        img_array = np.array(image).astype(np.float32)
        current_mean = img_array.mean()
        
        if current_mean > 0:
            scale = target_mean / current_mean
            img_array = np.clip(img_array * scale, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_array)
    
    @staticmethod
    def color_correction(image: Image.Image, saturation_factor: float = 1.1) -> Image.Image:
        """颜色校正 - 适度增强饱和度"""
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(saturation_factor)
    
    @staticmethod
    def contrast_enhancement(image: Image.Image, contrast_factor: float = 1.1) -> Image.Image:
        """对比度增强"""
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(contrast_factor)
    
    @staticmethod
    def preprocess(image: Image.Image, 
                   enable_wb: bool = True,
                   enable_brightness: bool = True,
                   enable_color: bool = True) -> Image.Image:
        """应用所有医学图像预处理"""
        if enable_wb:
            image = MedicalImagePreprocessor.apply_white_balance(image)
        if enable_brightness:
            image = MedicalImagePreprocessor.normalize_brightness(image)
        if enable_color:
            image = MedicalImagePreprocessor.color_correction(image)
            image = MedicalImagePreprocessor.contrast_enhancement(image)
        return image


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
        
        # 应用医学图像预处理
        if self.use_medical_preprocessing:
            image = MedicalImagePreprocessor.preprocess(
                image,
                enable_wb=config.ENABLE_WHITE_BALANCE,
                enable_brightness=config.ENABLE_BRIGHTNESS_NORM,
                enable_color=config.ENABLE_COLOR_CORRECTION
            )
        
        if self.transform:
            image = self.transform(image)
        
        labels = []
        for i, col in enumerate(self.label_cols):
            label_val = row[col]
            num_classes = config.NUM_CLASSES_PER_TASK[i]
            
            if pd.isna(label_val) or label_val == config.MISSING_LABEL:
                # 缺失标签使用 -1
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
        
        # 应用医学图像预处理
        if self.use_medical_preprocessing:
            image = MedicalImagePreprocessor.preprocess(
                image,
                enable_wb=config.ENABLE_WHITE_BALANCE,
                enable_brightness=config.ENABLE_BRIGHTNESS_NORM,
                enable_color=config.ENABLE_COLOR_CORRECTION
            )
        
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
    """获取数据增强变换"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            # 保守的颜色增强
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
        ])


def get_dataloaders(
    csv_path: str = str(config.CSV_PATH),
    image_dir: str = str(config.IMAGE_DIR),
    batch_size: int = config.BATCH_SIZE,
    val_split: float = config.VAL_SPLIT,
    num_workers: int = config.NUM_WORKERS,
    seed: int = config.SEED,
    use_weighted_sampler: bool = config.USE_WEIGHTED_SAMPLER
) -> Tuple[DataLoader, DataLoader]:
    """
    获取训练和验证 DataLoader
    
    Args:
        use_weighted_sampler: 是否使用 WeightedRandomSampler 处理类别不平衡
    """
    from model import compute_sample_weights
    
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 读取完整数据集
    df = read_csv_with_encoding(csv_path)
    
    # 验证图像存在性
    valid_indices = []
    for idx in range(len(df)):
        img_name = df.iloc[idx, 0]
        img_path = os.path.join(image_dir, img_name)
        if os.path.exists(img_path):
            valid_indices.append(idx)
    
    if len(valid_indices) < len(df):
        print(f"Warning: {len(df) - len(valid_indices)} images not found")
        df = df.iloc[valid_indices].reset_index(drop=True)
    
    # 划分训练集和验证集
    total_size = len(df)
    indices = list(range(total_size))
    np.random.shuffle(indices)
    
    val_size = int(total_size * val_split)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    train_df = df.iloc[train_indices].reset_index(drop=True)
    val_df = df.iloc[val_indices].reset_index(drop=True)
    
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    # 创建数据集
    train_dataset = TongueDatasetFromDF(
        train_df, image_dir, get_transforms(is_train=True), is_train=True
    )
    val_dataset = TongueDatasetFromDF(
        val_df, image_dir, get_transforms(is_train=False), is_train=False
    )
    
    # 创建 sampler
    train_sampler = None
    if use_weighted_sampler:
        print("Computing sample weights for WeightedRandomSampler...")
        sample_weights = compute_sample_weights(
            train_df, label_cols, config.NUM_CLASSES_PER_TASK
        )
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        print(f"Created WeightedRandomSampler for {len(sample_weights)} samples")
    
    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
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
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    return train_loader, val_loader


def get_full_dataset_loader(
    csv_path: str = str(config.CSV_PATH),
    image_dir: str = str(config.IMAGE_DIR),
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS
) -> DataLoader:
    """获取完整数据集的 DataLoader（用于推理）"""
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


def analyze_class_distribution(csv_path: str = str(config.CSV_PATH)) -> Dict:
    """
    分析数据集的类别分布
    
    Returns:
        Dictionary containing distribution statistics for each task
    """
    df = read_csv_with_encoding(csv_path)
    label_cols = df.columns[1:1 + config.NUM_TASKS]
    
    distribution_stats = {}
    
    print("\n" + "=" * 60)
    print("Class Distribution Analysis")
    print("=" * 60)
    
    for i, col in enumerate(label_cols):
        task_def = config.TASK_DEFINITIONS[i]
        num_classes = task_def['num_classes']
        
        valid_labels = df[col][df[col] != config.MISSING_LABEL]
        valid_labels = valid_labels.dropna()
        
        total = len(df)
        valid = len(valid_labels)
        missing = total - valid
        
        if valid > 0:
            class_counts = valid_labels.value_counts().sort_index()
            # 确保所有类别都有条目
            full_counts = {j: int(class_counts.get(j, 0)) for j in range(num_classes)}
            
            # 计算不平衡比率
            max_count = max(full_counts.values())
            min_count = min(full_counts.values()) if min(full_counts.values()) > 0 else 1
            imbalance_ratio = max_count / min_count
            
            distribution_stats[task_def['name']] = {
                'name_cn': task_def['name_cn'],
                'total': total,
                'valid': valid,
                'missing': missing,
                'class_counts': full_counts,
                'imbalance_ratio': imbalance_ratio
            }
            
            print(f"\n{task_def['name_cn']} ({task_def['name']}):")
            print(f"  Total: {total}, Valid: {valid}, Missing: {missing}")
            print(f"  Class counts: {full_counts}")
            print(f"  Imbalance ratio: {imbalance_ratio:.2f}")
    
    return distribution_stats
