# 中医舌诊多任务分类系统

基于 ConvNeXtV2-Tiny 的 15 任务舌象属性分类系统，每张图像同时预测 15 个舌象属性。

## 项目特点

- **轻量级骨干网络**: 使用 ConvNeXtV2-Tiny，参数量更少，推理速度更快
- **多任务学习**: 同时预测 15 个舌象属性
- **长尾优化**: 
  - 自动计算类别权重 (Class Weights)
  - 支持 WeightedRandomSampler
  - 标签平滑 (Label Smoothing)
  - 可选 Focal Loss
- **医学图像预处理**: 白平衡、亮度归一化、颜色校正
- **缺失标签处理**: 正确处理训练中的缺失标签
- **ONNX 导出**: 支持模型导出为 ONNX 格式

## 环境要求

- Python >= 3.8
- PyTorch >= 1.12
- timm >= 0.9.0
- CUDA (推荐)

## 安装依赖

```bash
# 使用 yolov11 conda 环境
conda activate yolov11

# 安装依赖
pip install torch torchvision timm pandas numpy scikit-learn matplotlib seaborn pillow opencv-python albumentations
```

## 项目结构

```
.
├── images/                 # 舌象图像目录
├── checkpoints/            # 模型检查点保存目录
├── outputs/                # 输出结果目录
├── config.py              # 配置文件
├── model.py               # 模型定义
├── dataset.py             # 数据集和数据加载
├── train.py               # 训练脚本
├── inference.py           # 推理和评估脚本
├── analyze.py             # 数据分析脚本
└── result.csv             # 标注数据
```

## 数据格式

CSV 文件格式（支持 utf-8、gbk、gb2312 编码）：

```csv
图片名称,舌体颜色,舌体特征,舌体形状,齿痕,点刺,裂纹,舌苔特征,滑苔,糙苔,剥落苔,腐苔,腻苔,舌苔颜色,舌尖红,舌尖凹陷
image1.jpg,0,0,2,0,0,1,1,0,0,0,0,1,0,0,0
image2.jpg,2,1,2,0,1,0,1,0,0,0,0,1,0,0,0
...
```

### 15 个任务定义

| 序号 | 任务名称 | 类别数 | 类别定义 |
|:---:|:---|:---:|:---|
| 1 | 舌体颜色 | 5 | 淡红、白、红、绛、紫 |
| 2 | 舌体特征 | 2 | 老、嫩 |
| 3 | 舌体形状 | 3 | 胖大、瘦小、正常 |
| 4 | 齿痕 | 2 | 无齿痕、有齿痕 |
| 5 | 点刺 | 2 | 无点刺、有点刺 |
| 6 | 裂纹 | 2 | 无裂纹、有裂纹 |
| 7 | 舌苔特征 | 3 | 舌苔厚、舌苔薄、舌苔正常 |
| 8 | 滑苔 | 2 | 无滑苔、有滑苔 |
| 9 | 糙苔 | 2 | 无糙苔、有糙苔 |
| 10 | 剥落苔 | 2 | 无剥落苔、有剥落苔 |
| 11 | 腐苔 | 2 | 无腐苔、有腐苔 |
| 12 | 腻苔 | 2 | 无腻苔、有腻苔 |
| 13 | 舌苔颜色 | 4 | 白、黄、灰、黑 |
| 14 | 舌尖红 | 2 | 无舌尖红、有舌尖红 |
| 15 | 舌尖凹陷 | 2 | 无舌尖凹陷、有舌尖凹陷 |

## 使用方法

### 1. 数据分析

分析数据集的类别分布：

```bash
python analyze.py --data-only
```

可视化类别样本：

```bash
python analyze.py --visualize-samples --samples-per-class 5
```

完整分析（需要训练好的模型）：

```bash
python analyze.py --visualize-samples --visualize-features --analyze-errors
```

### 2. 训练模型

基础训练：

```bash
python train.py
```

训练前分析类别分布：

```bash
python train.py --analyze-distribution
```

使用 Focal Loss（适合严重长尾的数据）：

```bash
python train.py --use-focal
```

使用 OneCycleLR 学习率调度：

```bash
python train.py --use-onecycle
```

### 3. 模型推理

基础推理：

```bash
python inference.py
```

指定检查点：

```bash
python inference.py --checkpoint checkpoints/best_model_xxx.pth
```

导出 ONNX 模型：

```bash
python inference.py --export-onnx --export-only
```

推理并生成可视化：

```bash
python inference.py --visualize
```

### 4. 导出 ONNX

```python
from model import load_model, export_to_onnx

model = load_model('checkpoints/best_model_xxx.pth', device='cuda')
export_to_onnx(model, 'model.onnx')
```

## 配置说明

在 `config.py` 中可以修改以下配置：

```python
# 模型配置
MODEL_NAME = "convnextv2_tiny"      # 骨干网络
IMAGE_SIZE = 224                     # 输入图像尺寸
BATCH_SIZE = 32                      # 批次大小
NUM_EPOCHS = 50                      # 训练轮数
LEARNING_RATE = 1e-4                 # 学习率

# 医学图像预处理
ENABLE_COLOR_CORRECTION = True       # 颜色校正
ENABLE_BRIGHTNESS_NORM = True        # 亮度归一化
ENABLE_WHITE_BALANCE = True          # 白平衡

# 长尾优化
USE_CLASS_WEIGHTS = True             # 使用类别权重
USE_WEIGHTED_SAMPLER = True          # 使用加权采样
LABEL_SMOOTHING = 0.1                # 标签平滑
FOCAL_LOSS_GAMMA = 2.0               # Focal Loss gamma
```

## 长尾优化策略

本项目采用多种策略处理长尾分布问题：

### 1. 类别权重 (Class Weights)

根据每个任务的类别分布自动计算权重，稀有类别获得更高权重：

```python
# 自动计算，无需手动设置
class_weights = compute_class_weights(df, label_cols, num_classes_per_task)
```

### 2. 加权随机采样 (WeightedRandomSampler)

基于样本在所有任务中的稀有度综合计算采样权重：

```python
# 在 config.py 中启用
USE_WEIGHTED_SAMPLER = True
```

### 3. 标签平滑 (Label Smoothing)

防止模型对训练数据过度自信：

```python
# 在 config.py 中设置
LABEL_SMOOTHING = 0.1
```

### 4. Focal Loss

聚焦难分样本，降低易分样本的权重：

```bash
# 训练时启用
python train.py --use-focal
```

## 医学图像预处理

针对舌象图像特点，实现了以下预处理：

- **白平衡**: 使用灰度世界假设校正色偏
- **亮度归一化**: 将图像亮度归一化到目标均值
- **颜色校正**: 适度增强饱和度，突出舌象特征
- **对比度增强**: 增强图像对比度

在 `config.py` 中可以单独启用/禁用这些预处理：

```python
ENABLE_COLOR_CORRECTION = True
ENABLE_BRIGHTNESS_NORM = True
ENABLE_WHITE_BALANCE = True
```

## 输出文件说明

### 训练输出

- `checkpoints/best_model_*.pth`: 最佳模型
- `checkpoints/latest_model_*.pth`: 最新模型
- `outputs/training_history_*.json`: 训练历史

### 推理输出

- `predictions.csv`: 所有样本的预测结果
- `metrics_summary.csv`: 每个任务的评估指标
- `results_summary.json`: 结果汇总
- `confusion_matrices/`: 混淆矩阵图像和 CSV
- `visualizations/`: 可视化样本（如启用）

### 分析输出

- `label_distribution/`: 类别分布图和统计
- `class_samples/`: 各类别样本图像
- `feature_visualization/`: 特征可视化 (PCA/t-SNE)
- `error_analysis/`: 错误分析结果
- `feature_statistics/`: 特征统计信息

## 模型性能

ConvNeXtV2-Tiny 相比 ConvNeXtV2-Base：

- **参数量**: 减少约 75% (28M -> 7M)
- **计算量**: 减少约 80%
- **精度**: 在舌诊任务上保持相近精度
- **推理速度**: 提升约 3-4 倍

## 注意事项

1. **缺失标签**: 使用 -1 表示缺失标签，训练时会自动忽略
2. **编码问题**: CSV 文件支持 utf-8、gbk、gb2312、gb18030 编码，会自动检测
3. **GPU 内存**: 如果显存不足，可以减小 BATCH_SIZE
4. **数据增强**: 采用保守的增强策略，避免破坏舌象特征

## 许可证

MIT License

## 致谢

- [timm](https://github.com/huggingface/pytorch-image-models): PyTorch 图像模型库
- [ConvNeXtV2](https://github.com/facebookresearch/ConvNeXt): 骨干网络架构
