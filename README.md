# 多任务舌象图像分类系统

基于 ConvNeXtV2-Tiny 的 15 任务多任务舌象图像分类项目。每张舌象图像同时预测 15 个舌象属性，适用于中医舌诊自动化分析。

## 项目特性

- **轻量级模型**: 使用 ConvNeXtV2-Tiny 作为 backbone，参数量小，推理速度快
- **多任务学习**: 同时预测 15 个舌象属性，共享特征提取器
- **长尾优化**: 针对严重类别不平衡问题，提供多种优化策略
  - 类别权重 (Class Weights)
  - 加权采样 (WeightedRandomSampler)
  - Focal Loss
  - Label Smoothing
- **医学图像预处理**: 白平衡、亮度归一化等保守预处理
- **ONNX 导出**: 支持模型导出为 ONNX 格式，便于部署

## 环境要求

- Python 3.8+
- PyTorch 1.10+
- timm (PyTorch Image Models)
- conda 环境: `yolov11`

```bash
# 激活环境
conda activate yolov11

# 安装依赖
pip install torch torchvision timm pandas numpy scikit-learn matplotlib seaborn tqdm opencv-python pillow

# ONNX 导出可选依赖
pip install onnx onnxruntime onnx-simplifier
```

## 项目结构

```
t_ai2/
├── config.py           # 配置文件（任务定义、超参数等）
├── dataset.py          # 数据集加载、预处理、权重计算
├── model.py            # 模型定义、损失函数、ONNX 导出
├── train.py            # 训练脚本
├── inference.py        # 推理与评估脚本
├── analyze.py          # 数据分析脚本
├── export_onnx.py      # ONNX 导出脚本
├── images/             # 图像数据目录
├── result.csv          # 标签数据
├── checkpoints/        # 模型检查点保存目录
└── outputs/            # 输出结果目录
```

## 15 个舌象任务

| 序号 | 任务名称 | 中文名 | 类别数 | 类别 |
|------|----------|--------|--------|------|
| 1 | tongue_color | 舌体颜色 | 5 | 淡红, 白, 红, 绛, 紫 |
| 2 | tongue_feature | 舌体特征 | 2 | 老, 嫩 |
| 3 | tongue_shape | 舌体形状 | 3 | 胖大, 瘦小, 正常 |
| 4 | teeth_marks | 齿痕 | 2 | 无齿痕, 有齿痕 |
| 5 | prickles | 点刺 | 2 | 无点刺, 有点刺 |
| 6 | cracks | 裂纹 | 2 | 无裂纹, 有裂纹 |
| 7 | coating_thickness | 舌苔特征 | 3 | 舌苔厚, 舌苔薄, 舌苔正常 |
| 8 | slippery_coating | 滑苔 | 2 | 无滑苔, 有滑苔 |
| 9 | rough_coating | 糙苔 | 2 | 无糙苔, 有糙苔 |
| 10 | peeled_coating | 剥落苔 | 2 | 无剥落苔, 有剥落苔 |
| 11 | curd_coating | 腐苔 | 2 | 无腐苔, 有腐苔 |
| 12 | greasy_coating | 腻苔 | 2 | 无腻苔, 有腻苔 |
| 13 | coating_color | 舌苔颜色 | 4 | 白, 黄, 灰, 黑 |
| 14 | red_tip | 舌尖红 | 2 | 无舌尖红, 有舌尖红 |
| 15 | tip_depression | 舌尖凹陷 | 2 | 无舌尖凹陷, 有舌尖凹陷 |

## 数据格式

### CSV 格式

```csv
image_name,tongue_color,tongue_feature,tongue_shape,teeth_marks,prickles,cracks,coating_thickness,slippery_coating,rough_coating,peeled_coating,curd_coating,greasy_coating,coating_color,red_tip,tip_depression
image1.jpg,0,1,2,0,0,1,1,0,0,0,0,1,0,1,0
image2.jpg,2,-1,1,1,-1,0,2,0,0,0,0,0,1,0,1
```

- 第一列: 图像文件名
- 后续 15 列: 各任务的标签 (0-indexed)
- `-1` 表示缺失标签，训练时会自动忽略

### 支持的 CSV 编码

自动检测并支持以下编码:
- UTF-8
- GBK
- GB2312
- GB18030
- Latin-1

## 快速开始

### 1. 数据分析

在训练前，建议先分析数据分布:

```bash
python analyze.py --csv result.csv --image-dir images
```

输出:
- `label_distribution/`: 各任务类别分布图
- `class_weights/`: 计算的类别权重
- `task_samples/`: 各类别样本可视化

### 2. 训练模型

基础训练:
```bash
python train.py
```

自定义参数:
```bash
python train.py \
    --epochs 100 \
    --batch-size 32 \
    --lr 1e-4 \
    --model-name convnextv2_tiny
```

禁用长尾优化:
```bash
python train.py \
    --no-class-weights \
    --no-weighted-sampler \
    --no-focal-loss
```

### 3. 推理与评估

```bash
python inference.py --checkpoint checkpoints/best_model.pth
```

输出:
- `predictions.csv`: 所有样本的预测结果
- `metrics_summary.csv`: 各任务评估指标
- `confusion_matrices/`: 混淆矩阵
- `classification_reports/`: 详细分类报告
- `visualizations/`: 预测可视化

### 4. 导出 ONNX

```bash
python export_onnx.py --checkpoint checkpoints/best_model.pth
```

输出:
- `model.onnx`: ONNX 模型文件
- `model_simplified.onnx`: 简化后的模型 (可选)
- `model_output_mapping.json`: 输出映射说明

## 配置说明

主要配置项在 `config.py` 中:

### 模型配置
```python
MODEL_NAME = "convnextv2_tiny"  # backbone 模型
IMAGE_SIZE = 224                # 输入图像尺寸
```

### 训练配置
```python
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.2
```

### 长尾优化配置
```python
USE_CLASS_WEIGHTS = True           # 启用类别权重
USE_WEIGHTED_SAMPLER = True        # 启用加权采样
CLASS_WEIGHT_MODE = 'inverse_freq' # 权重计算方式
SAMPLE_WEIGHT_AGGREGATION = 'max'  # 样本权重聚合方式
FOCAL_LOSS_GAMMA = 2.0             # Focal Loss gamma 参数
LABEL_SMOOTHING = 0.1              # Label Smoothing 系数
```

### 医学图像预处理
```python
USE_MEDICAL_PREPROCESSING = True
BRIGHTNESS_NORMALIZE = True        # 亮度归一化
WHITE_BALANCE = True               # 白平衡
CONTRAST_ENHANCE = False           # 对比度增强 (保守起见默认关闭)
```

### 数据增强
```python
AUGMENTATION_PROBABILITY = 0.5
COLOR_JITTER_BRIGHTNESS = 0.15     # 保守的亮度扰动
COLOR_JITTER_CONTRAST = 0.15
COLOR_JITTER_SATURATION = 0.1
COLOR_JITTER_HUE = 0.05
RANDOM_ROTATION_DEG = 10
```

## 长尾优化策略

### 1. 类别权重 (Class Weights)

根据类别频率自动计算权重，支持三种模式:
- `inverse_freq`: 逆频率加权 (默认)
- `inverse_sqrt`: 逆平方根加权
- `effective`: Effective Number 加权

### 2. 加权采样 (WeightedRandomSampler)

根据样本的稀有程度计算采样权重，聚合方式:
- `max`: 取所有任务中最大的权重 (默认，关注最稀有类别)
- `mean`: 取平均权重
- `sum`: 取权重和

### 3. Focal Loss

针对困难样本的损失函数，gamma 参数控制对困难样本的关注程度。

### 4. Label Smoothing

防止模型对训练数据过度自信，提高泛化能力。

## ONNX 部署

导出的 ONNX 模型输出格式:

```python
# 输出形状: [batch_size, total_classes]
# total_classes = sum(NUM_CLASSES_PER_TASK) = 37

# 输出映射示例 (output_mapping.json):
{
    "tongue_color": {
        "start_idx": 0,
        "end_idx": 5,
        "classes": ["淡红", "白", "红", "绛", "紫"]
    },
    "tongue_feature": {
        "start_idx": 5,
        "end_idx": 7,
        "classes": ["老", "嫩"]
    },
    # ... 其他任务
}
```

### ONNX 推理示例

```python
import numpy as np
import onnxruntime as ort
import json

# 加载模型
session = ort.InferenceSession("model.onnx")
with open("model_output_mapping.json") as f:
    mapping = json.load(f)

# 推理
input_data = preprocess_image(image)  # [1, 3, 224, 224]
outputs = session.run(None, {"input": input_data})[0]

# 解析结果
for task_name, task_info in mapping.items():
    start = task_info["start_idx"]
    end = task_info["end_idx"]
    probs = outputs[0, start:end]
    pred_class = np.argmax(probs)
    pred_label = task_info["classes"][pred_class]
    print(f"{task_info['name_cn']}: {pred_label}")
```

## 输出目录结构

```
outputs/
├── training_history_YYYYMMDD_HHMMSS.json  # 训练历史
├── inference_YYYYMMDD_HHMMSS/
│   ├── predictions.csv
│   ├── metrics_summary.csv
│   ├── overall_metrics.json
│   ├── confusion_matrices/
│   ├── classification_reports/
│   └── visualizations/
├── analysis_YYYYMMDD_HHMMSS/
│   ├── label_distribution/
│   ├── class_weights/
│   ├── task_samples/
│   ├── feature_visualization/
│   └── error_analysis/
└── model_YYYYMMDD_HHMMSS.onnx
```

## 常见问题

### Q: 训练时出现 CUDA 内存不足?

A: 减小 batch_size，或使用 `--batch-size 16` 参数。

### Q: 某些任务 F1 分数很低?

A: 检查该任务的类别分布，可能存在严重不平衡。可以:
1. 确保启用了类别权重和加权采样
2. 调整 Focal Loss 的 gamma 参数
3. 收集更多少数类样本

### Q: 如何添加新的任务?

A: 在 `config.py` 的 `TASK_DEFINITIONS` 中添加新任务定义，保持顺序即可。

### Q: 如何使用其他 backbone?

A: 修改 `config.py` 中的 `MODEL_NAME`，或使用 `--model-name` 参数。支持所有 timm 提供的模型。

## 引用

如果使用本项目，请引用:

```bibtex
@misc{tongue_classification,
    title={Multi-Task Tongue Image Classification with ConvNeXtV2},
    author={Your Name},
    year={2024}
}
```

## 许可证

MIT License
