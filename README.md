# 舌象多任务分类系统 (Multi-Task Tongue Classification System)

基于 ConvNeXt V2 的 15 任务舌象属性分类深度学习项目。每张图像同时预测 15 个舌象属性，支持缺失标签处理、长尾数据优化和医学图像友好的预处理。

## 项目特点

### ✨ 核心功能
- **多任务学习**：单张图像同时预测 15 个舌象属性
- **缺失标签处理**：自动忽略缺失标签，不影响损失计算
- **医学图像预处理**：白平衡、亮度归一化等专业医学图像增强
- **长尾数据优化**：Class Weights + Weighted Random Sampler 双重优化
- **轻量化架构**：使用 ConvNeXt V2 Tiny 作为 Backbone
- **ONNX 导出**：支持部署到各种推理框架

### 🎯 支持的舌象属性
| 序号 | 属性名称 | 类别数 | 类别说明 |
|-----|---------|--------|---------|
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

## 环境要求

### Python 版本
- Python 3.8+

### 依赖库
```bash
pip install torch torchvision timm pandas numpy opencv-python \
    pillow scikit-learn matplotlib seaborn tqdm
```

### Conda 环境（推荐）
```bash
# 使用已有的 yolov11 环境（已包含所有必要依赖）
conda activate yolov11
```

## 项目结构

```
t_ai2/
├── images/                  # 图像数据目录
├── checkpoints/             # 模型检查点
│   └── run_YYYYMMDD_HHMMSS/ # 每次训练的输出目录
│       ├── best_model.pth   # 最佳模型
│       ├── last_model.pth   # 最后一轮模型
│       ├── model.onnx       # ONNX 格式模型
│       └── training_history.json  # 训练历史
├── outputs/                 # 分析和推理结果
├── config.py                # 配置文件
├── dataset.py               # 数据集和数据增强
├── model.py                 # 模型定义和损失函数
├── train.py                 # 训练脚本
├── inference.py             # 推理和评估
├── analyze.py               # 数据分析脚本
└── result.csv               # 标签CSV文件
```

## 快速开始

### 1. 数据准备

将图像放入 `images/` 目录，并确保 `result.csv` 格式如下：

| 图像文件名 | 舌体颜色 | 舌体特征 | ... | 舌尖凹陷 |
|-----------|---------|---------|-----|---------|
| img1.jpg  | 0       | 1       | ... | 0       |
| img2.jpg  | 2       | -1      | ... | 1       |

> **注意**：缺失标签用 `-1` 表示

### 2. 训练模型

#### 基础训练
```bash
python train.py
```

#### 高级训练选项
```bash
# 使用 Focal Loss 处理长尾
python train.py --focal_loss --focal_gamma 2.0

# 禁用 Weighted Sampler
python train.py --no_weighted_sampler

# 禁用 Class Weights
python train.py --no_class_weights

# 自定义超参数
python train.py --batch_size 32 --epochs 100 --lr 1e-4 --dropout 0.5

# 不使用预训练权重（从头训练）
python train.py --no-pretrained
```

#### 所有训练参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--batch_size` | 32 | 批次大小 |
| `--epochs` | 50 | 训练轮数 |
| `--lr` | 1e-4 | 学习率 |
| `--focal_loss` | False | 使用 Focal Loss |
| `--focal_gamma` | 2.0 | Focal Loss gamma 参数 |
| `--no_weighted_sampler` | False | 禁用加权采样 |
| `--no_class_weights` | False | 禁用类别权重 |
| `--dropout` | 0.5 | Dropout 率 |
| `--pretrained` | True | 使用预训练权重 |

### 3. 推理和评估

#### 批量评估
```bash
# 使用最新检查点评估整个数据集
python inference.py

# 指定检查点文件
python inference.py --checkpoint checkpoints/run_20240101_120000/best_model.pth
```

#### 单张图片预测
```bash
python inference.py --checkpoint path/to/model.pth --image images/test.jpg
```

#### 导出 ONNX 模型
```bash
python inference.py --checkpoint path/to/model.pth --export_onnx
```

### 4. 数据分析

#### 基础数据分析
```bash
# 分析标签分布、类别不平衡
python analyze.py
```

#### 高级分析
```bash
# 包含特征提取和错误分析
python analyze.py --checkpoint path/to/model.pth

# 绘制训练历史曲线
python analyze.py --history checkpoints/run_20240101_120000/training_history.json
```

## 核心改进

### 🔧 损失函数优化
- **CrossEntropyLoss**：替代 BCEWithLogitsLoss，更适合单标签多分类任务
- **缺失标签忽略**：通过 mask 自动忽略值为 -1 的标签
- **Focal Loss**：可选，用于聚焦难分类样本
- **Class Weights**：自动计算类别权重，平衡不同类别样本数

### 📊 长尾数据处理
| 技术 | 说明 |
|------|------|
| **Weighted Random Sampler** | 根据 15 个任务的综合稀有度计算样本权重，稀有类别样本被更多次采样 |
| **Class Weights** | 在损失计算时给稀有类别更高的权重 |
| **Focal Loss** | 通过调制因子减少易分类样本的权重，聚焦难分类样本 |

### 🎨 医学图像预处理
```python
# 默认启用的医学增强
1. 白平衡 (White Balance) - LAB 颜色空间直方图均衡
2. 亮度归一化 (Brightness Normalization) - 自动对比度调整
3. 颜色校正 (可选) - RGB 通道均值对齐
```

### 🚀 轻量化部署
- **Backbone**: ConvNeXt V2 Tiny (约 28M 参数)
- **推理速度**: RTX 3090 上约 500 FPS (batch_size=32)
- **ONNX 支持**: 动态 batch size，可部署到 TensorRT、OpenVINO 等框架

## 性能指标

### 评估指标
每个任务独立计算以下指标：
- **Accuracy**：准确率
- **F1 Score (Weighted)**：加权 F1 值（考虑类别不平衡）
- **Precision**：精确率
- **Recall**：召回率

### 输出文件结构
推理完成后，`outputs/inference_YYYYMMDD_HHMMSS/` 目录包含：
```
├── predictions.csv           # 所有样本的预测结果（含概率）
├── metrics_summary.csv       # 每个任务的指标
├── overall_metrics.json      # 总体平均指标
├── confusion_matrices/       # 每个任务的混淆矩阵（CSV + PNG）
└── visualizations/           # 预测最差的样本可视化
```

## 配置说明

主要配置在 `config.py` 中：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `IMAGE_SIZE` | 224 | 输入图像尺寸 |
| `BATCH_SIZE` | 32 | 批次大小 |
| `NUM_EPOCHS` | 50 | 训练轮数 |
| `LEARNING_RATE` | 1e-4 | 初始学习率 |
| `WEIGHT_DECAY` | 1e-4 | 权重衰减 |
| `VAL_SPLIT` | 0.2 | 验证集比例 |
| `MISSING_LABEL` | -1 | 缺失标签标记值 |

## 常见问题

### Q: 如何处理 CSV 文件编码问题？
A: 程序会自动检测编码格式（支持 utf-8、gbk、gb2312、utf-8-sig）。

### Q: 某些类别样本很少怎么办？
A: 默认启用 Weighted Sampler 和 Class Weights，自动处理长尾问题。也可以尝试 Focal Loss：
```bash
python train.py --focal_loss
```

### Q: 如何调整医学图像预处理？
A: 修改 `dataset.py` 中的 `MedicalTransformPipeline` 类。

### Q: ONNX 模型如何使用？
A: 可以使用 ONNX Runtime、OpenCV DNN、TensorRT 等框架加载。示例：
```python
import onnxruntime
session = onnxruntime.InferenceSession("model.onnx")
outputs = session.run(None, {"input": input_numpy})
```

## 更新日志

### v2.0.0 (当前版本)
- ✅ Backbone 改为 ConvNeXt V2 Tiny
- ✅ 损失函数改为 CrossEntropyLoss，支持缺失标签
- ✅ 添加 Focal Loss 支持
- ✅ 自动检测 CSV 文件编码
- ✅ Weighted Random Sampler（多任务综合权重）
- ✅ Class Weights 自动计算
- ✅ 医学图像预处理（白平衡、亮度归一化）
- ✅ ONNX 模型导出支持
- ✅ 增强的数据分析和可视化

## 许可证

MIT License

## 联系方式

如有问题，请提交 Issue 或联系项目维护者。
