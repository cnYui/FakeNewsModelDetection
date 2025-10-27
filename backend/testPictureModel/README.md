# 多模态虚假新闻检测模型 - 图像处理部分

## 项目概述

本项目实现了一个多模态虚假新闻检测模型的图像处理部分，通过结合ResNet和CLIP视觉编码器提取图像特征，以提高虚假新闻检测的准确性。

## 模型架构

模型包含两个主要的图像特征提取器：

1. **ResNet-50**：提取传统CNN视觉特征
2. **CLIP视觉编码器**：提取图像的文本关联特征

这两种特征经过对齐层映射到相同的维度空间，然后融合并通过分类器进行预测。

## 数据集

使用Twitter虚假新闻数据集，包含文本和图像数据。数据集分为训练集、验证集和测试集。

## 环境要求

- Python 3.9+
- PyTorch 1.10+
- torchvision
- transformers
- pandas
- scikit-learn
- matplotlib
- seaborn
- tqdm

## 使用方法

1. 确保数据集位于正确的路径：`/Users/wujianxiang/Documents/GitHub/models/Data/twitter_dataset`
2. 运行模型：

### 基本运行方式

```bash
python ImageProcessingModel.py
```

### 常用命令行参数

该模型支持多种命令行参数，以下是一些常用选项：

1. **使用小数据集进行测试**：
   ```bash
   python ImageProcessingModel.py --small
   ```

2. **使用快速训练模式**（简化模型）：
   ```bash
   python ImageProcessingModel.py --fast
   ```

3. **同时使用小数据集和快速模式**（最快的测试方式）：
   ```bash
   python ImageProcessingModel.py --small --fast
   ```

4. **调整批量大小**：
   ```bash
   python ImageProcessingModel.py --batch-size 16
   ```

5. **调整训练轮数**：
   ```bash
   python ImageProcessingModel.py --epochs 3
   ```

6. **启用低内存模式**：
   ```bash
   python ImageProcessingModel.py --low-memory
   ```

### 完整参数列表

- `--small`: 使用小数据集进行测试
- `--no-cache`: 不使用缓存加载数据集
- `--fast`: 使用快速训练模式（简化模型）
- `--max-samples`: 限制每个数据集的最大样本数
- `--batch-size`: 批量大小（默认8）
- `--epochs`: 训练轮数（默认5）
- `--low-memory`: 启用低内存模式
- `--gradient-accumulation`: 梯度累积步数（默认8）
- `--learning-rate`: 学习率（默认5e-4）
- `--weight-decay`: 权重衰减（默认5e-5）
- `--patience`: 早停耐心值（默认3）
- `--train-size`: 训练集大小（默认200）
- `--test-size`: 测试集大小（默认200）
- `--workers`: 数据加载器工作线程数（默认4）

## 模型保存

训练过程中，模型会定期保存到以下位置：
- 最佳模型：`/Users/wujianxiang/Documents/GitHub/models/model_cache/best_fake_news_image_model.pth`
- 定期保存的模型：`/Users/wujianxiang/Documents/GitHub/models/model_cache/fake_news_image_model_epoch_{epoch}.pth`

## 内存优化

模型实现了多项内存优化措施：
1. 定期垃圾回收
2. 梯度累积
3. 图像尺寸和DPI优化
4. 批处理大小调整

## 评估指标

模型使用以下指标进行评估：
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1值 (F1 Score)
- 混淆矩阵 (Confusion Matrix)

## 性能表现

在小数据集上（训练集40条，验证集10条，测试集25条），模型达到了100%的准确率、精确率、召回率和F1值。

## 硬件支持

模型支持在Apple Silicon GPU (MPS设备) 上运行，充分利用Mac设备的硬件加速能力。
