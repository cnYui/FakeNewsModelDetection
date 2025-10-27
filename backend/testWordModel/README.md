# 多模态虚假新闻检测模型 - 文本处理部分

## 项目概述

本项目实现了一个多模态虚假新闻检测模型的文本处理部分，通过结合DistilBERT和CLIP文本编码器提取文本特征，以提高虚假新闻检测的准确性。模型已更新为使用新的CSV格式数据集。

## 模型架构

模型包含两个主要的文本特征提取器：

1. **DistilBERT**：提取文本的深层语义信息（维度：768）
2. **CLIP文本编码器**：提取文本的视觉关联特征（维度：512）

这两种特征经过对齐层映射到相同的维度空间（512维），然后融合并通过分类器进行预测。模型的特征对齐和融合层已经过优化，确保维度匹配和前向传播的稳定性。

## 数据集

使用新的CSV格式假新闻数据集，包含以下文件：
- `train.csv`：训练集（9,739条记录）
- `val.csv`：验证集（1,082条记录）
- `test.csv`：测试集（2,453条记录）

数据集格式包含三列：
- `path`：图像路径
- `text`：文本内容
- `label`：标签（1表示假新闻，0表示真新闻）

## 环境要求

- Python 3.9+
- PyTorch 1.10+
- transformers
- pandas
- scikit-learn
- matplotlib
- seaborn
- tqdm

## 使用方法

1. 确保数据集位于正确的路径：`/Users/wujianxiang/Documents/GitHub/models/data`
2. 运行模型：

```bash
python testwordmodel.py
```

## 模型保存

训练过程中，模型会保存到以下位置：
- 最佳模型：`/Users/wujianxiang/Documents/GitHub/models/saved_models/text_model.pth`

## 训练过程

训练过程包括：
1. 加载和预处理CSV格式数据集
2. 使用BERT和CLIP分词器处理文本
3. 训练模型（5个epoch，批次大小16）
4. 在验证集上评估并保存最佳模型
5. 在测试集上进行最终评估

## 评估指标

模型使用以下指标进行评估：
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1值 (F1 Score)
- 混淆矩阵 (Confusion Matrix)

每个类别（真新闻和假新闻）都会单独计算评估指标。

## 硬件支持

模型支持在多种硬件上运行：
- CUDA GPU
- Apple Silicon GPU (MPS设备)
- CPU

代码会自动检测可用的最佳设备并使用它进行训练和推理。

## 模型优化

1. **特征对齐**：确保BERT和CLIP特征维度匹配（512维）
2. **批次处理**：使用小批次（16）减少内存占用
3. **进度显示**：使用tqdm显示详细的训练和评估进度
4. **早停机制**：保存验证损失最低的模型
5. **自动创建目录**：确保模型保存目录存在
