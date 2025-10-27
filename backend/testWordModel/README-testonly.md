# BERT+LSTM+Attention 文本分类模型训练脚本 (testonly)

本README文件描述了 `train_bert_only.py` 脚本，该脚本用于训练一个基于BERT、LSTM和Attention机制的文本分类模型。

## 功能

*   加载CSV格式的文本数据进行训练和验证。
*   使用预训练的中文BERT模型 (`bert-base-chinese`) 作为基础。
*   在BERT输出之上添加了双向LSTM层和Attention机制来增强序列建模能力。
*   使用CUDA进行加速训练（如果可用）。
*   在验证集上评估模型性能，并保存性能最佳的模型。

## 如何运行

在 `/root/models/testWordModel/` 目录下执行以下命令：

```bash
python train_bert_only.py
```

脚本会自动开始训练过程，并将输出打印到控制台。

## 输入数据

脚本期望以下文件位于 `/root/models/data/` 目录下：

*   `train.csv`: 训练数据集，应包含 `text` 列（文本内容）和 `label` 列（分类标签）。
*   `val.csv`: 验证数据集，格式同 `train.csv`。

## 输出

训练过程中表现最好的模型（基于验证集准确率）及其对应的分词器文件将被保存在以下目录：

*   `/root/models/testWordModel/bert_lstm_attention_output/`

保存的文件包括：
*   `best_model.pt`: 模型的 `state_dict`。
*   `config.json`, `vocab.txt`, `special_tokens_map.json`, `tokenizer_config.json`: 分词器相关文件。

## 主要超参数

以下是脚本中定义的主要超参数：

*   **预训练模型路径 (`MODEL_PATH`)**: `/root/models/model_cache/bert-base-chinese`
*   **最大序列长度 (`MAX_LEN`)**: 128
*   **批次大小 (`BATCH_SIZE`)**: 64
*   **训练轮数 (`EPOCHS`)**: 10
*   **学习率 (`LEARNING_RATE`)**: 2e-5
*   **LSTM隐藏层维度 (`LSTM_HIDDEN_DIM`)**: 256
*   **LSTM层数 (`LSTM_LAYERS`)**: 1
*   **Dropout比率 (`DROPOUT`)**: 0.1

## 超参数

*   **预训练模型路径 (`MODEL_PATH`)**: `/root/models/model_cache/bert-base-chinese`
*   **最大序列长度 (`MAX_LEN`)**: 128
*   **批次大小 (`BATCH_SIZE`)**: 64
*   **训练轮数 (`EPOCHS`)**: 10
*   **学习率 (`LEARNING_RATE`)**: 5.21e-05 (通过Optuna优化)
*   **LSTM隐藏层维度 (`LSTM_HIDDEN_DIM`)**: 256
*   **LSTM层数 (`LSTM_LAYERS`)**: 2 (通过Optuna优化)
*   **Dropout率 (`DROPOUT`)**: 0.33 (通过Optuna优化)
*   **早停耐心值 (`EARLY_STOPPING_PATIENCE`)**: 3

## 超参数调优

使用Optuna库进行了超参数调优，通过随机搜索方法在以下参数空间中搜索最佳组合：

* **学习率**: 1e-6 到 1e-4 (对数尺度)
* **LSTM隐藏层维度**: [128, 256, 512]
* **LSTM层数**: [1, 2]
* **Dropout率**: 0.1 到 0.5

经过20次试验后，找到的最佳超参数组合为：
* **学习率**: 5.21e-05
* **LSTM隐藏层维度**: 256
* **LSTM层数**: 2
* **Dropout率**: 0.33

## 训练结果

使用最佳超参数训练的模型在验证集上达到了**97.97%**的准确率，相比原始参数有显著提升。模型在第4个epoch达到最佳性能，并在第7个epoch触发早停机制。

最终模型保存在 `/root/models/testWordModel/bert_lstm_attention_best_model` 目录下。
