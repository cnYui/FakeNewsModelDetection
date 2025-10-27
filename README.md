# 多模态假新闻检测系统

## 项目简介

这是一个基于深度学习的多模态假新闻检测系统，结合了文本和图像信息来识别假新闻。系统采用Transformer架构和CLIP模型进行特征融合，实现了高精度的假新闻检测。

## 项目结构

```
├── src/                           # 源代码目录
│   ├── models/                    # 模型定义
│   │   ├── text_models/          # 文本模型
│   │   ├── image_models/         # 图像模型
│   │   ├── fusion_models/        # 融合模型
│   │   └── base/                 # 基础模型组件
│   ├── data_processing/          # 数据处理
│   ├── training/                 # 训练相关
│   ├── utils/                    # 工具函数
│   └── frontend/                 # 前端应用
├── data/                         # 数据目录
│   ├── raw/                      # 原始数据
│   ├── processed/                # 处理后数据
│   ├── models/                   # 训练好的模型
│   ├── results/                  # 结果文件
│   └── external/                 # 外部数据
├── configs/                      # 配置文件
├── scripts/                      # 脚本文件
│   ├── setup/                    # 安装脚本
│   ├── download/                 # 下载脚本
│   ├── evaluation/               # 评估脚本
│   └── deployment/               # 部署脚本
├── tests/                        # 测试文件
├── notebooks/                    # Jupyter notebooks
└── docs/                         # 文档
```

## 功能特性

- **多模态融合**: 结合文本和图像特征进行假新闻检测
- **深度学习模型**: 使用Transformer和CLIP等先进模型
- **Web界面**: 提供友好的Web界面进行交互
- **数据增强**: 支持中文文本增强和图像增强
- **模型评估**: 完整的模型评估和可视化功能

## 快速开始

### 环境要求

- Python 3.8+
- PyTorch 1.8+
- CUDA 11.0+ (可选，用于GPU加速)

### 安装依赖

```bash
# 安装基础依赖
bash scripts/setup/install_dependencies.sh

# 安装PyTorch (根据CUDA版本选择)
bash scripts/setup/install_torch.sh
```

### 下载预训练模型

```bash
# 下载BERT中文模型
python scripts/download/download_bert_chinese.py

# 下载CLIP模型
python scripts/download/download_clip_model.py

# 下载ResNet18模型
python scripts/download/download_resnet18.py
```

### 运行Web应用

```bash
cd src/frontend
python app.py
```

## 模型训练

### 训练融合模型

```bash
python src/models/base/train_fusion_model.py
```

### 模型评估

```bash
python scripts/evaluation/evaluate_model.py
```

## API使用

### 基本推理

```python
from src.models.fusion_models.MultiModalFakeNewsDetector import MultiModalFakeNewsDetector

# 初始化模型
detector = MultiModalFakeNewsDetector()

# 进行预测
result = detector.predict(text="新闻文本", image_path="图片路径")
print(f"预测结果: {result}")
```

## 贡献指南

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

## 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 联系方式

如有问题或建议，请通过以下方式联系：

- 项目Issues: [GitHub Issues](https://github.com/your-repo/issues)
- 邮箱: your-email@example.com

## 致谢

感谢以下开源项目的支持：

- [PyTorch](https://pytorch.org/)
- [Transformers](https://huggingface.co/transformers/)
- [CLIP](https://github.com/openai/CLIP)
- [Flask](https://flask.palletsprojects.com/)