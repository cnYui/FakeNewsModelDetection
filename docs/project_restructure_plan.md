# 多模态假新闻检测系统 - 项目重构计划

## 当前项目分析

### 现有结构问题
1. 前端和后端代码混合在根目录
2. 数据文件分散在多个位置
3. 存在大量临时文件和冗余文件（__MACOSX）
4. 缺乏统一的项目文档
5. 路径引用不规范

### 功能模块识别
1. **前端模块** (frontend_web/): Web界面、用户交互 ✅ 已重命名
2. **后端核心** (backend/): 主要检测逻辑 ✅ 已重命名
3. **文本模型** (testWordModel/): BERT文本处理
4. **图像模型** (testPictureModel/): 图像处理和分析
5. **融合模型** (fusionModel/): 多模态融合检测
6. **数据文件**: 图片、配置、结果文件等

### 已完成的重命名
- ✅ 鍓嶇/ → frontend_web/ (Web前端应用)
- ✅ 鍚庣/ → backend/ (后端模型和检测逻辑)

## 新的标准化目录结构

```
multimodal_fake_news_detection/
├── README.md                          # 项目主文档
├── requirements.txt                   # 依赖管理
├── .env.example                      # 环境变量示例
├── .gitignore                        # Git忽略文件
│
├── src/                              # 源代码目录
│   ├── __init__.py
│   ├── frontend/                     # 前端代码
│   │   ├── __init__.py
│   │   ├── app.py                    # Flask应用
│   │   ├── templates/                # HTML模板
│   │   ├── static/                   # 静态资源
│   │   └── utils/                    # 前端工具
│   │
│   ├── backend/                      # 后端核心
│   │   ├── __init__.py
│   │   ├── core/                     # 核心检测逻辑
│   │   ├── api/                      # API接口
│   │   └── utils/                    # 后端工具
│   │
│   ├── models/                       # 模型定义
│   │   ├── __init__.py
│   │   ├── text_models/              # 文本模型
│   │   ├── image_models/             # 图像模型
│   │   ├── fusion_models/            # 融合模型
│   │   └── base/                     # 基础模型类
│   │
│   ├── training/                     # 训练脚本
│   │   ├── __init__.py
│   │   ├── text_training/            # 文本模型训练
│   │   ├── image_training/           # 图像模型训练
│   │   ├── fusion_training/          # 融合模型训练
│   │   └── utils/                    # 训练工具
│   │
│   ├── data_processing/              # 数据处理
│   │   ├── __init__.py
│   │   ├── text_processing/          # 文本预处理
│   │   ├── image_processing/         # 图像预处理
│   │   ├── augmentation/             # 数据增强
│   │   └── utils/                    # 处理工具
│   │
│   └── utils/                        # 通用工具
│       ├── __init__.py
│       ├── config.py                 # 配置管理
│       ├── logger.py                 # 日志工具
│       └── helpers.py                # 辅助函数
│
├── data/                             # 数据目录
│   ├── README.md                     # 数据说明文档
│   ├── raw/                          # 原始数据
│   ├── processed/                    # 处理后数据
│   ├── models/                       # 训练好的模型
│   │   ├── text_models/
│   │   ├── image_models/
│   │   └── fusion_models/
│   ├── results/                      # 实验结果
│   │   ├── evaluations/              # 评估结果
│   │   ├── visualizations/           # 可视化图表
│   │   └── logs/                     # 训练日志
│   └── external/                     # 外部数据（预训练模型等）
│
├── docs/                             # 项目文档
│   ├── README.md                     # 文档索引
│   ├── installation.md              # 安装指南
│   ├── usage.md                      # 使用说明
│   ├── api_reference.md              # API文档
│   ├── model_architecture.md         # 模型架构说明
│   ├── training_guide.md             # 训练指南
│   └── development.md                # 开发指南
│
├── tests/                            # 测试代码
│   ├── __init__.py
│   ├── unit/                         # 单元测试
│   ├── integration/                  # 集成测试
│   └── fixtures/                     # 测试数据
│
├── scripts/                          # 脚本工具
│   ├── setup/                        # 环境设置脚本
│   ├── download/                     # 下载脚本
│   ├── evaluation/                   # 评估脚本
│   └── deployment/                   # 部署脚本
│
├── configs/                          # 配置文件
│   ├── model_configs/                # 模型配置
│   ├── training_configs/             # 训练配置
│   └── deployment_configs/           # 部署配置
│
└── notebooks/                        # Jupyter笔记本
    ├── exploration/                  # 数据探索
    ├── experiments/                  # 实验记录
    └── demos/                        # 演示示例
```

## 迁移计划

### 阶段1: 创建目录结构
- 创建所有标准化目录
- 设置基础的__init__.py文件

### 阶段2: 迁移源代码
- ✅ 前端代码: 鍓嶇/ → frontend_web/ (已完成基础重命名)
- ✅ 后端核心: 鍚庣/ → backend/ (已完成基础重命名)
- 文本模型: testWordModel/ → src/models/text_models/
- 图像模型: testPictureModel/ → src/models/image_models/
- 融合模型: fusionModel/ → src/models/fusion_models/

**注意**: frontend_web/ 和 backend/ 目录已完成重命名，包含完整的原始代码结构。

### 阶段3: 整理数据文件
- 图片文件: pictures/ → data/results/visualizations/
- 配置文件: *.json → configs/
- 模型文件: *.pth, *.pkl → data/models/
- 结果文件: *.csv, *.log → data/results/

### 阶段4: 更新引用路径
- 修改所有import语句
- 更新配置文件中的路径
- 调整相对路径引用

### 阶段5: 清理和文档
- 删除临时文件和冗余文件
- 创建项目文档
- 添加README文件

## 命名规范

1. **目录名**: 小写字母 + 下划线 (snake_case)
2. **文件名**: 小写字母 + 下划线 (snake_case)
3. **Python模块**: 小写字母 + 下划线
4. **类名**: 大驼峰命名 (PascalCase)
5. **函数名**: 小写字母 + 下划线 (snake_case)
6. **常量**: 大写字母 + 下划线 (UPPER_CASE)

## 验证清单

- [ ] 所有源代码文件正确迁移
- [ ] 数据文件完整无缺失
- [ ] 路径引用全部更新
- [ ] 项目可以正常构建
- [ ] 所有功能模块正常运行
- [ ] 文档完整且准确