# 多模态新闻真实性检测系统

这是一个基于深度学习的多模态新闻真实性检测系统，能够自动分析新闻文本和图片，判断新闻的真实性。

## 功能特点

- 支持中英文新闻的真伪检测
- 多模态融合分析，同时处理文本和图像信息
- 使用BERT、ResNet、CLIP等先进模型进行特征提取
- 提供Web界面，方便用户使用
- 实时显示检测结果和置信度
- 支持图片上传和预览，并可关闭已上传图片

## 系统要求

- Python 3.8+
- PyTorch 1.8+
- Flask
- transformers
- Pillow
- numpy

## 安装依赖

```bash
pip install flask flask-cors torch torchvision transformers pillow numpy
```

## 项目结构

```
毕业设计/
├── app.py                      # Flask后端服务
├── FusionModelDetection.py     # 多模态融合检测模型
├── load_fusion_model.py        # 模型加载工具
├── check_model.py              # 模型检查工具
├── monitor.html                # 检测界面
├── index.html                  # 登录界面
├── register.html               # 注册界面
├── fusionModel/                # 融合模型定义
│   └── TransformerFusionModel.py  # 多模态Transformer模型
└── models/                     # 模型保存目录
    └── fusion_model.pth        # 预训练的融合模型
```

## 使用说明

1. 进入项目目录：
   ```bash
   cd 毕业设计
   ```

2. 安装所需依赖：
   ```bash
   pip3 install flask flask-cors torch torchvision transformers pillow numpy
   ```

3. 启动后端服务：
   ```bash
   # macOS/Linux系统：
   python3 app.py

   # Windows系统：
   python app.py
   ```
   
   成功启动后，你会看到类似以下输出：
   ```
   正在检查模型...
   模型目录: /path/to/models
   加载融合模型...
   正在加载融合模型...
   融合模型加载成功!
   融合模型加载完成
   融合模型加载成功，启动服务器...
   * Running on http://0.0.0.0:5001
   ```

4. 访问系统：
   - 打开浏览器访问 http://localhost:5001
   - 在登录界面输入用户名和密码
   - 进入检测界面后，输入新闻内容并上传相关图片
   - 点击"开始检测"按钮获取结果

## 常见问题

1. 如果遇到"模块未找到"错误，请确保已正确安装所有依赖：
   ```bash
   pip3 list | grep -E "flask|torch|transformers|pillow|numpy"
   ```

2. 如果端口 5001 被占用，可以修改 `app.py` 中的端口号：
   ```python
   app.run(host='0.0.0.0', port=5001, debug=True)
   ```

3. 如果遇到模型加载失败，请确保 `models` 目录存在并包含所需的模型文件，或让系统重新训练模型。

## 检测结果说明

系统会返回以下信息：
- 新闻真伪判断（真实/虚假）
- 检测置信度
- 详细概率分析
  - 虚假新闻概率
  - 真实新闻概率

## 模型说明

系统使用了多个深度学习模型进行综合分析：
- BERT
- ResNet
- CLIP

## 注意事项

1. 首次运行时，系统会自动加载预训练模型，这可能需要一些时间
2. 确保数据目录中包含必要的训练数据文件
3. 检测结果仅供参考，请结合其他信息源进行判断

## 最近更新

### 模型优化
- 优化了模型的加载速度和检测精度
- 使用了新的模型结构和参数配置

### 界面改进
- 改进了界面的用户体验和交互性
- 添加了新的功能和特性

## 开发者信息

如有问题或建议，请联系项目维护者。