#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
下载ResNet-18模型到model_cache文件夹
"""

import os
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

# 设置模型缓存目录
model_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_cache')
os.makedirs(model_cache_dir, exist_ok=True)

print(f"开始下载ResNet-18模型到: {model_cache_dir}")

# 下载并保存模型处理器
print("下载模型处理器...")
processor = AutoImageProcessor.from_pretrained("microsoft/resnet-18", cache_dir=model_cache_dir)
processor_save_path = os.path.join(model_cache_dir, 'resnet18_processor')
processor.save_pretrained(processor_save_path)
print(f"处理器已保存到: {processor_save_path}")

# 下载并保存模型
print("下载模型...")
model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-18", cache_dir=model_cache_dir)
model_save_path = os.path.join(model_cache_dir, 'resnet18_model')
model.save_pretrained(model_save_path)
print(f"模型已保存到: {model_save_path}")

# 验证模型是否可以加载
print("验证模型加载...")
try:
    loaded_processor = AutoImageProcessor.from_pretrained(processor_save_path)
    loaded_model = AutoModelForImageClassification.from_pretrained(model_save_path)
    print("模型验证成功！可以从本地加载模型。")
    
    # 打印模型信息
    print(f"\n模型信息:")
    print(f"类别数量: {len(model.config.id2label)}")
    print(f"模型类型: {model.config.model_type}")
    print(f"隐藏层大小: {model.config.hidden_size}")
    
    # 打印部分类别示例
    print("\n部分类别示例:")
    for i in range(min(5, len(model.config.id2label))):
        print(f"  {i}: {model.config.id2label[i]}")
    
    print("\n下载和验证完成！现在可以在代码中使用以下路径加载模型:")
    print(f"处理器路径: {processor_save_path}")
    print(f"模型路径: {model_save_path}")
    
    print("\n示例代码:")
    print("from transformers import AutoImageProcessor, AutoModelForImageClassification")
    print(f"processor = AutoImageProcessor.from_pretrained('{processor_save_path}')")
    print(f"model = AutoModelForImageClassification.from_pretrained('{model_save_path}')")
    
except Exception as e:
    print(f"模型验证失败: {e}")
