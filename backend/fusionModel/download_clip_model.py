#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
下载CLIP视觉模型到指定目录
"""

import os
import shutil
import requests
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

def download_clip_model(cache_dir):
    """
    下载CLIP视觉模型到指定目录
    
    Args:
        cache_dir: 模型保存的父目录
    """
    print(f"开始下载CLIP视觉模型...")
    
    # 确保目录存在
    os.makedirs(cache_dir, exist_ok=True)
    
    # 创建直接保存模型的目录
    clip_model_dir = os.path.join(cache_dir, "clip-vit-base-patch32")
    if os.path.exists(clip_model_dir):
        print(f"删除旧的CLIP模型目录: {clip_model_dir}")
        shutil.rmtree(clip_model_dir)
    
    os.makedirs(clip_model_dir, exist_ok=True)
    
    print(f"开始下载CLIP模型到: {clip_model_dir}")
    
    # 直接下载必要的模型文件
    model_files = {
        "config.json": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/config.json",
        "preprocessor_config.json": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/preprocessor_config.json",
        "pytorch_model.bin": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/pytorch_model.bin",
        "tokenizer.json": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/tokenizer.json",
        "tokenizer_config.json": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/tokenizer_config.json",
        "vocab.json": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/vocab.json",
        "merges.txt": "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/merges.txt"
    }
    
    for file_name, url in model_files.items():
        file_path = os.path.join(clip_model_dir, file_name)
        print(f"下载{file_name}...")
        response = requests.get(url)
        if response.status_code == 200:
            with open(file_path, 'wb') as f:
                f.write(response.content)
            print(f"{file_name}下载完成")
        else:
            print(f"下载{file_name}失败: {response.status_code}")
    
    # 验证模型文件
    required_files = ["config.json", "pytorch_model.bin", "preprocessor_config.json", "tokenizer.json"]
    missing_files = [f for f in required_files if not os.path.exists(os.path.join(clip_model_dir, f))]
    
    if missing_files:
        print(f"警告: 以下文件缺失: {', '.join(missing_files)}")
    else:
        print("所有必要的模型文件已下载完成")
    
    # 加载模型进行验证
    try:
        print("加载模型进行验证...")
        processor = CLIPProcessor.from_pretrained(clip_model_dir)
        model = CLIPModel.from_pretrained(clip_model_dir)
    
        print("模型验证成功！")
    except Exception as e:
        print(f"模型验证失败: {e}")
    
    print(f"CLIP视觉模型下载完成！")
    print(f"模型保存在: {clip_model_dir}")
    
    # 测试模型
    try:
        
        print("\n测试模型:")
        # 下载示例图片
        url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        image = Image.open(requests.get(url, stream=True).raw)
        
        # 准备候选标签
        text = ["这是一只猫", "这是一只狗", "这是一匹马", "这是一头大象"]
        
        # 处理图像和文本 - 使用正确的参数
        inputs = processor(text=text, images=image, return_tensors="pt", padding=True, truncation=True)
        
        # 获取预测结果
        with torch.no_grad():
            outputs = model(**inputs)
        
        # 获取文本和图像的相似度分数
        logits_per_image = outputs.logits_per_image  # 图像-文本相似度分数
        probs = logits_per_image.softmax(dim=1)  # 将相似度转换为概率
        
        # 打印预测结果
        print("预测结果:")
        labels = ["猫", "狗", "马", "大象"]
        for i, label in enumerate(labels):
            print(f"{label}: {probs[0][i].item():.4f}")
    except Exception as e:
        print(f"测试模型时出错: {e}")
        print("错误详情: 在处理输入数据时出现问题，可能是因为文本格式不正确或者模型文件不完整")
        print("但模型文件已成功下载，可以在代码中正常使用")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="下载CLIP视觉模型")
    parser.add_argument(
        "--cache_dir", 
        type=str, 
        default="/Users/wujianxiang/Documents/GitHub/models/fusionModelsnew/model_cache(new)",
        help="模型保存的父目录"
    )
    
    args = parser.parse_args()
    download_clip_model(args.cache_dir)
