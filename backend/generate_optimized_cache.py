#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
生成优化的模型缓存文件
这个脚本会预先加载模型并将其保存为优化的格式，以加快后续加载速度
"""

import os
import time
import pickle
import hashlib
import json
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer, AutoModel, AutoProcessor,
    CLIPVisionModel, DistilBertModel
)

def get_cache_key(model_name, model_class_name):
    """计算模型缓存键"""
    key = f"{model_name}_{model_class_name}"
    return hashlib.md5(key.encode()).hexdigest()

def save_to_optimized_cache(model, model_name, model_class, optimized_cache_dir):
    """保存模型到优化缓存"""
    try:
        cache_key = get_cache_key(model_name, model_class.__name__)
        cache_path = os.path.join(optimized_cache_dir, f"{cache_key}.pkl")
        
        # 保存模型状态
        start_time = time.time()
        with open(cache_path, 'wb') as f:
            pickle.dump(model.state_dict(), f)
            
        # 保存模型配置
        config_path = os.path.join(optimized_cache_dir, f"{cache_key}_config.json")
        if hasattr(model, 'config'):
            with open(config_path, 'w') as f:
                json.dump(model.config.to_dict(), f)
                
        print(f"优化缓存保存完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"缓存文件大小: {os.path.getsize(cache_path) / (1024 * 1024):.2f} MB")
        return True
    except Exception as e:
        print(f"保存优化缓存失败: {e}")
        return False

def main():
    # 设置缓存目录
    cache_dir = os.path.join('/Users/wujianxiang/Documents/GitHub/models', 'model_cache')
    optimized_cache_dir = os.path.join('/Users/wujianxiang/Documents/GitHub/models', 'optimized_cache')
    
    print(f"使用标准缓存目录: {cache_dir}")
    print(f"使用优化缓存目录: {optimized_cache_dir}")
    
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(optimized_cache_dir, exist_ok=True)
    
    # 要处理的模型列表
    models_to_process = [
        ("distilbert-base-uncased", AutoTokenizer, "文本分词器"),
        ("openai/clip-vit-base-patch32", AutoProcessor, "CLIP处理器"),
        ("distilbert-base-uncased", AutoModel, "文本模型"),
        ("openai/clip-vit-base-patch32", CLIPVisionModel, "图像模型")
    ]
    
    # 处理每个模型
    for model_name, model_class, model_desc in models_to_process:
        print(f"\n{'='*50}")
        print(f"处理 {model_desc} ({model_name})")
        print(f"{'='*50}")
        
        # 检查是否已经有优化缓存
        cache_key = get_cache_key(model_name, model_class.__name__)
        cache_path = os.path.join(optimized_cache_dir, f"{cache_key}.pkl")
        
        if os.path.exists(cache_path):
            print(f"优化缓存已存在: {cache_path}")
            print(f"缓存文件大小: {os.path.getsize(cache_path) / (1024 * 1024):.2f} MB")
            continue
        
        # 加载模型
        try:
            print(f"正在加载 {model_name}...")
            start_time = time.time()
            
            # 检查缓存目录中是否有模型文件
            model_path = os.path.join(cache_dir, f'models--{model_name.replace("/", "--")}')
            if os.path.exists(model_path):
                print(f'找到本地缓存: {model_path}')
                # 计算缓存大小
                total_size = sum(f.stat().st_size for f in Path(model_path).rglob('*') if f.is_file())
                print(f'缓存大小: {total_size / (1024 * 1024):.2f} MB')
            else:
                print(f'警告: 本地缓存不存在: {model_path}')
            
            # 加载模型
            model = model_class.from_pretrained(model_name, cache_dir=cache_dir)
            load_time = time.time() - start_time
            print(f"{model_name} 加载成功，耗时: {load_time:.2f}秒")
            
            # 保存到优化缓存
            save_to_optimized_cache(model, model_name, model_class, optimized_cache_dir)
            
        except Exception as e:
            print(f"处理 {model_name} 失败: {e}")
    
    print("\n所有模型处理完成！")

if __name__ == "__main__":
    main()
