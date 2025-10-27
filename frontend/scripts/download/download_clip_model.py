# 下载CLIP模型并保存到本地缓存目录
import os
import torch
from transformers import CLIPProcessor, CLIPVisionModel

# 设置缓存目录
CACHE_DIR = '/Users/wujianxiang/Documents/GitHub/models/model_cache'
CLIP_MODEL_DIR = os.path.join(CACHE_DIR, 'clip-vit-base-patch32')

# 创建缓存目录
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(CLIP_MODEL_DIR, exist_ok=True)

print(f"开始下载CLIP模型到本地目录: {CLIP_MODEL_DIR}")

try:
    # 下载CLIP视觉模型
    model = CLIPVisionModel.from_pretrained('openai/clip-vit-base-patch32')
    processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    
    # 保存到本地
    model.save_pretrained(CLIP_MODEL_DIR)
    processor.save_pretrained(CLIP_MODEL_DIR)
    
    print(f"成功下载并保存CLIP模型到: {CLIP_MODEL_DIR}")
    print("现在可以在离线状态下使用该模型")
    
    # 验证模型是否可用
    test_model = CLIPVisionModel.from_pretrained(CLIP_MODEL_DIR)
    print("模型验证成功！")
    
except Exception as e:
    print(f"下载或保存CLIP模型时出错: {e}")
