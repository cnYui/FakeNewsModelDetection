#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用训练好的融合模型对单条数据进行测试
"""

import os
import sys
import torch
import argparse
from PIL import Image
import pandas as pd
import numpy as np
from transformers import DistilBertTokenizer, CLIPTokenizer, CLIPProcessor

# 添加项目根目录到路径
sys.path.append('/Users/wujianxiang/Documents/GitHub/models')

# 导入训练脚本中的函数
from fusionModels.train_fusion_model import (
    setup_mps_device, 
    create_fusion_model
)
from testWordModel.TextProcessingModel import TextProcessingModel
from testPictureModel.ImageProcessingModel import ImageProcessingModel


def test_single_sample(image_path, text, label, model_path):
    """
    使用训练好的融合模型对单条数据进行测试
    
    Args:
        image_path: 图像路径
        text: 文本内容
        label: 标签（0表示真实新闻，1表示假新闻）
        model_path: 模型路径
    
    Returns:
        预测结果和概率
    """
    # 设置设备
    device = setup_mps_device()
    print(f"使用设备: {device}")
    
    # 加载分词器和处理器
    print("加载预训练模型和处理器...")
    bert_tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased', local_files_only=True)
    clip_tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32', local_files_only=True)
    
    # 加载CLIP处理器
    try:
        # 从预训练模型加载
        clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32', local_files_only=True)
    except Exception as e:
        print(f"加载CLIP处理器失败: {e}")
        # 使用默认的处理器
        from transformers import CLIPImageProcessor
        clip_processor = CLIPProcessor(
            tokenizer=clip_tokenizer,
            image_processor=CLIPImageProcessor.from_pretrained('openai/clip-vit-base-patch32', local_files_only=True)
        )
    
    # 创建文本和图像模型
    print("创建文本和图像模型...")
    # 创建文本模型
    text_model = TextProcessingModel(
        bert_model_path='distilbert-base-uncased',
        clip_model_path='openai/clip-vit-base-patch32',
        use_local_models=True
    )
    
    # 创建图像模型
    image_model = ImageProcessingModel(
        clip_model_path='openai/clip-vit-base-patch32',
        use_local_models=True,
        fast_mode=True
    )
    
    # 设置为评估模式
    text_model.eval()
    image_model.eval()
    
    # 移动模型到指定设备
    text_model.to(device)
    image_model.to(device)
    
    # 创建融合模型
    print("创建融合模型...")
    fusion_model = create_fusion_model(
        text_model=text_model,
        image_model=image_model,
        fusion_dim=512,
        num_classes=2
    )
    
    # 加载模型状态字典
    print(f"从 {model_path} 加载模型...")
    try:
        state_dict = torch.load(model_path, map_location=device)
        # 如果是完整的检查点，提取model_state_dict
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        
        # 尝试直接加载模型状态字典
        fusion_model.load_state_dict(state_dict, strict=False)
        print("模型状态字典加载成功 (非严格模式)")
    except Exception as e:
        print(f"加载模型状态字典时出错: {e}")
        print("尝试手动匹配参数...")
        
        # 手动匹配参数
        state_dict = torch.load(model_path, map_location=device)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        
        # 只加载形状匹配的参数
        model_dict = fusion_model.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(pretrained_dict)
        fusion_model.load_state_dict(model_dict, strict=False)
        print(f"部分加载模型状态字典，成功加载 {len(pretrained_dict)}/{len(model_dict)} 个参数")
    
    fusion_model.to(device)
    fusion_model.eval()
    
    # 处理输入数据
    print("处理输入数据...")
    # 处理文本
    bert_inputs = bert_tokenizer(text, return_tensors="pt", max_length=512, padding="max_length", truncation=True)
    clip_text_inputs = clip_tokenizer(text, return_tensors="pt", max_length=77, padding="max_length", truncation=True)
    
    # 处理图像
    try:
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        # 处理图像用于ResNet
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        resnet_image = transform(image).unsqueeze(0)
        
        # 处理图像用于CLIP
        clip_image_inputs = clip_processor(images=image, return_tensors="pt")
    except Exception as e:
        print(f"处理图像时出错: {e}")
        # 创建默认图像
        print("创建默认图像...")
        resnet_image = torch.zeros(1, 3, 224, 224)
        clip_image_inputs = {"pixel_values": torch.zeros(1, 3, 224, 224)}
    
    # 移动输入到设备
    bert_input_ids = bert_inputs["input_ids"].to(device)
    bert_attention_mask = bert_inputs["attention_mask"].to(device)
    clip_input_ids = clip_text_inputs["input_ids"].to(device)
    clip_attention_mask = clip_text_inputs["attention_mask"].to(device)
    resnet_image = resnet_image.to(device)
    clip_pixel_values = clip_image_inputs["pixel_values"].to(device)
    
    # 进行预测
    print("进行预测...")
    with torch.no_grad():
        outputs, _ = fusion_model(
            bert_input_ids=bert_input_ids,
            bert_attention_mask=bert_attention_mask,
            clip_input_ids=clip_input_ids,
            clip_attention_mask=clip_attention_mask,
            resnet_image=resnet_image,
            clip_pixel_values=clip_pixel_values
        )
        
        # 获取预测结果
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        probability = probabilities[0][predicted_class].item()
    
    # 输出结果
    class_names = ["真实新闻", "假新闻"]
    print(f"\n预测结果: {class_names[predicted_class]} (置信度: {probability:.4f})")
    print(f"实际标签: {class_names[int(label)]}")
    
    return predicted_class, probability


def main():
    parser = argparse.ArgumentParser(description='使用训练好的融合模型对单条数据进行测试')
    parser.add_argument('--image_path', type=str, required=True, help='图像路径')
    parser.add_argument('--text', type=str, required=True, help='文本内容')
    parser.add_argument('--label', type=int, required=True, help='标签（0表示真实新闻，1表示假新闻）')
    parser.add_argument('--model_path', type=str, required=True, help='模型路径')
    
    args = parser.parse_args()
    
    test_single_sample(
        image_path=args.image_path,
        text=args.text,
        label=args.label,
        model_path=args.model_path
    )


if __name__ == '__main__':
    main()
