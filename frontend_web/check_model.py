#!/usr/bin/env python
# -*- coding: utf-8 -*-

import torch
import sys
import traceback
import os

# 获取当前脚本所在目录的绝对路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 设置模型路径
MODEL_DIR = os.path.join(SCRIPT_DIR, 'models')
FUSION_MODEL_PATH = os.path.join(MODEL_DIR, 'fusion_model.pth')

# 导入融合模型定义
sys.path.append(SCRIPT_DIR)

try:
    from fusionModel.TransformerFusionModel import MultiModalFusionTransformer
    
    print("正在检查模型文件...")
    checkpoint = torch.load(FUSION_MODEL_PATH, map_location='cpu')
    print(f"模型文件加载成功，包含以下键: {list(checkpoint.keys())}")
    
    print("\n正在创建模型实例...")
    model = MultiModalFusionTransformer(
        bert_dim=768,
        clip_text_dim=512,
        resnet_dim=512,
        clip_vision_dim=1280,
        fusion_dim=512,
        num_heads=8,
        num_encoder_layers=2,
        dim_feedforward=2048,
        dropout=0.1,
        num_classes=2
    )
    
    print("\n正在加载模型权重...")
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("模型权重加载成功！")
    except Exception as e:
        print(f"加载模型权重失败: {e}")
        print("\n详细错误信息:")
        traceback.print_exc()
        
        # 检查模型结构和权重的匹配情况
        print("\n检查模型结构和权重的匹配情况...")
        model_state_dict = model.state_dict()
        checkpoint_state_dict = checkpoint['model_state_dict']
        
        # 检查缺失的键
        missing_keys = [k for k in model_state_dict.keys() if k not in checkpoint_state_dict]
        if missing_keys:
            print(f"\n模型中存在但权重文件中缺失的键: {missing_keys}")
        
        # 检查多余的键
        unexpected_keys = [k for k in checkpoint_state_dict.keys() if k not in model_state_dict]
        if unexpected_keys:
            print(f"\n权重文件中存在但模型中缺失的键: {unexpected_keys}")
        
        # 检查形状不匹配的键
        shape_mismatch = [k for k in model_state_dict.keys() if k in checkpoint_state_dict and model_state_dict[k].shape != checkpoint_state_dict[k].shape]
        if shape_mismatch:
            print("\n形状不匹配的键:")
            for k in shape_mismatch:
                print(f"  {k}: 模型形状 {model_state_dict[k].shape}, 权重形状 {checkpoint_state_dict[k].shape}")
    
except ImportError as e:
    print(f"导入融合模型失败: {e}")
    traceback.print_exc()
except Exception as e:
    print(f"发生未知错误: {e}")
    traceback.print_exc()
