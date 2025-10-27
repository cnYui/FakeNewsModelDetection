#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用最佳超参数训练融合模型
基于超参数调优结果，使用最佳参数配置训练模型
"""

import os
import sys
import json
import torch
import argparse
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入自定义模块
from fusionModelsnew.train_fusion_model import (
    setup_device, load_models, create_datasets, create_dataloaders, train_model, evaluate_model,
    create_fusion_model, set_seed, plot_training_history
)

def load_best_params(config_path):
    """
    加载最佳参数配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        best_params: 最佳参数字典
    """
    try:
        with open(config_path, 'r') as f:
            best_params = json.load(f)
        print(f"成功加载最佳参数配置: {config_path}")
        return best_params
    except Exception as e:
        print(f"加载最佳参数配置失败: {e}")
        return {}

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="使用最佳超参数训练融合模型")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, default="/root/models/data", help="数据目录")
    parser.add_argument("--train_file", type=str, default="train.csv", help="训练文件")
    parser.add_argument("--val_file", type=str, default="val.csv", help="验证文件")
    parser.add_argument("--test_file", type=str, default="test.csv", help="测试文件")
    parser.add_argument("--images_dir", type=str, default="/root/models/data/images", help="图像目录")
    parser.add_argument("--test_images_dir", type=str, default=None, help="测试图像目录（如果与训练图像目录不同）")
    parser.add_argument("--max_samples", type=int, default=None, help="最大样本数，用于调试")
    
    # 模型参数
    parser.add_argument("--text_model_path", type=str, default='/root/models/testWordModel/models/text_model_chinese_cuda.pth', help="文本模型路径")
    parser.add_argument("--image_model_path", type=str, default='/root/models/testPictureModel/models/fake_news_image_model.pth', help="图像模型路径")
    parser.add_argument("--model_cache_dir", type=str, default="/root/models/model_cache", help="模型缓存目录")
    parser.add_argument("--fusion_model_path", type=str, default="/root/models/fusionModelsnew/models/fusion_model_best.pth", help="融合模型保存路径")
    parser.add_argument("--device", type=str, default="cuda", help="设备：cuda, cpu, mps 或 auto")
    
    # 训练参数
    parser.add_argument("--num_epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--early_stopping_patience", type=int, default=3, help="早停耐心值")
    
    # 参数配置
    parser.add_argument("--config_path", type=str, required=True, help="最佳参数配置文件路径")
    
    # 解析参数
    args = parser.parse_args()
    
    # 加载最佳参数
    best_params = load_best_params(args.config_path)
    if not best_params:
        print("未能加载最佳参数，使用默认参数")
        best_params = {
            "learning_rate": 5.21e-05,
            "weight_decay": 1e-4,
            "dropout": 0.33,
            "fusion_dim": 512,
            "num_encoder_layers": 2,
            "num_heads": 8,
            "batch_size": 32,
            "gradient_accumulation_steps": 2,
            "scheduler_type": "cosine"
        }
    
    # 打印最佳参数
    print("\n" + "="*50)
    print("使用以下参数训练模型:")
    print("-"*50)
    for key, value in best_params.items():
        print(f"{key}: {value}")
    print("="*50 + "\n")
    
    # 更新参数
    args.lr = best_params.get("learning_rate", 5.21e-05)
    args.weight_decay = best_params.get("weight_decay", 1e-4)
    args.fusion_dim = best_params.get("fusion_dim", 512)
    args.batch_size = best_params.get("batch_size", 32)
    args.gradient_accumulation_steps = best_params.get("gradient_accumulation_steps", 2)
    args.scheduler_type = best_params.get("scheduler_type", "cosine")
    
    # 设置随机种子
    set_seed(42)
    
    # 设置设备
    device = setup_device(args.device)
    
    # 打印CUDA信息
    if torch.cuda.is_available():
        print(f"CUDA是否可用: {torch.cuda.is_available()}")
        print(f"CUDA设备数量: {torch.cuda.device_count()}")
        print(f"当前CUDA设备: {torch.cuda.current_device()}")
        print(f"CUDA设备名称: {torch.cuda.get_device_name(0)}")
    
    # 加载模型
    text_model, image_model, bert_tokenizer, clip_tokenizer, clip_processor = load_models(args)
    
    # 创建数据集
    train_dataset, val_dataset, test_dataset = create_datasets(
        args, bert_tokenizer, clip_tokenizer
    )
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, args.batch_size
    )
    
    # 创建融合模型
    model = create_fusion_model(
        args, device
    )
    
    # 修改模型的dropout和其他参数
    dropout = best_params.get("dropout", 0.33)
    num_encoder_layers = best_params.get("num_encoder_layers", 2)
    num_heads = best_params.get("num_heads", 8)
    
    # 应用dropout参数
    if hasattr(model.fusion_model, 'dropout'):
        model.fusion_model.dropout = dropout
    
    # 应用Transformer层数参数
    if hasattr(model.fusion_model, 'cross_modal_transformer'):
        if hasattr(model.fusion_model.cross_modal_transformer, 'transformer_encoder'):
            # 修改Transformer层数
            new_encoder_layers = []
            for i in range(num_encoder_layers):
                if i < len(model.fusion_model.cross_modal_transformer.transformer_encoder.layers):
                    new_encoder_layers.append(model.fusion_model.cross_modal_transformer.transformer_encoder.layers[i])
                else:
                    # 复制最后一层
                    new_encoder_layers.append(model.fusion_model.cross_modal_transformer.transformer_encoder.layers[-1])
            model.fusion_model.cross_modal_transformer.transformer_encoder.layers = torch.nn.ModuleList(new_encoder_layers)
    
    # 确保模型在正确的设备上
    model = model.to(device)
    
    # 训练模型
    print(f"\n开始使用最佳参数训练模型...")
    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=args.num_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        early_stopping_patience=args.early_stopping_patience,
        scheduler_type=args.scheduler_type,
        fusion_model_path=args.fusion_model_path
    )
    
    # 评估模型
    metrics = evaluate_model(model, test_loader, device)
    
    # 打印评估结果
    print("\n" + "="*50)
    print("最终评估结果:")
    print("-"*50)
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"精确率: {metrics['precision']:.4f}")
    print(f"召回率: {metrics['recall']:.4f}")
    print(f"F1值:   {metrics['f1']:.4f}")
    print("="*50)
    
    # 保存评估结果
    results = {
        'best_params': best_params,
        'test_metrics': {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1': float(metrics['f1'])
        },
        'confusion_matrix': metrics['confusion_matrix'].tolist(),
        'history': {
            'train_loss': [float(loss) for loss in history['train_loss']],
            'train_acc': [float(acc) for acc in history['train_acc']],
            'val_loss': [float(loss) for loss in history['val_loss']],
            'val_acc': [float(acc) for acc in history['val_acc']]
        }
    }
    
    # 保存结果到JSON文件
    results_path = os.path.splitext(args.fusion_model_path)[0] + "_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"评估结果已保存到 {results_path}")
    
    # 绘制训练历史
    history_path = os.path.splitext(args.fusion_model_path)[0] + "_history.png"
    plot_training_history(history, history_path)
    
    print("模型训练和评估完成")

if __name__ == "__main__":
    main()
