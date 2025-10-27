#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用Optuna进行超参数调优
优化融合模型的训练超参数
"""

import os
import sys
import json
import torch
import optuna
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
    create_fusion_model, set_seed
)

def objective(trial, args):
    """
    Optuna优化目标函数
    
    Args:
        trial: Optuna试验对象
        args: 命令行参数
        
    Returns:
        val_acc: 验证集准确率
    """
    # 设置随机种子
    set_seed(42)
    
    # 设置设备
    device = setup_device(args.device)
    
    # 超参数搜索空间
    lr = trial.suggest_float("learning_rate", 1e-6, 1e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    fusion_dim = trial.suggest_categorical("fusion_dim", [128, 256, 512])
    num_encoder_layers = trial.suggest_int("num_encoder_layers", 1, 2)
    num_heads = trial.suggest_categorical("num_heads", [2, 4, 8])
    batch_size = trial.suggest_categorical("batch_size", [8, 16])
    gradient_accumulation_steps = trial.suggest_int("gradient_accumulation_steps", 4, 8)
    scheduler_type = trial.suggest_categorical("scheduler_type", ["linear", "cosine"])
    
    # 更新参数
    args.lr = lr
    args.weight_decay = weight_decay
    args.fusion_dim = fusion_dim
    args.batch_size = batch_size
    args.gradient_accumulation_steps = gradient_accumulation_steps
    args.scheduler_type = scheduler_type
    
    # 加载模型和数据
    try:
        # 主动清理内存
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        
        # 加载模型
        text_model, image_model, bert_tokenizer, clip_tokenizer, clip_processor = load_models(args)
        
        # 创建数据集
        train_dataset, val_dataset, test_dataset = create_datasets(
            args, bert_tokenizer, clip_tokenizer
        )
        
        # 创建数据加载器
        train_loader, val_loader, test_loader = create_dataloaders(
            train_dataset, val_dataset, test_dataset, batch_size
        )
        
        # 创建融合模型
        model = create_fusion_model(
            args, device
        )
        
        # 修改模型的dropout和其他参数
        model.fusion_model.dropout = dropout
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
        
        # 设置训练轮数为5
        actual_epochs = min(args.num_epochs, 5)  # 最多训练5个epoch
        
        # 训练模型
        model, history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_epochs=actual_epochs,
            lr=lr,
            weight_decay=weight_decay,
            gradient_accumulation_steps=gradient_accumulation_steps,
            early_stopping_patience=args.early_stopping_patience,
            scheduler_type=scheduler_type,
            fusion_model_path=f"models/tuning/fusion_model_trial_{trial.number}.pth"
        )
        
        # 获取最佳验证准确率
        val_acc = max(history['val_acc'])
        
        # 在测试集上评估
        metrics = evaluate_model(model, test_loader, device)
        test_acc = metrics['accuracy']
        
        # 记录结果
        trial.set_user_attr("val_acc", float(val_acc))
        trial.set_user_attr("test_acc", float(test_acc))
        trial.set_user_attr("test_precision", float(metrics['precision']))
        trial.set_user_attr("test_recall", float(metrics['recall']))
        trial.set_user_attr("test_f1", float(metrics['f1']))
        
        # 清理内存
        del model, train_loader, val_loader, test_loader
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        
        # 强制进行一次完整的垃圾回收
        for _ in range(3):
            gc.collect()
        torch.cuda.empty_cache()
        
        return val_acc
        
    except Exception as e:
        print(f"试验 {trial.number} 失败: {e}")
        import traceback
        print(traceback.format_exc())
        return 0.0  # 失败时返回0

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="超参数调优")
    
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
    parser.add_argument("--num_epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--early_stopping_patience", type=int, default=3, help="早停耐心值")
    
    # 调优参数
    parser.add_argument("--n_trials", type=int, default=20, help="Optuna试验次数")
    parser.add_argument("--study_name", type=str, default="fusion_model_tuning", help="Optuna研究名称")
    parser.add_argument("--storage", type=str, default=None, help="Optuna存储URL")
    
    # 解析参数
    args = parser.parse_args()
    
    # 确保输出目录存在
    os.makedirs("models/tuning", exist_ok=True)
    
    # 创建Optuna研究
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction="maximize",
        load_if_exists=True
    )
    
    # 开始优化
    study.optimize(lambda trial: objective(trial, args), n_trials=args.n_trials)
    
    # 打印最佳参数
    print("\n" + "="*50)
    print("最佳超参数:")
    print("-"*50)
    best_trial = study.best_trial
    for key, value in best_trial.params.items():
        print(f"{key}: {value}")
    
    # 打印最佳性能
    print("\n" + "="*50)
    print("最佳性能:")
    print("-"*50)
    print(f"验证集准确率: {best_trial.user_attrs['val_acc']:.4f}")
    print(f"测试集准确率: {best_trial.user_attrs['test_acc']:.4f}")
    print(f"测试集精确率: {best_trial.user_attrs['test_precision']:.4f}")
    print(f"测试集召回率: {best_trial.user_attrs['test_recall']:.4f}")
    print(f"测试集F1值: {best_trial.user_attrs['test_f1']:.4f}")
    
    # 保存结果
    results = {
        "best_params": best_trial.params,
        "best_performance": {
            "val_acc": best_trial.user_attrs['val_acc'],
            "test_acc": best_trial.user_attrs['test_acc'],
            "test_precision": best_trial.user_attrs['test_precision'],
            "test_recall": best_trial.user_attrs['test_recall'],
            "test_f1": best_trial.user_attrs['test_f1']
        },
        "all_trials": [
            {
                "number": trial.number,
                "params": trial.params,
                "value": trial.value,
                "user_attrs": trial.user_attrs
            }
            for trial in study.trials
        ]
    }
    
    # 保存结果到JSON文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = f"models/tuning/tuning_results_{timestamp}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\n调优结果已保存到 {results_path}")
    
    # 创建最佳参数配置文件
    config_path = f"models/tuning/best_config_{timestamp}.json"
    with open(config_path, 'w') as f:
        json.dump(best_trial.params, f, indent=4)
    print(f"最佳配置已保存到 {config_path}")

if __name__ == "__main__":
    main()
