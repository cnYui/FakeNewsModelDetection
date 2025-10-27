#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
测试文本增强功能对模型性能的影响
使用小数据集运行模型，对比有无文本增强的效果
"""

import os
import sys
import argparse
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 导入自定义模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from chinese_text_augmentation import ChineseTextAugmenter

# 设置随机种子，确保结果可复现
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 加载小数据集
def load_small_dataset(data_path, max_samples=100):
    df = pd.read_csv(data_path)
    if max_samples and len(df) > max_samples:
        df = df.sample(max_samples, random_state=42).reset_index(drop=True)
    return df

# 测试文本增强
def test_text_augmentation(text_samples, augmenter):
    original_texts = []
    augmented_texts = []
    
    for text in text_samples:
        original_texts.append(text)
        augmented_text = augmenter.synonym_replacement(text)
        augmented_texts.append(augmented_text)
        
        # 如果文本有变化，打印对比
        if text != augmented_text:
            print(f"\n原文: {text}")
            print(f"增强: {augmented_text}")
    
    # 计算增强率（有多少文本被成功增强）
    changed_count = sum(1 for orig, aug in zip(original_texts, augmented_texts) if orig != aug)
    augmentation_rate = changed_count / len(text_samples) * 100
    print(f"\n文本增强率: {augmentation_rate:.2f}% ({changed_count}/{len(text_samples)})")
    
    return augmented_texts

# 运行模型测试
def run_model_test(args):
    print("\n=== 开始测试文本增强功能 ===")
    
    # 加载小数据集
    print(f"\n加载数据集: {args.data_path}")
    df = load_small_dataset(args.data_path, args.max_samples)
    print(f"加载了 {len(df)} 条数据")
    
    # 创建文本增强器
    augmenter = ChineseTextAugmenter(
        synonym_prob=args.synonym_prob,
        synonym_percent=args.synonym_percent
    )
    print(f"创建文本增强器: 同义词替换概率={args.synonym_prob}, 替换词汇比例={args.synonym_percent}")
    
    # 测试文本增强
    print("\n测试文本增强效果:")
    text_samples = df['text'].tolist()[:10]  # 只展示前10个样本的增强效果
    test_text_augmentation(text_samples, augmenter)
    
    # 这里可以添加模型训练和评估代码
    # 由于完整训练模型需要较长时间，这里只演示文本增强效果
    print("\n=== 文本增强测试完成 ===")
    print("要运行完整模型训练，请使用以下命令:")
    print(f"python fusionModels/train_fusion_model.py \
    --data_dir {os.path.dirname(args.data_path)} \
    --train_file {os.path.basename(args.data_path)} \
    --max_samples {args.max_samples} \
    --augment_text \
    --synonym_prob {args.synonym_prob} \
    --synonym_percent {args.synonym_percent} \
    --epochs 3 \
    --batch_size 8")

# 主函数
def main():
    parser = argparse.ArgumentParser(description='测试文本增强功能')
    parser.add_argument('--data_path', type=str, default='data/train.csv', help='数据集路径')
    parser.add_argument('--max_samples', type=int, default=100, help='最大样本数')
    parser.add_argument('--synonym_prob', type=float, default=0.5, help='同义词替换概率')
    parser.add_argument('--synonym_percent', type=float, default=0.3, help='替换词汇比例')
    
    args = parser.parse_args()
    set_seed(42)
    run_model_test(args)

if __name__ == '__main__':
    main()
