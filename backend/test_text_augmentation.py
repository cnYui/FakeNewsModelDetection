#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
测试中文文本增强功能
"""

import pandas as pd
from chinese_text_augmentation import ChineseTextAugmenter
import os
import random

# 设置随机种子
random.seed(42)

def main():
    # 加载数据集
    print("正在加载数据集...")
    dev_posts_path = '/Users/wujianxiang/Downloads/tw_dataset/twitter_dataset/devset/posts.txt'
    
    try:
        df = pd.read_csv(
            dev_posts_path,
            delimiter='\t',
            quoting=3,  # QUOTE_NONE
            encoding='utf-8',
            escapechar='\\'
        )
        print(f"数据集加载完成，共有{len(df)}条记录")
    except Exception as e:
        print(f"加载数据集时出错: {str(e)}")
        raise
    
    # 初始化文本增强器
    print("初始化中文文本增强器...")
    text_augmenter = ChineseTextAugmenter(
        synonym_prob=1.0,  # 100%的概率进行同义词替换（用于测试）
        synonym_percent=0.3  # 替换30%的词
    )
    
    # 随机选择10条记录进行测试
    sample_size = min(10, len(df))
    samples = df.sample(n=sample_size, random_state=42)
    
    print("\n测试文本增强效果:")
    print("-" * 80)
    
    for i, row in samples.iterrows():
        text = row['post_text'] if 'post_text' in row else row['text']
        label = row['label'] if 'label' in row else 'unknown'
        
        # 进行文本增强
        augmented_text = text_augmenter.augment(text)
        
        # 打印原文和增强后的文本
        print(f"样本 {i+1} (标签: {label})")
        print(f"原文: {text[:200]}{'...' if len(text) > 200 else ''}")
        print(f"增强: {augmented_text[:200]}{'...' if len(augmented_text) > 200 else ''}")
        print("-" * 80)
    
    # 测试批量增强
    print("\n测试批量增强:")
    texts = [row['post_text'] if 'post_text' in row else row['text'] for _, row in samples.iterrows()]
    augmented_texts = text_augmenter.batch_augment(texts, n_aug=1)
    print(f"原始文本数量: {len(texts)}")
    print(f"增强后文本数量: {len(augmented_texts)}")

if __name__ == "__main__":
    main()
