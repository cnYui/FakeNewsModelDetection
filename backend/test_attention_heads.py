#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
测试增加注意力头数量对模型性能的影响
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
import logging
import argparse
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torchvision import transforms
from transformers import BertTokenizer, CLIPTokenizer, CLIPProcessor

# 添加项目根目录到系统路径
root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root_dir)

# 导入模型和数据集
from fusionModels.train_fusion_model import MultiModalDataset, setup_mps_device
from testWordModel.TextProcessingModel import TextProcessingModel
from testPictureModel.ImageProcessingModel import ImageProcessingModel
from fusionModels.TransformerFusionModel import create_fusion_model

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# 设置随机种子
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 训练模型
def train_model(model, train_loader, val_loader, device, num_epochs=5, lr=2e-5, weight_decay=1e-4):
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': []
    }
    
    # 最佳模型状态
    best_val_f1 = 0.0
    best_model_state = None
    
    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        # 训练阶段
        train_progress = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch in train_progress:
            # 将数据移到设备上
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            resnet_image = batch['resnet_image'].to(device)
            clip_pixel_values = batch['clip_pixel_values'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, 
                           clip_attention_mask, resnet_image, clip_pixel_values)
            
            # 如果输出是元组，取第一个元素（logits）
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # 计算损失
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            # 更新训练损失
            train_loss += loss.item()
            train_progress.set_postfix({'loss': loss.item()})
        
        # 计算平均训练损失
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            val_progress = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for batch in val_progress:
                # 将数据移到设备上
                bert_input_ids = batch['bert_input_ids'].to(device)
                bert_attention_mask = batch['bert_attention_mask'].to(device)
                clip_input_ids = batch['clip_input_ids'].to(device)
                clip_attention_mask = batch['clip_attention_mask'].to(device)
                resnet_image = batch['resnet_image'].to(device)
                clip_pixel_values = batch['clip_pixel_values'].to(device)
                labels = batch['label'].to(device)
                
                # 前向传播
                outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, 
                               clip_attention_mask, resnet_image, clip_pixel_values)
                
                # 如果输出是元组，取第一个元素（logits）
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                # 计算损失
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # 获取预测结果
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 计算平均验证损失和指标
        val_loss /= len(val_loader)
        val_accuracy = accuracy_score(all_labels, all_preds)
        val_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        
        # 更新历史
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)
        history['val_f1'].append(val_f1)
        
        # 打印指标
        logger.info(f'Epoch {epoch+1}/{num_epochs} - '
                  f'Train Loss: {train_loss:.4f}, '
                  f'Val Loss: {val_loss:.4f}, '
                  f'Val Accuracy: {val_accuracy:.4f}, '
                  f'Val Precision: {val_precision:.4f}, '
                  f'Val Recall: {val_recall:.4f}, '
                  f'Val F1: {val_f1:.4f}')
        
        # 保存最佳模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = model.state_dict().copy()
            logger.info(f'Epoch {epoch+1}: 新的最佳F1分数: {best_val_f1:.4f}')
    
    # 恢复最佳模型状态
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history

# 评估模型
def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        test_progress = tqdm(test_loader, desc='Evaluating')
        for batch in test_progress:
            # 将数据移到设备上
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            resnet_image = batch['resnet_image'].to(device)
            clip_pixel_values = batch['clip_pixel_values'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, 
                           clip_attention_mask, resnet_image, clip_pixel_values)
            
            # 如果输出是元组，取第一个元素（logits）
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # 获取预测结果
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    # 创建结果字典
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist()
    }
    
    # 打印结果
    logger.info(f'测试结果:')
    logger.info(f'准确率: {accuracy:.4f}')
    logger.info(f'精确率: {precision:.4f}')
    logger.info(f'召回率: {recall:.4f}')
    logger.info(f'F1值: {f1:.4f}')
    logger.info(f'混淆矩阵:\n{cm}')
    
    return results

# 绘制训练历史
def plot_training_history(history, save_path='attention_heads_history.png'):
    plt.figure(figsize=(15, 10))
    
    # 绘制损失
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # 绘制准确率
    plt.subplot(2, 2, 2)
    plt.plot(history['val_accuracy'], label='Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # 绘制精确率和召回率
    plt.subplot(2, 2, 3)
    plt.plot(history['val_precision'], label='Precision')
    plt.plot(history['val_recall'], label='Recall')
    plt.title('Precision and Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    
    # 绘制F1分数
    plt.subplot(2, 2, 4)
    plt.plot(history['val_f1'], label='F1 Score')
    plt.title('F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    logger.info(f'训练历史图表已保存到 {save_path}')

# 主函数
def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='测试增加注意力头数量对模型性能的影响')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='/Users/wujianxiang/Documents/GitHub/models/Data',
                        help='数据目录')
    parser.add_argument('--train_file', type=str, default='small_train.txt',
                        help='训练数据文件名')
    parser.add_argument('--val_file', type=str, default='small_val.txt',
                        help='验证数据文件名')
    parser.add_argument('--test_file', type=str, default='small_test.txt',
                        help='测试数据文件名')
    parser.add_argument('--images_dir', type=str, default='twitter_dataset/devset/images',
                        help='图像目录名')
    parser.add_argument('--max_samples', type=int, default=50,
                        help='最大样本数，用于调试')
    
    # 模型参数
    parser.add_argument('--fusion_dim', type=int, default=512,
                        help='融合特征维度')
    parser.add_argument('--num_classes', type=int, default=2,
                        help='分类类别数')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=5,
                        help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='权重衰减')
    
    # 文本增强参数
    parser.add_argument('--augment_text', action='store_true',
                        help='是否启用文本增强')
    parser.add_argument('--synonym_prob', type=float, default=0.1,
                        help='同义词替换概率')
    parser.add_argument('--synonym_percent', type=float, default=0.1,
                        help='同义词替换比例')
    
    # 其他参数
    parser.add_argument('--model_cache_dir', type=str, default='/Users/wujianxiang/Documents/GitHub/models/model_cache',
                        help='模型缓存目录')
    parser.add_argument('--results_dir', type=str, default='attention_heads_results',
                        help='结果保存目录')
    
    args = parser.parse_args()
    
    # 创建结果目录
    os.makedirs(args.results_dir, exist_ok=True)
    
    # 设置随机种子
    set_seed(42)
    
    # 设置设备
    device = setup_mps_device()
    logger.info(f'使用设备: {device}')
    
    # 加载分词器和处理器
    logger.info('加载分词器和处理器...')
    bert_tokenizer = BertTokenizer.from_pretrained('bert-base-chinese', cache_dir=args.model_cache_dir)
    clip_tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32', cache_dir=args.model_cache_dir)
    clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32', cache_dir=args.model_cache_dir)
    
    # 定义图像变换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 准备数据集路径
    train_path = os.path.join(args.data_dir, args.train_file)
    val_path = os.path.join(args.data_dir, args.val_file)
    test_path = os.path.join(args.data_dir, args.test_file)
    images_dir = os.path.join(args.data_dir, args.images_dir)
    
    # 创建数据集
    logger.info('创建数据集...')
    train_dataset = MultiModalDataset(
        data_path=train_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        clip_processor=clip_processor,
        transform=transform,
        max_samples=args.max_samples,
        augment_text=args.augment_text,
        split='train',
        synonym_prob=args.synonym_prob,
        synonym_percent=args.synonym_percent
    )
    
    val_dataset = MultiModalDataset(
        data_path=val_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        clip_processor=clip_processor,
        transform=transform,
        max_samples=args.max_samples,
        augment_text=False,  # 验证集不使用文本增强
        split='val'
    )
    
    test_dataset = MultiModalDataset(
        data_path=test_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        clip_processor=clip_processor,
        transform=transform,
        max_samples=args.max_samples,
        augment_text=False,  # 测试集不使用文本增强
        split='test'
    )
    
    # 创建数据加载器
    logger.info('创建数据加载器...')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    
    # 创建文本和图像模型
    logger.info('创建文本和图像模型...')
    text_model = TextProcessingModel()
    image_model = ImageProcessingModel()
    
    # 创建融合模型
    logger.info('创建融合模型...')
    fusion_model = create_fusion_model(
        text_model=text_model,
        image_model=image_model,
        fusion_dim=args.fusion_dim,
        num_classes=args.num_classes
    )
    fusion_model = fusion_model.to(device)
    
    # 训练模型
    logger.info('开始训练模型...')
    fusion_model, history = train_model(
        model=fusion_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=args.epochs,
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # 绘制训练历史
    plot_training_history(history, save_path=os.path.join(args.results_dir, 'training_history.png'))
    
    # 评估模型
    logger.info('评估模型...')
    results = evaluate_model(fusion_model, test_loader, device)
    
    # 保存结果
    results_path = os.path.join(args.results_dir, 'evaluation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    logger.info(f'评估结果已保存到 {results_path}')
    
    # 保存模型
    model_path = os.path.join(args.results_dir, 'fusion_model.pth')
    torch.save(fusion_model.state_dict(), model_path)
    logger.info(f'模型已保存到 {model_path}')

if __name__ == '__main__':
    main()
