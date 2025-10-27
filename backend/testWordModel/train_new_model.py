#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
重新训练文本处理模型，使用中文BERT模型进行训练
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import os
import sys
import argparse
import logging
from tqdm import tqdm
import pandas as pd
import numpy as np
from transformers import BertTokenizer, CLIPTokenizer
import gc

# 添加项目根目录到系统路径
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)

# 导入文本处理模型
from testWordModel.TextProcessingModel import TextProcessingModel, FakeNewsDataset

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# 设置MPS设备（适用于Apple Silicon）
def setup_mps_device():
    """
    设置MPS设备并处理可能的兼容性问题
    
    Returns:
        device: 可用的设备（mps、cuda或cpu）
    """
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"使用MPS设备: {device}")
        
        # 测试MPS兼容性
        try:
            # 创建小型张量测试
            x = torch.ones(1, 1).to(device)
            y = x + 1
            assert torch.all(y == 2), "基本运算测试失败"
            print("基本运算测试成功")
        except Exception as e:
            print(f"MPS兼容性测试失败: {e}")
            print("回退到CPU设备")
            device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"使用CUDA设备: {device}")
    else:
        device = torch.device("cpu")
        print("使用CPU设备")
    
    return device

def train_model_with_accumulation(model, train_loader, val_loader, device, num_epochs=10, lr=2e-5, weight_decay=1e-4, save_path='text_model.pth', gradient_accumulation_steps=1):
    """
    训练文本处理模型，支持梯度累积
    """
    # 将模型移动到设备
    model = model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 训练循环
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # 训练模式
        model.train()
        train_loss = 0.0
        
        # 使用tqdm显示进度条
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        
        # 梯度累积
        optimizer.zero_grad()  # 在循环外部清零梯度
        
        for batch_idx, batch in enumerate(train_pbar):
            # 将数据移动到设备
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            outputs, _, _ = model(bert_input_ids, bert_attention_mask, clip_input_ids, clip_attention_mask)
            
            # 计算损失
            loss = criterion(outputs, labels)
            loss = loss / gradient_accumulation_steps  # 缩放损失
            
            # 反向传播
            loss.backward()
            
            # 累加损失
            train_loss += loss.item() * gradient_accumulation_steps  # 恢复原始损失大小用于显示
            
            # 更新进度条
            train_pbar.set_postfix({'loss': loss.item() * gradient_accumulation_steps})
            
            # 梯度累积更新
            if (batch_idx + 1) % gradient_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                # 更新参数
                optimizer.step()
                optimizer.zero_grad()
                
            # 手动触发垃圾回收
            if (batch_idx + 1) % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # 计算平均训练损失
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证模式
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        # 使用tqdm显示进度条
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        
        with torch.no_grad():
            for batch in val_pbar:
                # 将数据移动到设备
                bert_input_ids = batch['bert_input_ids'].to(device)
                bert_attention_mask = batch['bert_attention_mask'].to(device)
                clip_input_ids = batch['clip_input_ids'].to(device)
                clip_attention_mask = batch['clip_attention_mask'].to(device)
                labels = batch['label'].to(device)
                
                # 前向传播
                outputs, _, _ = model(bert_input_ids, bert_attention_mask, clip_input_ids, clip_attention_mask)
                
                # 计算损失
                loss = criterion(outputs, labels)
                
                # 累加损失
                val_loss += loss.item()
                
                # 计算准确率
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # 更新进度条
                val_pbar.set_postfix({'loss': loss.item()})
        
        # 计算平均验证损失和准确率
        avg_val_loss = val_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        # 打印训练信息
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.2f}%")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"保存最佳模型到 {save_path}")
            
            # 确保保存目录存在
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            
            # 保存模型
            torch.save(model.state_dict(), save_path)
    
    return model

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练文本处理模型')
    parser.add_argument('--data_dir', type=str, default='/Users/wujianxiang/Documents/GitHub/models/data',
                        help='数据目录')
    parser.add_argument('--train_file', type=str, default='small_train.csv',
                        help='训练数据文件名')
    parser.add_argument('--val_file', type=str, default='small_val.csv',
                        help='验证数据文件名')
    parser.add_argument('--test_file', type=str, default='small_test.csv',
                        help='测试数据文件名')
    parser.add_argument('--images_dir', type=str, default='images',
                        help='图像目录名')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最大样本数，用于调试')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=5,
                        help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='学习率')
    parser.add_argument('--save_path', type=str, default='/Users/wujianxiang/Documents/GitHub/models/saved_models/text_model_chinese.pth',
                        help='模型保存路径')
    parser.add_argument('--small_dataset', action='store_true',
                        help='使用小数据集进行测试')
    parser.add_argument('--max_length', type=int, default=256,
                        help='文本最大长度')
    parser.add_argument('--clip_max_length', type=int, default=77,
                        help='CLIP文本最大长度')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=2,
                        help='梯度累积步数')
    parser.add_argument('--use_cpu', action='store_true',
                        help='强制使用CPU进行训练')
    args = parser.parse_args()
    
    # 设置环境变量以增加MPS内存限制
    os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'  # 禁用内存上限
    
    # 设置设备
    if args.use_cpu:
        device = torch.device("cpu")
        print("强制使用CPU设备")
    else:
        device = setup_mps_device()
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # 设置数据路径
    data_dir = args.data_dir
    train_path = os.path.join(data_dir, args.train_file)
    val_path = os.path.join(data_dir, args.val_file)
    images_dir = os.path.join(data_dir, args.images_dir)
    
    # 使用小数据集进行测试
    if args.small_dataset:
        print("使用小数据集进行测试")
        if not args.train_file.startswith('small_'):
            args.train_file = 'small_train.csv'
            args.val_file = 'small_val.csv'
            args.test_file = 'small_test.csv'
            train_path = os.path.join(data_dir, args.train_file)
            val_path = os.path.join(data_dir, args.val_file)
        args.max_samples = 50
    
    # 中文BERT模型路径
    bert_model_path = '/Users/wujianxiang/Documents/GitHub/models/model_cache/bert-base-chinese'
    
    # 加载分词器
    print("加载分词器...")
    try:
        # 尝试加载本地中文BERT分词器
        bert_tokenizer = BertTokenizer.from_pretrained(bert_model_path)
        print(f"成功加载本地中文BERT分词器: {bert_model_path}")
    except Exception as e:
        print(f"加载本地分词器失败: {e}")
        print("尝试从Hugging Face下载中文BERT分词器...")
        bert_tokenizer = BertTokenizer.from_pretrained('google-bert/bert-base-chinese')
    
    clip_tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    
    # 创建数据集
    print(f"创建训练数据集: {train_path}")
    train_dataset = FakeNewsDataset(
        data_path=train_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        max_length=args.max_length,
        clip_max_length=args.clip_max_length
    )
    
    print(f"创建验证数据集: {val_path}")
    val_dataset = FakeNewsDataset(
        data_path=val_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        max_length=args.max_length,
        clip_max_length=args.clip_max_length
    )
    
    # 限制样本数
    if args.max_samples is not None and args.max_samples > 0:
        train_indices = list(range(min(len(train_dataset), args.max_samples)))
        val_indices = list(range(min(len(val_dataset), args.max_samples // 4)))
        
        train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
        val_dataset = torch.utils.data.Subset(val_dataset, val_indices)
        
        print(f"限制训练样本数为 {len(train_dataset)}")
        print(f"限制验证样本数为 {len(val_dataset)}")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # 创建模型
    print("创建文本处理模型...")
    model = TextProcessingModel(
        num_classes=2,
        bert_model_path=bert_model_path,
        clip_model_path='openai/clip-vit-base-patch32',
        use_local_models=True
    )
    
    # 训练模型
    print("开始训练模型...")
    model = train_model_with_accumulation(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=args.epochs,
        lr=args.learning_rate,
        save_path=args.save_path,
        gradient_accumulation_steps=args.gradient_accumulation_steps
    )
    
    print(f"模型训练完成，已保存到 {args.save_path}")

if __name__ == '__main__':
    main()
