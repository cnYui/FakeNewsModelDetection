#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用20条数据（10条真新闻，10条假新闻）测试多模态融合模型
"""

import os
import sys
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import json
import logging
from tqdm import tqdm
from PIL import Image
from transformers import BertTokenizer, CLIPProcessor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import random

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('test_20samples.log')
    ]
)
logger = logging.getLogger(__name__)

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 测试数据集类
class TestMultiModalDataset(Dataset):
    """测试用多模态数据集类
    
    Args:
        data_list: 数据列表
        images_dir: 图像目录
        bert_tokenizer: BERT分词器
        clip_processor: CLIP处理器
    """
    def __init__(self, data_list, images_dir, bert_tokenizer, clip_processor):
        self.data_list = data_list
        self.images_dir = images_dir
        self.bert_tokenizer = bert_tokenizer
        self.clip_processor = clip_processor
    
    def __len__(self):
        """返回数据集长度"""
        return len(self.data_list)
    
    def __getitem__(self, idx):
        """获取数据集中的一项"""
        item = self.data_list[idx]
        text = item['text']
        image_path = item['image_path']
        label = item['label']
        
        # BERT分词
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        bert_tokens = self.bert_tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        # CLIP分词 (使用BERT分词器替代)
        clip_tokens = self.bert_tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=77,
            return_tensors='pt'
        )
        
        # 加载图像
        try:
            image = self.load_image(image_path)
            # 使用CLIP处理器处理图像
            image_processed = self.clip_processor(images=image, return_tensors='pt')
            image_tensor = image_processed['pixel_values'].squeeze(0)
        except Exception as e:
            logger.error(f"处理图像时出错: {e}, 图像路径: {image_path}")
            # 创建一个空白图像
            image_tensor = torch.zeros(3, 224, 224)
        
        return {
            'bert_input_ids': bert_tokens['input_ids'].squeeze(0),
            'bert_attention_mask': bert_tokens['attention_mask'].squeeze(0),
            'clip_input_ids': clip_tokens['input_ids'].squeeze(0),
            'clip_attention_mask': clip_tokens['attention_mask'].squeeze(0),
            'clip_pixel_values': image_tensor,
            'labels': torch.tensor(label),
            'text': text,
            'image_path': image_path
        }
    
    def load_image(self, image_path):
        """加载图像"""
        try:
            # 确保图像路径存在
            if not os.path.exists(image_path):
                # 尝试直接从图像目录加载
                base_name = os.path.basename(image_path)
                image_path = os.path.join(self.images_dir, base_name)
            
            # 打开图像
            image = Image.open(image_path).convert('RGB')
            return image
        except Exception as e:
            logger.error(f"加载图像时出错: {e}, 图像路径: {image_path}")
            # 创建一个空白图像
            return Image.new('RGB', (224, 224), color='black')

# 自定义的collate函数，用于处理不同长度的序列
def custom_collate_fn(batch):
    """自定义的collate函数，用于处理不同长度的序列"""
    batch_dict = {
        'bert_input_ids': [],
        'bert_attention_mask': [],
        'clip_input_ids': [],
        'clip_attention_mask': [],
        'clip_pixel_values': [],
        'labels': [],
        'text': [],
        'image_path': []
    }
    
    for item in batch:
        for key in batch_dict:
            batch_dict[key].append(item[key])
    
    # 将列表转换为张量
    for key in batch_dict:
        if key not in ['text', 'image_path']:
            batch_dict[key] = torch.stack(batch_dict[key])
    
    return batch_dict

# 设置设备
def setup_device(device_str=None):
    """设置计算设备"""
    if device_str is None or device_str == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(device_str)
    
    logger.info(f"使用设备: {device}")
    return device

# 加载模型
def load_model(model_path, device):
    """加载模型"""
    logger.info(f"从 {model_path} 加载模型")
    model = torch.load(model_path, map_location=device)
    model.to(device)
    model.eval()
    return model

# 评估模型
def evaluate_model(model, test_loader, device):
    """评估模型"""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    test_loss = 0.0
    all_texts = []
    all_image_paths = []
    
    criterion = torch.nn.CrossEntropyLoss()
    
    with torch.no_grad():
        # 测试进度条
        test_iterator = tqdm(test_loader, desc="测试")
        for batch in test_iterator:
            # 将数据移动到设备
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # 前向传播
            outputs = model(
                bert_input_ids=batch['bert_input_ids'],
                bert_attention_mask=batch['bert_attention_mask'],
                clip_input_ids=batch['clip_input_ids'],
                clip_attention_mask=batch['clip_attention_mask'],
                resnet_image=batch['clip_pixel_values'],
                clip_pixel_values=batch['clip_pixel_values']
            )
            
            # 如果输出是元组，取第一个元素（logits）
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # 计算损失
            loss = criterion(outputs, batch['labels'])
            test_loss += loss.item()
            
            # 获取预测
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            # 收集预测和标签
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch['labels'].cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_texts.extend(batch['text'])
            all_image_paths.extend(batch['image_path'])
    
    # 计算评估指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    conf_matrix = confusion_matrix(all_labels, all_preds)
    
    # 计算平均测试损失
    avg_test_loss = test_loss / len(test_loader)
    
    # 打印评估结果
    logger.info(f"测试损失: {avg_test_loss:.4f}")
    logger.info(f"准确率: {accuracy:.4f}")
    logger.info(f"精确率: {precision:.4f}")
    logger.info(f"召回率: {recall:.4f}")
    logger.info(f"F1分数: {f1:.4f}")
    logger.info(f"混淆矩阵:\n{conf_matrix}")
    
    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.title('混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.savefig('confusion_matrix_20samples.png')
    plt.close()
    
    # 保存详细结果
    detailed_results = []
    for i in range(len(all_labels)):
        detailed_results.append({
            'text': all_texts[i],
            'image_path': all_image_paths[i],
            'true_label': int(all_labels[i]),
            'predicted_label': int(all_preds[i]),
            'probability': [float(p) for p in all_probs[i]],
            'correct': all_labels[i] == all_preds[i]
        })
    
    with open('detailed_results_20samples.json', 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=2)
    
    return {
        'test_loss': avg_test_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': conf_matrix.tolist(),
        'detailed_results': detailed_results
    }

def main():
    # 参数设置
    data_path = '/Users/wujianxiang/Documents/GitHub/models/data/train.csv'
    images_dir = '/Users/wujianxiang/Documents/GitHub/models/data/images'
    model_path = '/Users/wujianxiang/Documents/GitHub/models/results_20250520_095553/model.pth'
    bert_model_path = '/Users/wujianxiang/Documents/GitHub/models/model_cache/bert-base-chinese'
    clip_model_path = '/Users/wujianxiang/Documents/GitHub/models/model_cache/clip-vit-base-patch32'
    batch_size = 4
    
    # 设置设备
    device = setup_device()
    
    # 加载分词器和处理器
    logger.info(f"加载BERT分词器: {bert_model_path}")
    bert_tokenizer = BertTokenizer.from_pretrained(bert_model_path)
    
    logger.info(f"加载CLIP处理器: {clip_model_path}")
    clip_processor = CLIPProcessor.from_pretrained(clip_model_path)
    
    # 加载模型
    model = load_model(model_path, device)
    
    # 从CSV文件中选择20条数据（10条真新闻，10条假新闻）
    logger.info(f"从 {data_path} 加载数据")
    df = pd.read_csv(data_path)
    
    # 分离真假新闻
    real_news = df[df['label'] == 0]
    fake_news = df[df['label'] == 1]
    
    # 随机选择10条真新闻和10条假新闻
    real_samples = real_news.sample(10, random_state=42)
    fake_samples = fake_news.sample(10, random_state=42)
    
    # 合并数据
    selected_samples = pd.concat([real_samples, fake_samples])
    
    # 打乱顺序
    selected_samples = selected_samples.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 转换为列表
    data_list = []
    for _, row in selected_samples.iterrows():
        item = {
            'text': row['text'],
            'image_path': os.path.join(images_dir, os.path.basename(row['path'])),
            'label': int(row['label'])
        }
        data_list.append(item)
    
    # 创建测试数据集
    test_dataset = TestMultiModalDataset(
        data_list=data_list,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_processor=clip_processor
    )
    
    # 创建测试数据加载器
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=custom_collate_fn
    )
    
    # 评估模型
    logger.info("开始评估模型")
    results = evaluate_model(model, test_loader, device)
    
    # 保存结果
    with open('test_results_20samples.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"测试完成，结果已保存到 test_results_20samples.json")
    
    # 打印每个样本的预测结果
    logger.info("\n详细预测结果:")
    for i, result in enumerate(results['detailed_results']):
        correct_mark = "✓" if result['correct'] else "✗"
        prob_real = result['probability'][0]
        prob_fake = result['probability'][1]
        true_label = "真实" if result['true_label'] == 0 else "虚假"
        pred_label = "真实" if result['predicted_label'] == 0 else "虚假"
        
        logger.info(f"样本 {i+1} {correct_mark}: 真实标签: {true_label}, 预测标签: {pred_label}, 置信度: {max(prob_real, prob_fake):.4f}")
        logger.info(f"文本: {result['text'][:50]}...")
        logger.info(f"图像: {os.path.basename(result['image_path'])}")
        logger.info("-" * 80)

if __name__ == '__main__':
    main()
