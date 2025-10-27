#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
模型测试脚本
用于测试预训练的融合模型
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import logging
import argparse
import json
from transformers import BertTokenizer, CLIPProcessor, CLIPTokenizer
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score

# 设置matplotlib使用英文
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('model_test.log')
    ]
)
logger = logging.getLogger(__name__)

# 自定义简化版数据集类，避免依赖于其他模块
class SimpleMultiModalDataset(torch.utils.data.Dataset):
    """简化版多模态数据集类，用于测试"""
    def __init__(self, data_file, images_dir, bert_tokenizer, clip_tokenizer=None, clip_processor=None):
        self.data_file = data_file
        self.images_dir = images_dir
        self.bert_tokenizer = bert_tokenizer
        self.clip_tokenizer = clip_tokenizer
        self.clip_processor = clip_processor
        
        # 加载数据
        self.data = self.load_data()
    
    def load_data(self):
        """加载数据"""
        try:
            # 读取CSV文件
            df = pd.read_csv(self.data_file)
            logger.info(f"从 {self.data_file} 加载数据，共 {len(df)} 条记录")
            
            # 转换为列表
            data = []
            for _, row in df.iterrows():
                item = {
                    'text': row['text'],
                    'image_path': os.path.join(self.images_dir, os.path.basename(row['path'])),
                    'label': int(row['label'])
                }
                data.append(item)
            
            return data
        except Exception as e:
            logger.error(f"加载数据时出错: {e}")
            return []
    
    def __len__(self):
        """返回数据集长度"""
        return len(self.data)
    
    def __getitem__(self, idx):
        """获取数据集中的一项"""
        item = self.data[idx]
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
        
        # 简化的CLIP文本处理
        if self.clip_tokenizer:
            clip_tokens = self.clip_tokenizer(
                text,
                padding='max_length',
                truncation=True,
                max_length=77,
                return_tensors='pt'
            )
            clip_input_ids = clip_tokens['input_ids'].squeeze(0)
            clip_attention_mask = clip_tokens['attention_mask'].squeeze(0)
        else:
            # 如果没有CLIP分词器，使用随机张量
            clip_input_ids = torch.zeros(77, dtype=torch.long)
            clip_attention_mask = torch.zeros(77, dtype=torch.long)
        
        # 加载图像
        try:
            # 直接使用PIL加载图像并转换为张量
            if os.path.exists(image_path):
                image = Image.open(image_path).convert('RGB')
                # 调整大小为224x224
                image = image.resize((224, 224))
                # 转换为张量 [0, 1] 范围
                clip_pixel_values = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
                # 标准化
                mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
                std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
                clip_pixel_values = (clip_pixel_values - mean) / std
            else:
                # 如果图像不存在，使用随机张量
                logger.warning(f"图像不存在: {image_path}，使用随机张量代替")
                clip_pixel_values = torch.rand(3, 224, 224)
        except Exception as e:
            logger.error(f"加载图像时出错: {image_path}, {e}")
            # 使用随机张量
            clip_pixel_values = torch.rand(3, 224, 224)
        
        return {
            'bert_input_ids': bert_tokens['input_ids'].squeeze(0),
            'bert_attention_mask': bert_tokens['attention_mask'].squeeze(0),
            'clip_input_ids': clip_input_ids,
            'clip_attention_mask': clip_attention_mask,
            'clip_pixel_values': clip_pixel_values,
            'labels': torch.tensor(label, dtype=torch.long)
        }

# 自定义的collate函数
def custom_collate_fn(batch):
    """自定义的collate函数，用于处理不同长度的序列"""
    batch_dict = {
        'bert_input_ids': [],
        'bert_attention_mask': [],
        'clip_input_ids': [],
        'clip_attention_mask': [],
        'clip_pixel_values': [],
        'labels': []
    }
    
    for item in batch:
        for key in batch_dict:
            batch_dict[key].append(item[key])
    
    # 转换为张量
    batch_dict['bert_input_ids'] = torch.stack(batch_dict['bert_input_ids'])
    batch_dict['bert_attention_mask'] = torch.stack(batch_dict['bert_attention_mask'])
    batch_dict['clip_input_ids'] = torch.stack(batch_dict['clip_input_ids'])
    batch_dict['clip_attention_mask'] = torch.stack(batch_dict['clip_attention_mask'])
    batch_dict['clip_pixel_values'] = torch.stack(batch_dict['clip_pixel_values'])
    batch_dict['labels'] = torch.stack(batch_dict['labels'])
    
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

def load_tokenizers():
    """
    加载分词器
    
    Returns:
        bert_tokenizer: BERT分词器
    """
    try:
        # 加载BERT分词器
        bert_tokenizer = BertTokenizer.from_pretrained('/root/Github/models/model_cache/bert-base-chinese')
        logger.info("成功加载BERT分词器")
        
        return bert_tokenizer, None, None
    except Exception as e:
        logger.error(f"加载分词器时出错: {e}")
        return None, None, None

def load_model(model_path, device):
    """
    加载预训练模型
    
    Args:
        model_path: 模型路径
        device: 设备
        
    Returns:
        model: 加载的模型
    """
    try:
        # 导入模型类
        from fusionModelsnew.TransformerFusionModel import FusionModelWrapper
        
        # 创建模型实例 - 不使用预训练的CLIP模型
        model = FusionModelWrapper(
            text_model=None, 
            image_model=None, 
            fusion_dim=512, 
            num_classes=2,
            bert_model='/root/Github/models/model_cache/bert-base-chinese',
            clip_model=None  # 不使用CLIP模型
        )
        
        # 直接加载模型权重
        logger.info(f"尝试从 {model_path} 加载模型权重")
        state_dict = torch.load(model_path, map_location=device)
        
        # 检查状态字典中的键
        logger.info(f"状态字典中的键数量: {len(state_dict.keys())}")
        logger.info(f"状态字典中的部分键: {list(state_dict.keys())[:5]}")
        
        # 检查模型中的键
        model_keys = set(model.state_dict().keys())
        state_dict_keys = set(state_dict.keys())
        
        # 找出缺失的键
        missing_keys = model_keys - state_dict_keys
        unexpected_keys = state_dict_keys - model_keys
        
        if missing_keys:
            logger.warning(f"模型中缺少的键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"状态字典中多余的键: {unexpected_keys}")
        
        # 过滤状态字典，只保留模型中存在的键
        filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_keys}
        
        # 加载过滤后的状态字典
        model.load_state_dict(filtered_state_dict, strict=False)
        logger.info(f"成功从 {model_path} 加载模型（非严格模式）")
        
        # 将模型移动到设备
        model = model.to(device)
        
        # 设置为评估模式
        model.eval()
        
        return model
    except Exception as e:
        logger.error(f"加载模型时出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def create_test_dataset(data_file, images_dir, bert_tokenizer, clip_tokenizer, clip_processor):
    """
    创建测试数据集
    
    Args:
        data_file: 数据文件路径
        images_dir: 图像目录
        bert_tokenizer: BERT分词器
        clip_tokenizer: CLIP分词器
        clip_processor: CLIP处理器
        
    Returns:
        test_dataset: 测试数据集
    """
    try:
        # 创建测试数据集
        test_dataset = SimpleMultiModalDataset(
            data_file=data_file,
            images_dir=images_dir,
            bert_tokenizer=bert_tokenizer,
            clip_tokenizer=clip_tokenizer,
            clip_processor=clip_processor
        )
        logger.info(f"成功创建测试数据集，共 {len(test_dataset)} 条记录")
        
        return test_dataset
    except Exception as e:
        logger.error(f"创建测试数据集时出错: {e}")
        return None

def create_test_dataloader(test_dataset, batch_size=8):
    """
    创建测试数据加载器
    
    Args:
        test_dataset: 测试数据集
        batch_size: 批次大小
        
    Returns:
        test_loader: 测试数据加载器
    """
    try:
        # 创建测试数据加载器
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            num_workers=2
        )
        logger.info(f"成功创建测试数据加载器，批次大小为 {batch_size}")
        
        return test_loader
    except Exception as e:
        logger.error(f"创建测试数据加载器时出错: {e}")
        return None

def plot_confusion_matrix(cm, class_names, save_path=None):
    """
    绘制混淆矩阵
    
    Args:
        cm: 混淆矩阵
        class_names: 类别名称
        save_path: 保存路径
    """
    try:
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix', fontsize=16)
        plt.colorbar()
        
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45, fontsize=12)
        plt.yticks(tick_marks, class_names, fontsize=12)
        
        # 添加数值标签
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                         ha="center", va="center", fontsize=14,
                         color="white" if cm[i, j] > thresh else "black")
        
        plt.tight_layout()
        plt.ylabel('True Label', fontsize=14)
        plt.xlabel('Predicted Label', fontsize=14)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.close()
    except Exception as e:
        logger.error(f"Error plotting confusion matrix: {e}")

def plot_roc_curve(y_true, y_score, save_path=None):
    """
    绘制ROC曲线
    
    Args:
        y_true: 真实标签
        y_score: 预测分数
        save_path: 保存路径
    """
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=14)
        plt.ylabel('True Positive Rate', fontsize=14)
        plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16)
        plt.legend(loc="lower right", fontsize=12)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.close()
        
        return roc_auc
    except Exception as e:
        logger.error(f"Error plotting ROC curve: {e}")
        return None

def plot_precision_recall_curve(y_true, y_score, save_path=None):
    """
    绘制精确率-召回率曲线
    
    Args:
        y_true: 真实标签
        y_score: 预测分数
        save_path: 保存路径
    """
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        average_precision = average_precision_score(y_true, y_score)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='blue', lw=2, 
                 label=f'Precision-Recall curve (AP = {average_precision:.3f})')
        plt.xlabel('Recall', fontsize=14)
        plt.ylabel('Precision', fontsize=14)
        plt.title('Precision-Recall Curve', fontsize=16)
        plt.legend(loc="upper right", fontsize=12)
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to {save_path}")
        
        plt.close()
        
        return average_precision
    except Exception as e:
        logger.error(f"Error plotting Precision-Recall curve: {e}")
        return None

def plot_class_distribution(y_true, save_path=None):
    """
    绘制类别分布图
    
    Args:
        y_true: 真实标签
        save_path: 保存路径
    """
    try:
        class_counts = np.bincount(y_true)
        class_names = ['Real News', 'Fake News']
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(class_names, class_counts, color=['green', 'red'])
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'{int(height)}', ha='center', va='bottom', fontsize=12)
        
        plt.title('Class Distribution in Test Dataset', fontsize=16)
        plt.xlabel('Class', fontsize=14)
        plt.ylabel('Count', fontsize=14)
        plt.ylim(0, max(class_counts) * 1.1)  # 增加一点空间显示标签
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Class distribution plot saved to {save_path}")
        
        plt.close()
    except Exception as e:
        logger.error(f"Error plotting class distribution: {e}")

def evaluate_model(model, test_loader, device):
    """
    评估模型
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备
        
    Returns:
        metrics: 评估指标
    """
    # 初始化变量
    all_preds = []
    all_labels = []
    all_scores = []  # 存储预测分数
    
    # 禁用梯度计算
    with torch.no_grad():
        # 遍历测试数据
        for batch in tqdm(test_loader, desc="Evaluating model"):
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
            
            # 获取预测结果
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
            
            # 获取预测类别
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            # 获取预测分数（用于ROC曲线）
            scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # 取第二类（虚假新闻）的概率
            
            # 收集预测结果和标签
            all_preds.extend(preds)
            all_labels.extend(batch['labels'].cpu().numpy())
            all_scores.extend(scores)
    
    # 转换为numpy数组
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)
    
    # 计算评估指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted')
    recall = recall_score(all_labels, all_preds, average='weighted')
    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)
    
    # 返回评估指标和预测结果
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels,
        'scores': all_scores
    }
    
    return metrics

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='测试融合模型')
    parser.add_argument('--model_path', type=str, default='/root/Github/models/fusionModelsnew/results_20250423_163457/model.pth',
                        help='模型路径')
    parser.add_argument('--data_file', type=str, default='/root/Github/models/data/test.csv',
                        help='数据文件路径')
    parser.add_argument('--images_dir', type=str, default='/root/Github/models/data/images',
                        help='图像目录')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--device', type=str, default=None, help='设备')
    parser.add_argument('--output_dir', type=str, default='./test_results_english',
                        help='输出目录')
    args = parser.parse_args()
    
    # 设置设备
    device = setup_device(args.device)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载分词器和处理器
    bert_tokenizer, clip_tokenizer, clip_processor = load_tokenizers()
    if bert_tokenizer is None:
        logger.error("加载分词器失败，退出程序")
        return
    
    # 加载模型
    model = load_model(args.model_path, device)
    if model is None:
        logger.error("加载模型失败，退出程序")
        return
    
    # 创建测试数据集
    test_dataset = create_test_dataset(
        args.data_file,
        args.images_dir,
        bert_tokenizer,
        clip_tokenizer,
        clip_processor
    )
    if test_dataset is None:
        logger.error("创建测试数据集失败，退出程序")
        return
    
    # 创建测试数据加载器
    test_loader = create_test_dataloader(test_dataset, args.batch_size)
    if test_loader is None:
        logger.error("创建测试数据加载器失败，退出程序")
        return
    
    # 评估模型
    logger.info("开始评估模型...")
    metrics = evaluate_model(model, test_loader, device)
    
    # 打印评估结果
    logger.info("模型评估结果:")
    logger.info(f"准确率: {metrics['accuracy']:.4f}")
    logger.info(f"精确率: {metrics['precision']:.4f}")
    logger.info(f"召回率: {metrics['recall']:.4f}")
    logger.info(f"F1分数: {metrics['f1']:.4f}")
    
    # 绘制混淆矩阵
    cm = metrics['confusion_matrix']
    class_names = ['Real News', 'Fake News']
    plot_confusion_matrix(cm, class_names, os.path.join(args.output_dir, 'confusion_matrix.png'))
    
    # 绘制ROC曲线
    roc_auc = plot_roc_curve(metrics['labels'], metrics['scores'], 
                             os.path.join(args.output_dir, 'roc_curve.png'))
    
    # 绘制精确率-召回率曲线
    ap = plot_precision_recall_curve(metrics['labels'], metrics['scores'], 
                                    os.path.join(args.output_dir, 'precision_recall_curve.png'))
    
    # 绘制类别分布图
    plot_class_distribution(metrics['labels'], 
                           os.path.join(args.output_dir, 'class_distribution.png'))
    
    # 保存评估结果
    results = {
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1': float(metrics['f1']),
        'roc_auc': float(roc_auc) if roc_auc is not None else None,
        'average_precision': float(ap) if ap is not None else None,
        'confusion_matrix': cm.tolist()
    }
    
    with open(os.path.join(args.output_dir, 'test_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    
    logger.info(f"评估结果已保存到 {os.path.join(args.output_dir, 'test_results.json')}")

if __name__ == '__main__':
    main()
