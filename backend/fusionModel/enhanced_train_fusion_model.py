#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
增强版融合模型训练脚本
整合数据增强、交叉验证和对抗训练
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import argparse
import json
import time
from tqdm import tqdm
import logging

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入自定义模块
from fusionModelsnew.TransformerFusionModel import FusionModelWrapper
from fusionModelsnew.data_augmentation import ImageAugmentation, TextAugmentation
from fusionModelsnew.cross_validation import CrossValidation
from fusionModelsnew.adversarial_training import adversarial_training_step

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('enhanced_training.log')
    ]
)
logger = logging.getLogger(__name__)

# 设置设备
def setup_device(device_str=None):
    """设置计算设备
    
    Args:
        device_str: 设备字符串，可以是'cuda', 'cpu', 'mps'或None
        
    Returns:
        device: PyTorch设备对象
    """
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

# 设置随机种子
def set_seed(seed=42):
    """设置随机种子
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"设置随机种子: {seed}")

# 多模态数据集类
class EnhancedMultiModalDataset(Dataset):
    """增强版多模态数据集类，用于加载文本和图像数据，并应用数据增强
    
    Args:
        data_file: 数据文件路径
        images_dir: 图像目录
        bert_tokenizer: BERT分词器
        clip_tokenizer: CLIP分词器
        clip_processor: CLIP处理器
        max_samples: 最大样本数
        augment: 是否应用数据增强
        split: 数据集划分
        text_augment_prob: 文本增强概率
        image_augment_prob: 图像增强概率
        disable_mixup_cutmix: 是否禁用Mixup和CutMix增强
    """
    def __init__(self, data_file, images_dir, bert_tokenizer, clip_tokenizer, clip_processor,
                 max_samples=None, augment=False, split='train', 
                 text_augment_prob=0.3, image_augment_prob=0.5, disable_mixup_cutmix=False):
        self.data_file = data_file
        self.images_dir = images_dir
        self.bert_tokenizer = bert_tokenizer
        self.clip_tokenizer = clip_tokenizer
        self.clip_processor = clip_processor
        self.max_samples = max_samples
        self.augment = augment
        self.split = split
        self.text_augment_prob = text_augment_prob
        self.image_augment_prob = image_augment_prob
        self.disable_mixup_cutmix = disable_mixup_cutmix
        
        # 加载数据
        self.data = self.load_data()
        
        # 设置图像变换
        if self.augment and self.split == 'train':
            self.image_transforms = ImageAugmentation.get_train_transforms()
        else:
            self.image_transforms = ImageAugmentation.get_val_transforms()
    
    def load_data(self):
        """加载数据
        
        Returns:
            data: 数据列表
        """
        try:
            # 读取CSV文件
            df = pd.read_csv(self.data_file)
            logger.info(f"从 {self.data_file} 加载数据，共 {len(df)} 条记录")
            
            # 限制样本数量
            if self.max_samples is not None and self.max_samples < len(df):
                df = df.sample(self.max_samples, random_state=42)
                logger.info(f"限制样本数量为 {self.max_samples}")
            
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
        """返回数据集长度
        
        Returns:
            length: 数据集长度
        """
        return len(self.data)
    
    def __getitem__(self, idx):
        """获取数据集中的一项
        
        Args:
            idx: 索引
            
        Returns:
            item: 数据项
        """
        item = self.data[idx]
        text = item['text']
        image_path = item['image_path']
        label = item['label']
        
        # 文本增强
        if self.augment and self.split == 'train' and random.random() < self.text_augment_prob:
            # 随机选择一种文本增强方法
            augment_method = random.choice(['synonym', 'insert', 'swap', 'delete', 'eda'])
            
            if augment_method == 'synonym':
                text = TextAugmentation.synonym_replacement(text, p=0.3)
            elif augment_method == 'insert':
                text = TextAugmentation.random_insertion(text, p=0.1)
            elif augment_method == 'swap':
                text = TextAugmentation.random_swap(text, p=0.1)
            elif augment_method == 'delete':
                text = TextAugmentation.random_deletion(text, p=0.1)
            elif augment_method == 'eda':
                text = TextAugmentation.eda(text, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, p_rd=0.1)
        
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
        
        # CLIP分词
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        clip_tokens = self.clip_tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=77,
            return_tensors='pt'
        )
        
        # 加载图像
        try:
            image = self.load_image(image_path)
            
            # 图像增强
            if self.augment and self.split == 'train' and random.random() < self.image_augment_prob:
                # 应用图像变换
                image_tensor = self.image_transforms(image)
            else:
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
        """加载图像
        
        Args:
            image_path: 图像路径
            
        Returns:
            image: PIL图像
        """
        from PIL import Image
        
        try:
            # 确保图像路径存在
            if not os.path.exists(image_path) and image_path.startswith('/root/Github/models/data/images/'):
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
    """自定义的collate函数，用于处理不同长度的序列
    
    Args:
        batch: 批次数据
        
    Returns:
        batch_dict: 处理后的批次数据字典
    """
    # 初始化批次字典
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
    
    # 收集批次数据
    for item in batch:
        for key in batch_dict:
            if key in item:
                batch_dict[key].append(item[key])
    
    # 将列表转换为张量
    for key in batch_dict:
        if key not in ['text', 'image_path']:
            batch_dict[key] = torch.stack(batch_dict[key])
    
    return batch_dict

# 加载模型
def load_models(args):
    """加载模型
    
    Args:
        args: 训练参数
        
    Returns:
        text_model: 文本模型
        image_model: 图像模型
        bert_tokenizer: BERT分词器
        clip_tokenizer: CLIP分词器
        clip_processor: CLIP处理器
    """
    from transformers import BertModel, BertTokenizer, CLIPModel, CLIPProcessor, CLIPTokenizer
    from testPictureModel.ImageProcessingModel import ImageProcessingModel
    
    try:
        # 加载BERT分词器和模型
        logger.info(f"加载BERT模型: {args.bert_model}")
        bert_tokenizer = BertTokenizer.from_pretrained(args.bert_model)
        
        # 加载CLIP分词器、处理器和模型
        logger.info(f"加载CLIP模型: {args.clip_model}")
        clip_tokenizer = CLIPTokenizer.from_pretrained(args.clip_model)
        clip_processor = CLIPProcessor.from_pretrained(args.clip_model)
        
        # 加载文本模型
        logger.info("加载文本处理模型")
        text_model = torch.load(args.text_model_path, map_location='cpu')
        
        # 加载图像模型
        logger.info("加载图像处理模型")
        image_model = torch.load(args.image_model_path, map_location='cpu')
        
        return text_model, image_model, bert_tokenizer, clip_tokenizer, clip_processor
    except Exception as e:
        logger.error(f"加载模型时出错: {e}")
        raise e

# 直接创建数据集，不依赖预训练模型
def create_datasets_direct(train_file, val_file, test_file, images_dir, bert_tokenizer, 
                          clip_processor, max_train_samples=None, max_val_samples=None, 
                          max_test_samples=None, text_augment_prob=0.3, image_augment_prob=0.5,
                          disable_text_aug=False, disable_image_aug=False, disable_mixup_cutmix=False):
    """直接创建数据集，不依赖预训练模型
    
    Args:
        train_file: 训练数据文件路径
        val_file: 验证数据文件路径
        test_file: 测试数据文件路径
        images_dir: 图像目录路径
        bert_tokenizer: BERT分词器
        clip_processor: CLIP处理器
        max_train_samples: 最大训练样本数
        max_val_samples: 最大验证样本数
        max_test_samples: 最大测试样本数
        text_augment_prob: 文本增强概率
        image_augment_prob: 图像增强概率
        disable_text_aug: 是否禁用文本增强
        disable_image_aug: 是否禁用图像增强
        disable_mixup_cutmix: 是否禁用Mixup和CutMix增强
        
    Returns:
        train_dataset: 训练数据集
        val_dataset: 验证数据集
        test_dataset: 测试数据集
    """
    try:
        # 根据消融实验配置调整增强设置
        use_augment = not disable_image_aug
        actual_text_prob = 0.0 if disable_text_aug else text_augment_prob
        actual_image_prob = 0.0 if disable_image_aug else image_augment_prob
        
        # 创建训练数据集
        train_dataset = EnhancedMultiModalDataset(
            data_file=train_file,
            images_dir=images_dir,
            bert_tokenizer=bert_tokenizer,
            clip_tokenizer=None,
            clip_processor=clip_processor,
            max_samples=max_train_samples,
            augment=use_augment,
            split='train',
            text_augment_prob=actual_text_prob,
            image_augment_prob=actual_image_prob,
            disable_mixup_cutmix=disable_mixup_cutmix
        )
        logger.info(f"创建训练数据集，共 {len(train_dataset)} 个样本")
        
        # 创建验证数据集
        val_dataset = EnhancedMultiModalDataset(
            data_file=val_file,
            images_dir=images_dir,
            bert_tokenizer=bert_tokenizer,
            clip_tokenizer=None,
            clip_processor=clip_processor,
            max_samples=max_val_samples,
            augment=False,
            split='val'
        )
        logger.info(f"创建验证数据集，共 {len(val_dataset)} 个样本")
        
        # 创建测试数据集
        test_dataset = EnhancedMultiModalDataset(
            data_file=test_file,
            images_dir=images_dir,
            bert_tokenizer=bert_tokenizer,
            clip_tokenizer=None,
            clip_processor=clip_processor,
            max_samples=max_test_samples,
            augment=False,
            split='test'
        )
        logger.info(f"创建测试数据集，共 {len(test_dataset)} 个样本")
        
        return train_dataset, val_dataset, test_dataset
    except Exception as e:
        logger.error(f"创建数据集时出错: {e}")
        raise e

# 创建数据加载器
def create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size):
    """创建数据加载器
    
    Args:
        train_dataset: 训练数据集
        val_dataset: 验证数据集
        test_dataset: 测试数据集
        batch_size: 批次大小
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
    """
    try:
        # 创建训练数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=custom_collate_fn,
            num_workers=4,
            pin_memory=True
        )
        logger.info(f"创建训练数据加载器，共 {len(train_loader)} 个批次")
        
        # 创建验证数据加载器
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            num_workers=4,
            pin_memory=True
        )
        logger.info(f"创建验证数据加载器，共 {len(val_loader)} 个批次")
        
        # 创建测试数据加载器
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            num_workers=4,
            pin_memory=True
        )
        logger.info(f"创建测试数据加载器，共 {len(test_loader)} 个批次")
        
        return train_loader, val_loader, test_loader
    except Exception as e:
        logger.error(f"创建数据加载器时出错: {e}")
        raise e
