#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态虚假新闻检测器 - 基于简化架构的改进版本
整合了动态词汇构建、模块化设计和稳定的训练流程
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm.auto import tqdm
import os
import json
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleTextEncoder(nn.Module):
    """简化的文本编码器 - 支持动态词汇构建"""
    
    def __init__(self, vocab_size: int = 10000, embed_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len]
        Returns:
            text_features: [batch_size, hidden_dim]
        """
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embed_dim]
        lstm_out, (hidden, _) = self.lstm(embedded)  # [batch_size, seq_len, hidden_dim*2]
        
        # 使用最后一个时间步的输出
        last_hidden = lstm_out[:, -1, :]  # [batch_size, hidden_dim*2]
        features = self.fc(last_hidden)  # [batch_size, hidden_dim]
        features = self.dropout(features)
        
        return features


class SimpleImageEncoder(nn.Module):
    """简化的图像编码器"""
    
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        # 简单的CNN架构
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.fc = nn.Linear(512, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: [batch_size, 3, height, width]
        Returns:
            image_features: [batch_size, hidden_dim]
        """
        features = self.conv_layers(images)  # [batch_size, 512, 1, 1]
        features = features.view(features.size(0), -1)  # [batch_size, 512]
        features = self.fc(features)  # [batch_size, hidden_dim]
        features = self.dropout(features)
        
        return features


class SimpleFusionModule(nn.Module):
    """简化的融合模块"""
    
    def __init__(self, feature_dim: int = 512, fusion_dim: int = 256):
        super().__init__()
        self.text_proj = nn.Linear(feature_dim, fusion_dim)
        self.image_proj = nn.Linear(feature_dim, fusion_dim)
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(fusion_dim, num_heads=8, batch_first=True)
        
        # 融合层
        self.fusion_layers = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim, fusion_dim)
        )
        
    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            text_features: [batch_size, feature_dim]
            image_features: [batch_size, feature_dim]
        Returns:
            fused_features: [batch_size, fusion_dim]
        """
        # 投影到相同维度
        text_proj = self.text_proj(text_features)  # [batch_size, fusion_dim]
        image_proj = self.image_proj(image_features)  # [batch_size, fusion_dim]
        
        # 添加序列维度用于注意力计算
        text_seq = text_proj.unsqueeze(1)  # [batch_size, 1, fusion_dim]
        image_seq = image_proj.unsqueeze(1)  # [batch_size, 1, fusion_dim]
        
        # 跨模态注意力
        combined_seq = torch.cat([text_seq, image_seq], dim=1)  # [batch_size, 2, fusion_dim]
        attended, _ = self.attention(combined_seq, combined_seq, combined_seq)
        
        # 融合特征
        attended_flat = attended.reshape(attended.size(0), -1)  # [batch_size, fusion_dim*2]
        fused_features = self.fusion_layers(attended_flat)  # [batch_size, fusion_dim]
        
        return fused_features


class SimpleClassifier(nn.Module):
    """简化的分类器"""
    
    def __init__(self, input_dim: int = 256, num_classes: int = 2):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class MultiModalFakeNewsDetector(nn.Module):
    """
    多模态虚假新闻检测器 - 改进版
    基于简化架构，支持动态词汇构建和稳定训练
    """
    
    def __init__(
        self,
        vocab_size: int = 10000,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        fusion_dim: int = 256,
        num_classes: int = 2,
        device: Optional[str] = None
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.fusion_dim = fusion_dim
        self.num_classes = num_classes
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模型组件
        self.text_encoder = SimpleTextEncoder(vocab_size, embed_dim, hidden_dim)
        self.image_encoder = SimpleImageEncoder(hidden_dim)
        self.fusion_module = SimpleFusionModule(hidden_dim, fusion_dim)
        self.classifier = SimpleClassifier(fusion_dim, num_classes)
        
        # 词汇表 - 动态构建
        self.char_to_idx = {}
        self.idx_to_char = {}
        
        # 图像预处理
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 移动到设备
        self.to(self.device)
        
    def _build_vocab(self, texts: List[str]) -> None:
        """动态构建词汇表"""
        if self.char_to_idx:  # 如果已经构建过，跳过
            return
            
        # 收集所有字符
        all_chars = set()
        for text in texts:
            all_chars.update(text)
        
        # 添加特殊标记
        special_tokens = ['<PAD>', '<UNK>', '<START>', '<END>']
        all_chars = special_tokens + sorted(list(all_chars))
        
        # 构建映射
        self.char_to_idx = {char: idx for idx, char in enumerate(all_chars)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        
        actual_vocab_size = len(self.char_to_idx)
        logger.info(f"构建词汇表完成，实际词汇大小: {actual_vocab_size}")
        
        # 动态调整embedding层大小
        if actual_vocab_size != self.vocab_size:
            logger.info(f"调整embedding层大小: {self.vocab_size} -> {actual_vocab_size}")
            old_embedding = self.text_encoder.embedding
            new_embedding = nn.Embedding(actual_vocab_size, self.embed_dim)
            
            # 如果新词汇表更小，复制权重
            if actual_vocab_size <= self.vocab_size:
                with torch.no_grad():
                    new_embedding.weight[:actual_vocab_size] = old_embedding.weight[:actual_vocab_size]
            
            self.text_encoder.embedding = new_embedding.to(self.device)
            self.vocab_size = actual_vocab_size
    
    def _encode_text(self, text: str, max_length: int = 128) -> torch.Tensor:
        """将文本编码为token序列"""
        if not self.char_to_idx:
            raise ValueError("词汇表未构建，请先调用_build_vocab")
        
        # 字符级编码
        tokens = [self.char_to_idx.get(char, self.char_to_idx['<UNK>']) for char in text[:max_length]]
        
        # 填充或截断
        if len(tokens) < max_length:
            tokens.extend([self.char_to_idx['<PAD>']] * (max_length - len(tokens)))
        else:
            tokens = tokens[:max_length]
        
        return torch.tensor(tokens, dtype=torch.long)
    
    def _load_image(self, image_path: str) -> torch.Tensor:
        """加载和预处理图像"""
        try:
            image = Image.open(image_path).convert('RGB')
            return self.image_transform(image)
        except Exception as e:
            logger.warning(f"加载图像失败 {image_path}: {e}")
            # 返回默认图像（全零）
            return torch.zeros(3, 224, 224)
    
    def forward(self, texts: List[str], image_paths: List[str]) -> torch.Tensor:
        """
        前向传播
        
        Args:
            texts: 文本列表
            image_paths: 图像路径列表
        
        Returns:
            logits: [batch_size, num_classes]
        """
        # 构建词汇表（如果需要）
        if not self.char_to_idx:
            self._build_vocab(texts)
        
        batch_size = len(texts)
        
        # 文本编码
        text_tokens = []
        for text in texts:
            tokens = self._encode_text(text)
            text_tokens.append(tokens)
        text_input = torch.stack(text_tokens).to(self.device)  # [batch_size, seq_len]
        
        # 图像编码
        image_tensors = []
        for image_path in image_paths:
            image_tensor = self._load_image(image_path)
            image_tensors.append(image_tensor)
        image_input = torch.stack(image_tensors).to(self.device)  # [batch_size, 3, 224, 224]
        
        # 特征提取
        text_features = self.text_encoder(text_input)  # [batch_size, hidden_dim]
        image_features = self.image_encoder(image_input)  # [batch_size, hidden_dim]
        
        # 特征融合
        fused_features = self.fusion_module(text_features, image_features)  # [batch_size, fusion_dim]
        
        # 分类
        logits = self.classifier(fused_features)  # [batch_size, num_classes]
        
        return logits
    
    def predict(self, texts: List[str], image_paths: List[str]) -> List[int]:
        """预测"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(texts, image_paths)
            predictions = torch.argmax(logits, dim=1)
            return predictions.cpu().tolist()
    
    def save_model(self, save_path: str) -> None:
        """保存模型"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 保存模型状态和配置
        save_dict = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'vocab_size': len(self.char_to_idx) if self.char_to_idx else self.vocab_size,
                'embed_dim': self.embed_dim,
                'hidden_dim': self.hidden_dim,
                'fusion_dim': self.fusion_dim,
                'num_classes': self.num_classes
            },
            'char_to_idx': self.char_to_idx,
            'idx_to_char': self.idx_to_char
        }
        
        torch.save(save_dict, save_path)
        logger.info(f"模型已保存到: {save_path}")
    
    def load_model(self, load_path: str) -> None:
        """加载模型"""
        checkpoint = torch.load(load_path, map_location=self.device)
        
        # 恢复词汇表
        self.char_to_idx = checkpoint['char_to_idx']
        self.idx_to_char = checkpoint['idx_to_char']
        
        # 恢复模型配置
        config = checkpoint['model_config']
        actual_vocab_size = config['vocab_size']
        
        # 动态重建embedding层
        if actual_vocab_size != self.vocab_size:
            logger.info(f"调整embedding层大小: {self.vocab_size} -> {actual_vocab_size}")
            self.text_encoder.embedding = nn.Embedding(actual_vocab_size, self.embed_dim).to(self.device)
            self.vocab_size = actual_vocab_size
        
        # 加载模型权重
        self.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"模型已从 {load_path} 加载")


class FakeNewsDataset(Dataset):
    """虚假新闻数据集"""
    
    def __init__(self, texts: List[str], image_paths: List[str], labels: List[int]):
        self.texts = texts
        self.image_paths = image_paths
        self.labels = labels
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return {
            'text': self.texts[idx],
            'image_path': self.image_paths[idx],
            'label': self.labels[idx]
        }


def create_mock_dataset(num_samples: int = 100) -> Tuple[List[str], List[str], List[int]]:
    """创建模拟数据集用于测试"""
    texts = []
    image_paths = []
    labels = []
    
    # 创建模拟数据
    for i in range(num_samples):
        # 模拟文本
        if i % 2 == 0:
            text = f"这是一条真实新闻，内容编号{i}，包含重要信息。"
            label = 1  # 真实
        else:
            text = f"这是一条虚假新闻，编号{i}，包含误导信息。"
            label = 0  # 虚假
        
        texts.append(text)
        image_paths.append(f"mock_image_{i}.jpg")  # 模拟图像路径
        labels.append(label)
    
    return texts, image_paths, labels


if __name__ == "__main__":
    # 测试代码
    logger.info("开始测试多模态虚假新闻检测器...")
    
    # 创建模型
    model = MultiModalFakeNewsDetector(
        vocab_size=1000,
        embed_dim=128,
        hidden_dim=256,
        fusion_dim=128,
        num_classes=2
    )
    
    # 创建测试数据
    texts, image_paths, labels = create_mock_dataset(10)
    
    # 测试前向传播
    try:
        logits = model(texts, image_paths)
        logger.info(f"前向传播成功，输出形状: {logits.shape}")
        
        # 测试预测
        predictions = model.predict(texts, image_paths)
        logger.info(f"预测结果: {predictions}")
        
        # 测试保存和加载
        save_path = "test_model.pth"
        model.save_model(save_path)
        
        # 创建新模型并加载
        new_model = MultiModalFakeNewsDetector(
            vocab_size=1000,
            embed_dim=128,
            hidden_dim=256,
            fusion_dim=128,
            num_classes=2
        )
        new_model.load_model(save_path)
        
        # 测试加载后的预测
        new_predictions = new_model.predict(texts, image_paths)
        logger.info(f"加载后预测结果: {new_predictions}")
        
        logger.info("所有测试通过！")
        
    except Exception as e:
        logger.error(f"测试失败: {e}")
        raise