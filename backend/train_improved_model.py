#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进版多模态虚假新闻检测模型训练脚本
基于简化架构，支持稳定训练和动态词汇构建
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import logging
import os
import json
from typing import List, Dict, Any, Tuple
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm
import matplotlib.pyplot as plt

from MultiModalFakeNewsDetector_v2 import (
    MultiModalFakeNewsDetector, 
    FakeNewsDataset, 
    create_mock_dataset
)

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImprovedTrainer:
    """改进版训练器"""
    
    def __init__(
        self,
        model: MultiModalFakeNewsDetector,
        train_dataset: FakeNewsDataset,
        val_dataset: FakeNewsDataset,
        batch_size: int = 8,
        learning_rate: float = 1e-3,
        device: str = None
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 数据加载器
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            collate_fn=self._collate_fn
        )
        self.val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            collate_fn=self._collate_fn
        )
        
        # 优化器和损失函数
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5
        )
        
        # 训练历史
        self.train_history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
        # 最佳模型
        self.best_val_accuracy = 0.0
        self.best_model_path = None
        
    def _collate_fn(self, batch):
        """自定义批处理函数"""
        texts = [item['text'] for item in batch]
        image_paths = [item['image_path'] for item in batch]
        labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
        
        return {
            'texts': texts,
            'image_paths': image_paths,
            'labels': labels.to(self.device)
        }
    
    def train_epoch(self) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch in progress_bar:
            # 前向传播
            logits = self.model(batch['texts'], batch['image_paths'])
            loss = self.criterion(logits, batch['labels'])
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(batch['labels'].cpu().numpy())
            
            # 更新进度条
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{accuracy_score(all_labels, all_predictions):.4f}"
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        return avg_loss, accuracy
    
    def validate(self) -> Tuple[float, float]:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                logits = self.model(batch['texts'], batch['image_paths'])
                loss = self.criterion(logits, batch['labels'])
                
                total_loss += loss.item()
                predictions = torch.argmax(logits, dim=1)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(batch['labels'].cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        return avg_loss, accuracy
    
    def train(self, num_epochs: int = 10, save_dir: str = "checkpoints") -> Dict[str, Any]:
        """训练模型"""
        logger.info(f"开始训练，共{num_epochs}个epoch")
        logger.info(f"设备: {self.device}")
        logger.info(f"训练样本数: {len(self.train_dataset)}")
        logger.info(f"验证样本数: {len(self.val_dataset)}")
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            logger.info(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc = self.validate()
            
            # 学习率调度
            self.scheduler.step(val_loss)
            
            # 记录历史
            self.train_history['loss'].append(train_loss)
            self.train_history['accuracy'].append(train_acc)
            self.train_history['val_loss'].append(val_loss)
            self.train_history['val_accuracy'].append(val_acc)
            
            # 打印结果
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            logger.info(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # 保存最佳模型
            if val_acc > self.best_val_accuracy:
                self.best_val_accuracy = val_acc
                self.best_model_path = os.path.join(save_dir, f"best_model_epoch_{epoch+1}.pth")
                self.model.save_model(self.best_model_path)
                logger.info(f"保存最佳模型: {self.best_model_path}")
        
        # 保存训练历史
        history_path = os.path.join(save_dir, "training_history.json")
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.train_history, f, indent=2, ensure_ascii=False)
        
        # 绘制训练曲线
        self.plot_training_curves(save_dir)
        
        logger.info(f"训练完成！最佳验证准确率: {self.best_val_accuracy:.4f}")
        
        return {
            'best_val_accuracy': self.best_val_accuracy,
            'best_model_path': self.best_model_path,
            'training_history': self.train_history
        }
    
    def plot_training_curves(self, save_dir: str):
        """绘制训练曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # 损失曲线
        ax1.plot(self.train_history['loss'], label='Train Loss')
        ax1.plot(self.train_history['val_loss'], label='Val Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # 准确率曲线
        ax2.plot(self.train_history['accuracy'], label='Train Accuracy')
        ax2.plot(self.train_history['val_accuracy'], label='Val Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"训练曲线已保存到: {os.path.join(save_dir, 'training_curves.png')}")


def test_model(model_path: str, test_texts: List[str], test_image_paths: List[str], test_labels: List[int]):
    """测试模型"""
    logger.info("开始测试模型...")
    
    # 加载模型
    model = MultiModalFakeNewsDetector()
    model.load_model(model_path)
    
    # 预测
    predictions = model.predict(test_texts, test_image_paths)
    
    # 计算指标
    accuracy = accuracy_score(test_labels, predictions)
    f1 = f1_score(test_labels, predictions, average='weighted')
    
    logger.info(f"测试准确率: {accuracy:.4f}")
    logger.info(f"测试F1分数: {f1:.4f}")
    
    # 详细分类报告
    report = classification_report(test_labels, predictions, target_names=['Fake', 'Real'])
    logger.info(f"分类报告:\n{report}")
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'predictions': predictions,
        'classification_report': report
    }


def main():
    """主函数"""
    logger.info("开始改进版多模态虚假新闻检测模型训练...")
    
    # 参数设置
    config = {
        'vocab_size': 10000,
        'embed_dim': 256,
        'hidden_dim': 512,
        'fusion_dim': 256,
        'num_classes': 2,
        'batch_size': 8,
        'learning_rate': 1e-3,
        'num_epochs': 5,
        'train_samples': 100,
        'val_samples': 20,
        'test_samples': 20
    }
    
    # 创建模拟数据集
    logger.info("创建模拟数据集...")
    train_texts, train_image_paths, train_labels = create_mock_dataset(config['train_samples'])
    val_texts, val_image_paths, val_labels = create_mock_dataset(config['val_samples'])
    test_texts, test_image_paths, test_labels = create_mock_dataset(config['test_samples'])
    
    # 创建数据集对象
    train_dataset = FakeNewsDataset(train_texts, train_image_paths, train_labels)
    val_dataset = FakeNewsDataset(val_texts, val_image_paths, val_labels)
    
    # 创建模型
    logger.info("创建模型...")
    model = MultiModalFakeNewsDetector(
        vocab_size=config['vocab_size'],
        embed_dim=config['embed_dim'],
        hidden_dim=config['hidden_dim'],
        fusion_dim=config['fusion_dim'],
        num_classes=config['num_classes']
    )
    
    logger.info(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建训练器
    trainer = ImprovedTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate']
    )
    
    # 训练模型
    results = trainer.train(num_epochs=config['num_epochs'])
    
    # 测试最佳模型
    if results['best_model_path']:
        test_results = test_model(
            results['best_model_path'],
            test_texts,
            test_image_paths,
            test_labels
        )
        
        # 保存测试结果
        test_results_path = os.path.join("checkpoints", "test_results.json")
        with open(test_results_path, 'w', encoding='utf-8') as f:
            # 转换numpy类型为Python原生类型
            serializable_results = {
                'accuracy': float(test_results['accuracy']),
                'f1_score': float(test_results['f1_score']),
                'predictions': [int(p) for p in test_results['predictions']],
                'classification_report': test_results['classification_report']
            }
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"测试结果已保存到: {test_results_path}")
    
    logger.info("训练和测试完成！")


if __name__ == "__main__":
    main()