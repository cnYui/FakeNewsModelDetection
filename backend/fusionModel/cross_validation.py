#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
交叉验证策略模块
提供K折交叉验证和留一交叉验证方法，用于评估模型泛化能力
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.model_selection import KFold, StratifiedKFold, LeaveOneOut
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class CrossValidation:
    """交叉验证类，提供K折交叉验证和留一交叉验证方法"""
    
    @staticmethod
    def k_fold_cross_validation(dataset, model_class, train_func, n_splits=5, 
                               batch_size=16, collate_fn=None, 
                               model_args=None, train_args=None, 
                               stratified=True, random_state=42, device='cuda'):
        """K折交叉验证
        
        Args:
            dataset: 数据集
            model_class: 模型类
            train_func: 训练函数
            n_splits: 折数
            batch_size: 批次大小
            collate_fn: 整理函数
            model_args: 模型参数
            train_args: 训练参数
            stratified: 是否使用分层抽样
            random_state: 随机种子
            device: 设备
            
        Returns:
            results: 交叉验证结果
        """
        # 初始化参数
        model_args = model_args or {}
        train_args = train_args or {}
        
        # 获取标签用于分层抽样
        if stratified:
            try:
                labels = [item['label'] if isinstance(item, dict) else item[1] for item in dataset]
                labels = np.array(labels)
                kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                splits = kf.split(np.zeros(len(dataset)), labels)
            except Exception as e:
                logger.warning(f"无法使用分层抽样: {e}，使用普通K折交叉验证")
                stratified = False
        
        # 如果不使用分层抽样，则使用普通K折交叉验证
        if not stratified:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            splits = kf.split(np.zeros(len(dataset)))
        
        # 存储每折的结果
        fold_results = []
        
        # 进行K折交叉验证
        for fold, (train_idx, val_idx) in enumerate(splits):
            logger.info(f"开始第 {fold+1}/{n_splits} 折训练")
            
            # 创建数据加载器
            train_sampler = SubsetRandomSampler(train_idx)
            val_sampler = SubsetRandomSampler(val_idx)
            
            train_loader = DataLoader(
                dataset, 
                batch_size=batch_size,
                sampler=train_sampler,
                collate_fn=collate_fn,
                num_workers=4,
                pin_memory=True
            )
            
            val_loader = DataLoader(
                dataset, 
                batch_size=batch_size,
                sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=4,
                pin_memory=True
            )
            
            # 创建模型
            model = model_class(**model_args)
            model.to(device)
            
            # 训练模型
            fold_save_path = train_args.get('save_path', 'model.pth')
            if fold_save_path:
                # 添加折数到保存路径
                base_name, ext = os.path.splitext(fold_save_path)
                fold_save_path = f"{base_name}_fold{fold+1}{ext}"
                train_args['save_path'] = fold_save_path
            
            # 训练模型
            model, history = train_func(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                **train_args
            )
            
            # 保存结果
            fold_results.append({
                'fold': fold + 1,
                'model': model,
                'history': history,
                'train_indices': train_idx,
                'val_indices': val_idx,
                'save_path': fold_save_path
            })
            
            logger.info(f"第 {fold+1}/{n_splits} 折训练完成")
        
        # 计算平均性能
        avg_metrics = CrossValidation._calculate_average_metrics(fold_results)
        
        # 绘制交叉验证结果
        CrossValidation._plot_cross_validation_results(fold_results, n_splits)
        
        return {
            'fold_results': fold_results,
            'avg_metrics': avg_metrics
        }
    
    @staticmethod
    def leave_one_out_cross_validation(dataset, model_class, train_func, 
                                      batch_size=16, collate_fn=None, 
                                      model_args=None, train_args=None, 
                                      device='cuda', max_folds=None):
        """留一交叉验证
        
        Args:
            dataset: 数据集
            model_class: 模型类
            train_func: 训练函数
            batch_size: 批次大小
            collate_fn: 整理函数
            model_args: 模型参数
            train_args: 训练参数
            device: 设备
            max_folds: 最大折数，如果为None则使用全部数据
            
        Returns:
            results: 交叉验证结果
        """
        # 初始化参数
        model_args = model_args or {}
        train_args = train_args or {}
        
        # 创建留一交叉验证
        loo = LeaveOneOut()
        all_indices = np.arange(len(dataset))
        splits = loo.split(all_indices)
        
        # 如果指定了最大折数，则限制折数
        if max_folds is not None and max_folds < len(dataset):
            # 随机选择max_folds个样本
            selected_indices = np.random.choice(len(dataset), max_folds, replace=False)
            all_indices = all_indices[selected_indices]
            splits = loo.split(all_indices)
        
        # 存储每折的结果
        fold_results = []
        
        # 进行留一交叉验证
        for fold, (train_idx, val_idx) in enumerate(tqdm(splits, desc="留一交叉验证")):
            logger.info(f"开始第 {fold+1}/{len(all_indices)} 折训练")
            
            # 创建数据加载器
            train_sampler = SubsetRandomSampler(train_idx)
            val_sampler = SubsetRandomSampler(val_idx)
            
            train_loader = DataLoader(
                dataset, 
                batch_size=batch_size,
                sampler=train_sampler,
                collate_fn=collate_fn,
                num_workers=4,
                pin_memory=True
            )
            
            val_loader = DataLoader(
                dataset, 
                batch_size=1,  # 留一验证只有一个样本
                sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=1,
                pin_memory=True
            )
            
            # 创建模型
            model = model_class(**model_args)
            model.to(device)
            
            # 训练模型
            fold_save_path = train_args.get('save_path', 'model.pth')
            if fold_save_path:
                # 添加折数到保存路径
                base_name, ext = os.path.splitext(fold_save_path)
                fold_save_path = f"{base_name}_fold{fold+1}{ext}"
                train_args['save_path'] = fold_save_path
            
            # 训练模型
            model, history = train_func(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                **train_args
            )
            
            # 保存结果
            fold_results.append({
                'fold': fold + 1,
                'model': model,
                'history': history,
                'train_indices': train_idx,
                'val_indices': val_idx,
                'save_path': fold_save_path
            })
            
            logger.info(f"第 {fold+1}/{len(all_indices)} 折训练完成")
        
        # 计算平均性能
        avg_metrics = CrossValidation._calculate_average_metrics(fold_results)
        
        return {
            'fold_results': fold_results,
            'avg_metrics': avg_metrics
        }
    
    @staticmethod
    def _calculate_average_metrics(fold_results):
        """计算平均指标
        
        Args:
            fold_results: 每折的结果
            
        Returns:
            avg_metrics: 平均指标
        """
        # 初始化指标
        metrics = {}
        
        # 遍历每折的历史记录
        for result in fold_results:
            history = result['history']
            
            # 遍历历史记录中的每个指标
            for key, values in history.items():
                if key not in metrics:
                    metrics[key] = []
                
                # 取最后一个值（最终性能）
                if values:
                    metrics[key].append(values[-1])
        
        # 计算平均值和标准差
        avg_metrics = {}
        for key, values in metrics.items():
            avg_metrics[f'avg_{key}'] = np.mean(values)
            avg_metrics[f'std_{key}'] = np.std(values)
        
        return avg_metrics
    
    @staticmethod
    def _plot_cross_validation_results(fold_results, n_splits):
        """绘制交叉验证结果
        
        Args:
            fold_results: 每折的结果
            n_splits: 折数
        """
        try:
            # 创建图表
            plt.figure(figsize=(15, 10))
            
            # 获取所有指标
            all_metrics = set()
            for result in fold_results:
                all_metrics.update(result['history'].keys())
            
            # 按类型分组指标
            metric_groups = {
                'loss': [m for m in all_metrics if 'loss' in m],
                'accuracy': [m for m in all_metrics if 'acc' in m or 'accuracy' in m],
                'other': [m for m in all_metrics if 'loss' not in m and 'acc' not in m and 'accuracy' not in m]
            }
            
            # 绘制每组指标
            for i, (group_name, metrics) in enumerate(metric_groups.items()):
                if not metrics:
                    continue
                
                plt.subplot(len(metric_groups), 1, i+1)
                
                # 为每个折绘制线条
                for fold, result in enumerate(fold_results):
                    for metric in metrics:
                        if metric in result['history']:
                            plt.plot(
                                result['history'][metric], 
                                label=f'Fold {fold+1} - {metric}'
                            )
                
                plt.title(f'{group_name.capitalize()} Metrics')
                plt.xlabel('Epoch')
                plt.ylabel(group_name.capitalize())
                plt.grid(True)
                plt.legend()
            
            plt.tight_layout()
            plt.savefig(f'cross_validation_{n_splits}fold_results.png')
            plt.close()
            
            logger.info(f"交叉验证结果图表已保存到 cross_validation_{n_splits}fold_results.png")
        except Exception as e:
            logger.error(f"绘制交叉验证结果时出错: {e}")
    
    @staticmethod
    def ensemble_predictions(models, data_loader, device):
        """集成预测
        
        Args:
            models: 模型列表
            data_loader: 数据加载器
            device: 设备
            
        Returns:
            predictions: 预测结果
            labels: 真实标签
        """
        all_predictions = []
        all_labels = []
        
        # 设置模型为评估模式
        for model in models:
            model.eval()
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="集成预测"):
                # 将数据移动到设备
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # 获取每个模型的预测
                batch_predictions = []
                for model in models:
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
                    
                    # 获取预测
                    batch_predictions.append(outputs)
                
                # 平均预测
                avg_predictions = torch.mean(torch.stack(batch_predictions), dim=0)
                
                # 存储预测和标签
                all_predictions.append(avg_predictions)
                all_labels.append(batch['labels'])
        
        # 连接所有预测和标签
        predictions = torch.cat(all_predictions, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        return predictions, labels
