#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
增强版训练函数模块
包含训练、评估和预测函数
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np
import logging
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

# 导入对抗训练模块
from fusionModelsnew.adversarial_training import adversarial_training_step

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def train_model_with_adversarial(model, train_loader, val_loader, device, 
                                 num_epochs=10, lr=2e-5, weight_decay=1e-4,
                                 gradient_accumulation_steps=1, save_path='fusion_model.pth',
                                 patience=3, adv_method='fgm', adv_params=None,
                                 use_amp=True, scheduler_type='cosine'):
    """使用对抗训练训练模型
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 设备
        num_epochs: 训练轮数
        lr: 学习率
        weight_decay: 权重衰减
        gradient_accumulation_steps: 梯度累积步数
        save_path: 模型保存路径
        patience: 早停耐心值
        adv_method: 对抗训练方法，可选'fgm', 'pgd', 'freelb', 'smart'
        adv_params: 对抗训练参数
        use_amp: 是否使用混合精度训练
        scheduler_type: 学习率调度器类型，可选'cosine', 'linear', 'step', 'plateau'
        
    Returns:
        model: 训练后的模型
        history: 训练历史
    """
    # 初始化对抗训练参数
    if adv_params is None:
        adv_params = {}
    # 针对FGM方法，移除不支持的alpha参数
    if adv_method == 'fgm' and 'alpha' in adv_params:
        adv_params.pop('alpha')
    # 针对FGM方法，移除不支持的steps参数
    if adv_method == 'fgm' and 'steps' in adv_params:
        adv_params.pop('steps')
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 定义学习率调度器
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs * len(train_loader) // gradient_accumulation_steps
        )
    elif scheduler_type == 'linear':
        scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.1, total_iters=num_epochs * len(train_loader) // gradient_accumulation_steps
        )
    elif scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=len(train_loader) // gradient_accumulation_steps, gamma=0.9
        )
    elif scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2, verbose=True
        )
    else:
        scheduler = None
    
    # 初始化混合精度训练
    scaler = GradScaler() if use_amp else None
    
    # 训练模型
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(num_epochs):
        logger.info(f"\nEpoch {epoch+1}/{num_epochs}")
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        # 训练进度条
        train_iterator = tqdm(train_loader, desc=f"训练 Epoch {epoch+1}/{num_epochs}", ncols=120, dynamic_ncols=True, position=0, leave=True)
        for batch_idx, batch in enumerate(train_iterator):
            # 将数据移动到设备
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # 对抗训练
            if adv_method:
                # 使用混合精度训练
                if use_amp:
                    with autocast():
                        loss = adversarial_training_step(
                            model, batch, criterion, optimizer, 
                            adv_method=adv_method, **adv_params
                        )
                    train_loss += loss if isinstance(loss, float) else loss.item()
                else:
                    loss = adversarial_training_step(
                        model, batch, criterion, optimizer, 
                        adv_method=adv_method, **adv_params
                    )
                    train_loss += loss if isinstance(loss, float) else loss.item()
            else:
                # 常规训练
                # 梯度累积
                if gradient_accumulation_steps > 1 and batch_idx % gradient_accumulation_steps == 0:
                    optimizer.zero_grad()
                
                # 使用混合精度训练
                if use_amp:
                    with autocast():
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
                    
                    # 反向传播
                    scaler.scale(loss).backward()
                    
                    # 梯度累积
                    if gradient_accumulation_steps > 1:
                        if (batch_idx + 1) % gradient_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                            # 梯度裁剪
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad()
                    else:
                        # 梯度裁剪
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                else:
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
                    
                    # 反向传播
                    loss.backward()
                    
                    # 梯度累积
                    if gradient_accumulation_steps > 1:
                        if (batch_idx + 1) % gradient_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                            # 梯度裁剪
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            
                            optimizer.step()
                            optimizer.zero_grad()
                    else:
                        # 梯度裁剪
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        
                        optimizer.step()
                        optimizer.zero_grad()
            
            # 更新学习率
            if scheduler is not None and scheduler_type != 'plateau':
                scheduler.step()
            
            # 获取预测结果
            with torch.no_grad():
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
                
                # 更新训练损失和准确率
                train_loss += loss if isinstance(loss, float) else loss.item()
                _, predicted = torch.max(outputs, 1)
                train_total += batch['labels'].size(0)
                train_correct += (predicted == batch['labels']).sum().item()
            
            # 更新进度条
            train_iterator.set_postfix({
                'loss': loss if isinstance(loss, float) else loss.item(),
                'acc': train_correct / train_total if train_total > 0 else 0,
                'lr': optimizer.param_groups[0]['lr']
            })
        
        # 计算平均训练损失和准确率
        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total if train_total > 0 else 0
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        
        # 验证模型
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            # 验证进度条
            val_iterator = tqdm(val_loader, desc=f"验证 Epoch {epoch+1}/{num_epochs}", ncols=120, dynamic_ncols=True, position=1, leave=True)
            for batch in val_iterator:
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
                
                # 更新验证损失和准确率
                val_loss += loss if isinstance(loss, float) else loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += batch['labels'].size(0)
                val_correct += (predicted == batch['labels']).sum().item()
                
                # 更新进度条
                val_iterator.set_postfix({
                    'loss': loss if isinstance(loss, float) else loss.item(),
                    'acc': val_correct / val_total if val_total > 0 else 0
                })
        
        # 计算平均验证损失和准确率
        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total if val_total > 0 else 0
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        
        # 更新学习率
        if scheduler is not None and scheduler_type == 'plateau':
            scheduler.step(avg_val_loss)
        
        # 打印训练和验证结果，分隔更明显
        logger.info("="*60)
        logger.info(f"Epoch {epoch+1}/{num_epochs} 训练损失: {avg_train_loss:.4f}, 训练准确率: {train_acc:.4f}")
        logger.info(f"Epoch {epoch+1}/{num_epochs} 验证损失: {avg_val_loss:.4f}, 验证准确率: {val_acc:.4f}")
        logger.info("="*60)
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # 确保目录存在
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            logger.info(f"保存最佳模型到 {save_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            logger.info(f"验证损失未改善，耐心值: {patience_counter}/{patience}")
        
        # 早停
        if patience_counter >= patience:
            logger.info(f"早停：验证损失连续 {patience} 轮未改善")
            break
    
    # 加载最佳模型
    model.load_state_dict(torch.load(save_path))
    
    return model, history

def evaluate_model(model, test_loader, device):
    """评估模型
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备
        
    Returns:
        metrics: 评估指标
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    test_loss = 0.0
    
    criterion = nn.CrossEntropyLoss()
    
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
            test_loss += loss if isinstance(loss, float) else loss.item()
            
            # 获取预测
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            # 收集预测和标签
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch['labels'].cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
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
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('混淆矩阵')
    plt.colorbar()
    
    # 设置坐标轴
    classes = [f'类别{i}' for i in range(conf_matrix.shape[0])]
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    # 添加数值
    thresh = conf_matrix.max() / 2.
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            plt.text(j, i, format(conf_matrix[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if conf_matrix[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    return {
        'test_loss': avg_test_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': conf_matrix,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }

def plot_training_history(history, save_path=None):
    """绘制训练历史
    
    Args:
        history: 训练历史序列
        save_path: 保存路径
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # 非交互式后端
        import matplotlib.pyplot as plt
        
        # 创建图表
        plt.figure(figsize=(12, 8))
        
        # 绘制损失曲线
        plt.subplot(2, 1, 1)
        plt.plot(history['train_loss'], label='训练损失')
        plt.plot(history['val_loss'], label='验证损失')
        plt.title('模型损失')
        plt.xlabel('轮数')
        plt.ylabel('损失')
        plt.legend()
        plt.grid(True)
        
        # 绘制准确率曲线
        plt.subplot(2, 1, 2)
        if 'train_acc' in history and 'val_acc' in history:
            plt.plot(history['train_acc'], label='训练准确率')
            plt.plot(history['val_acc'], label='验证准确率')
            plt.title('模型准确率')
            plt.xlabel('轮数')
            plt.ylabel('准确率')
            plt.legend()
            plt.grid(True)
        else:
            logger.warning("历史数据中没有准确率信息，跳过准确率图表绘制")
            logger.info(f"可用的历史键值: {list(history.keys())}")
        
        plt.tight_layout()
        
        # 保存图表
        if save_path:
            # 确保目录存在
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path)
            logger.info(f"训练历史图表已保存到: {save_path}")
        
        plt.close()
    except Exception as e:
        logger.error(f"绘制训练历史时出错: {e}")

def predict(model, data_loader, device):
    """预测
    
    Args:
        model: 模型
        data_loader: 数据加载器
        device: 设备
        
    Returns:
        predictions: 预测结果
        probabilities: 预测概率
    """
    model.eval()
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        # 预测进度条
        pred_iterator = tqdm(data_loader, desc="预测")
        for batch in pred_iterator:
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
            
            # 获取预测
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            # 收集预测和概率
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return all_preds, all_probs
