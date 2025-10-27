#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试新的多模态架构
"""

import torch
import sys
import os
from MultiModalFakeNewsDetector_v2 import MultiModalFakeNewsDetector, create_mock_dataset

def test_model_architecture():
    """测试模型架构"""
    print("=== 测试新的多模态架构 ===")
    
    # 创建模型
    model = MultiModalFakeNewsDetector(
        vocab_size=1000,
        embed_dim=128,
        hidden_dim=256,
        fusion_dim=128,
        num_classes=2
    )
    
    print(f"模型创建成功")
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建测试数据
    texts, image_paths, labels = create_mock_dataset(5)
    
    print(f"测试数据创建成功: {len(texts)} 个样本")
    
    # 测试前向传播
    try:
        with torch.no_grad():
            logits = model(texts, image_paths)
            print(f"前向传播成功，输出形状: {logits.shape}")
            
            # 测试预测
            predictions = model.predict(texts, image_paths)
            print(f"预测成功，预测结果: {predictions}")
            
    except Exception as e:
        print(f"前向传播失败: {e}")
        return False
    
    # 测试保存和加载
    try:
        model_path = "test_model.pth"
        model.save_model(model_path)
        print(f"模型保存成功: {model_path}")
        
        # 创建新模型并加载
        new_model = MultiModalFakeNewsDetector(
            vocab_size=1000,
            embed_dim=128,
            hidden_dim=256,
            fusion_dim=128,
            num_classes=2
        )
        new_model.load_model(model_path)
        print("模型加载成功")
        
        # 测试加载后的预测
        new_predictions = new_model.predict(texts, image_paths)
        print(f"加载后预测结果: {new_predictions}")
        
        # 清理
        if os.path.exists(model_path):
            os.remove(model_path)
            
    except Exception as e:
        print(f"保存/加载失败: {e}")
        return False
    
    print("✅ 所有测试通过！")
    return True

def test_training_step():
    """测试训练步骤"""
    print("\n=== 测试训练步骤 ===")
    
    model = MultiModalFakeNewsDetector(
        vocab_size=500,
        embed_dim=64,
        hidden_dim=128,
        fusion_dim=64,
        num_classes=2
    )
    
    # 创建优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    
    # 创建训练数据
    texts, image_paths, labels = create_mock_dataset(10)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    
    print(f"训练数据准备完成: {len(texts)} 个样本")
    
    # 训练几步
    model.train()
    for step in range(3):
        optimizer.zero_grad()
        
        logits = model(texts, image_paths)
        loss = criterion(logits, labels_tensor)
        
        loss.backward()
        optimizer.step()
        
        print(f"Step {step+1}: Loss = {loss.item():.4f}")
    
    print("✅ 训练步骤测试通过！")
    return True

if __name__ == "__main__":
    success = True
    
    try:
        success &= test_model_architecture()
        success &= test_training_step()
        
        if success:
            print("\n🎉 所有测试都通过了！新架构工作正常。")
        else:
            print("\n❌ 部分测试失败。")
            
    except Exception as e:
        print(f"\n💥 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        success = False
    
    sys.exit(0 if success else 1)