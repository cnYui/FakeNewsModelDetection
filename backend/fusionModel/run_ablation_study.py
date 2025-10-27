#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
执行Ablation研究
测试不同特征组合对模型性能的影响
"""

import os
import sys
import json
import torch
import argparse
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入自定义模块
from fusionModelsnew.TransformerFusionModel import FusionModelWrapper
from fusionModelsnew.train_fusion_model import (
    setup_device, load_models, create_datasets, create_dataloaders, evaluate_model
)

class AblationFusionModelWrapper(FusionModelWrapper):
    """
    用于Ablation研究的融合模型包装器
    可以控制使用哪些特征
    """
    def __init__(self, text_model, image_model, fusion_dim=512, num_classes=2,
                 use_bert=True, use_clip_text=True, use_resnet=True, use_clip_vision=True):
        super().__init__(text_model, image_model, fusion_dim, num_classes)
        
        # 特征使用标志
        self.use_bert = use_bert
        self.use_clip_text = use_clip_text
        self.use_resnet = use_resnet
        self.use_clip_vision = use_clip_vision
        
        print(f"Ablation设置: BERT={use_bert}, CLIP文本={use_clip_text}, "
              f"ResNet={use_resnet}, CLIP视觉={use_clip_vision}")
    
    def forward(self, bert_input_ids, bert_attention_mask, clip_input_ids, 
                clip_attention_mask, resnet_image, clip_pixel_values):
        """
        前向传播，根据设置决定使用哪些特征
        
        Args:
            bert_input_ids: BERT输入ID [batch_size, seq_len]
            bert_attention_mask: BERT注意力掩码 [batch_size, seq_len]
            clip_input_ids: CLIP输入ID [batch_size, seq_len]
            clip_attention_mask: CLIP注意力掩码 [batch_size, seq_len]
            resnet_image: ResNet输入图像 [batch_size, 3, H, W]
            clip_pixel_values: CLIP输入图像 [batch_size, 3, H, W]
            
        Returns:
            logits: 分类logits [batch_size, num_classes]
        """
        batch_size = bert_input_ids.shape[0]
        device = bert_input_ids.device
        
        # 提取文本特征
        if self.use_bert:
            bert_features = self.text_model.extract_bert_features(
                input_ids=bert_input_ids,
                attention_mask=bert_attention_mask
            )
        else:
            # 如果不使用BERT，创建全零特征
            bert_features = torch.zeros(batch_size, self.bert_dim, device=device)
        
        if self.use_clip_text:
            clip_text_features = self.text_model.extract_clip_features(
                input_ids=clip_input_ids,
                attention_mask=clip_attention_mask
            )
        else:
            # 如果不使用CLIP文本，创建全零特征
            clip_text_features = torch.zeros(batch_size, self.clip_text_dim, device=device)
        
        # 提取图像特征
        if self.use_resnet:
            resnet_features = self.image_model.extract_resnet_features(resnet_image)
        else:
            # 如果不使用ResNet，创建全零特征
            resnet_features = torch.zeros(batch_size, self.resnet_dim, device=device)
        
        if self.use_clip_vision:
            clip_vision_features = self.image_model.extract_clip_features(clip_pixel_values)
        else:
            # 如果不使用CLIP视觉，创建全零特征
            clip_vision_features = torch.zeros(batch_size, self.clip_vision_dim, device=device)
        
        # 使用融合模型进行特征融合和分类
        logits, _ = self.fusion_model(
            bert_features=bert_features,
            clip_text_features=clip_text_features,
            resnet_features=resnet_features,
            clip_vision_features=clip_vision_features
        )
        
        return logits

def run_ablation_experiment(args, feature_combination, use_bert, use_clip_text, use_resnet, use_clip_vision):
    """
    运行单个ablation实验
    
    Args:
        args: 命令行参数
        feature_combination: 特征组合名称
        use_bert: 是否使用BERT特征
        use_clip_text: 是否使用CLIP文本特征
        use_resnet: 是否使用ResNet特征
        use_clip_vision: 是否使用CLIP视觉特征
        
    Returns:
        result: 实验结果
    """
    print(f"\n开始实验: {feature_combination}")
    
    # 设置设备
    device = setup_device(args.device)
    
    # 加载模型
    text_model, image_model, bert_tokenizer, clip_tokenizer, clip_processor = load_models(args)
    
    # 创建数据集
    train_dataset, val_dataset, test_dataset = create_datasets(
        args, bert_tokenizer, clip_tokenizer, clip_processor
    )
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, args.batch_size
    )
    
    # 创建ablation模型
    model = AblationFusionModelWrapper(
        text_model=text_model,
        image_model=image_model,
        fusion_dim=256,
        num_classes=2,
        use_bert=use_bert,
        use_clip_text=use_clip_text,
        use_resnet=use_resnet,
        use_clip_vision=use_clip_vision
    )
    model.to(device)
    
    # 如果有预训练模型，加载权重
    if args.pretrained_model_path and os.path.exists(args.pretrained_model_path):
        print(f"加载预训练模型: {args.pretrained_model_path}")
        model.load_state_dict(torch.load(args.pretrained_model_path, map_location=device))
    
    # 评估模型
    metrics = evaluate_model(model, test_loader, device)
    
    # 打印评估结果
    print(f"\n{feature_combination} 评估结果:")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"精确率: {metrics['precision']:.4f}")
    print(f"召回率: {metrics['recall']:.4f}")
    print(f"F1分数: {metrics['f1']:.4f}")
    
    # 返回结果
    result = {
        'feature_combination': feature_combination,
        'use_bert': use_bert,
        'use_clip_text': use_clip_text,
        'use_resnet': use_resnet,
        'use_clip_vision': use_clip_vision,
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1': float(metrics['f1']),
        'confusion_matrix': metrics['confusion_matrix'].tolist()
    }
    
    return result

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="执行Ablation研究")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, default="../data", help="数据目录")
    parser.add_argument("--train_file", type=str, default="train.csv", help="训练文件")
    parser.add_argument("--val_file", type=str, default="val.csv", help="验证文件")
    parser.add_argument("--test_file", type=str, default="test.csv", help="测试文件")
    parser.add_argument("--images_dir", type=str, default="../data/images", help="图像目录")
    parser.add_argument("--test_images_dir", type=str, default=None, help="测试图像目录（如果与训练图像目录不同）")
    parser.add_argument("--max_samples", type=int, default=None, help="最大样本数")
    
    # 模型参数
    parser.add_argument("--text_model_path", type=str, default='../saved_models/text_model_chinese.pth', help="文本模型路径")
    parser.add_argument("--image_model_path", type=str, default=None, help="图像模型路径")
    parser.add_argument("--model_cache_dir", type=str, default="models", help="模型缓存目录")
    parser.add_argument("--pretrained_model_path", type=str, default="models/fusion_model_cuda.pth", help="预训练融合模型路径")
    parser.add_argument("--device", type=str, default="cuda", help="设备：cuda, cpu, mps 或 auto")
    
    # 实验参数
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    parser.add_argument("--output_file", type=str, default="ablation_results/ablation_study_results.json", help="输出文件路径")
    
    # 解析参数
    args = parser.parse_args()
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # 定义实验配置
    experiments = [
        {
            'name': 'All Features',
            'use_bert': True,
            'use_clip_text': True,
            'use_resnet': True,
            'use_clip_vision': True
        },
        {
            'name': 'BERT Only',
            'use_bert': True,
            'use_clip_text': False,
            'use_resnet': False,
            'use_clip_vision': False
        },
        {
            'name': 'CLIP Text Only',
            'use_bert': False,
            'use_clip_text': True,
            'use_resnet': False,
            'use_clip_vision': False
        },
        {
            'name': 'ResNet Only',
            'use_bert': False,
            'use_clip_text': False,
            'use_resnet': True,
            'use_clip_vision': False
        },
        {
            'name': 'CLIP Vision Only',
            'use_bert': False,
            'use_clip_text': False,
            'use_resnet': False,
            'use_clip_vision': True
        },
        {
            'name': 'All Text Features',
            'use_bert': True,
            'use_clip_text': True,
            'use_resnet': False,
            'use_clip_vision': False
        },
        {
            'name': 'All Image Features',
            'use_bert': False,
            'use_clip_text': False,
            'use_resnet': True,
            'use_clip_vision': True
        }
    ]
    
    # 运行实验
    results = []
    for exp in experiments:
        result = run_ablation_experiment(
            args=args,
            feature_combination=exp['name'],
            use_bert=exp['use_bert'],
            use_clip_text=exp['use_clip_text'],
            use_resnet=exp['use_resnet'],
            use_clip_vision=exp['use_clip_vision']
        )
        results.append(result)
    
    # 保存结果
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n所有实验结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()
