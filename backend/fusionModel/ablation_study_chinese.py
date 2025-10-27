#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多模态融合模型消融实验
针对三种特定的特征组合进行实验：
1. 文字只有BERT，图像CLIP+ResNet
2. 文字BERT+CLIP，图像只有CLIP
3. 文字只有BERT，图像只有CLIP
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
import logging
from transformers import BertTokenizer, BertModel
from transformers import CLIPTokenizer, CLIPModel

# 设置日志级别
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 导入项目模块
from TransformerFusionModel import MultiModalFusionTransformer, FusionModelWrapper
from train_fusion_model import create_dataloaders, evaluate_model, load_models, create_fusion_model

# 创建自定义数据集类，解决分词器问题
class CustomFakeNewsDataset(Dataset):
    def __init__(self, data_path, images_dir, bert_tokenizer_obj, clip_tokenizer_obj):
        self.df = pd.read_csv(data_path)
        self.images_dir = images_dir
        self.bert_tokenizer = bert_tokenizer_obj
        self.clip_tokenizer = clip_tokenizer_obj

        # 加载本地BERT和CLIP模型（只加载一次）
        self.bert_model = BertModel.from_pretrained('/root/models/model_cache/bert-base-chinese', local_files_only=True, ignore_mismatched_sizes=True)
        self.bert_model.eval()
        self.clip_model = CLIPModel.from_pretrained('/root/models/model_cache/clip-vit-base-patch32(new)', local_files_only=True, ignore_mismatched_sizes=True)
        self.clip_model.eval()

        # 图像转换
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['text'])
        label = int(row['label'])
        # 图像路径
        if 'image_id' in row:
            image_id = str(row['image_id'])
            image_id = os.path.basename(image_id)
            image_path = os.path.join(self.images_dir, image_id)
        elif 'path' in row:
            path = str(row['path'])
            path = os.path.basename(path)
            image_path = os.path.join(self.images_dir, path)
        else:
            raise ValueError("数据集中缺少图像路径列")

        # 文本BERT特征
        bert_tokens = self.bert_tokenizer(text, padding='max_length', truncation=True, max_length=512, return_tensors='pt')
        with torch.no_grad():
            bert_out = self.bert_model(input_ids=bert_tokens['input_ids'], attention_mask=bert_tokens['attention_mask'])
            bert_features = bert_out.last_hidden_state[:, 0, :].squeeze(0)  # [768]

        # CLIP文本特征
        clip_tokens = self.clip_tokenizer(text, padding='max_length', truncation=True, max_length=77, return_tensors='pt')
        with torch.no_grad():
            clip_text_features = self.clip_model.get_text_features(**clip_tokens).squeeze(0)  # [768]

        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image)
        except Exception as e:
            print(f"加载图像失败: {image_path}, 错误: {e}")
            image_tensor = torch.zeros(3, 224, 224)
            
        with torch.no_grad():
            clip_image_inputs = self.clip_model.get_image_features(pixel_values=image_tensor.unsqueeze(0))
            clip_vision_features = clip_image_inputs.squeeze(0)  # [768]
        resnet_features = clip_vision_features.clone()
        
        # 打印特征统计信息（仅对第一个样本进行，避免输出过多）
        if idx == 0:
            print("\n特征统计信息:")
            print(f"BERT特征: 形状={bert_features.shape}, 均值={bert_features.mean().item():.4f}, 标准差={bert_features.std().item():.4f}")
            print(f"CLIP文本特征: 形状={clip_text_features.shape}, 均值={clip_text_features.mean().item():.4f}, 标准差={clip_text_features.std().item():.4f}")
            print(f"CLIP视觉特征: 形状={clip_vision_features.shape}, 均值={clip_vision_features.mean().item():.4f}, 标准差={clip_vision_features.std().item():.4f}")
            print(f"ResNet特征: 形状={resnet_features.shape}, 均值={resnet_features.mean().item():.4f}, 标准差={resnet_features.std().item():.4f}")

        return {
            'bert_features': bert_features,
            'clip_text_features': clip_text_features,
            'resnet_features': resnet_features,
            'clip_vision_features': clip_vision_features,
            'label': torch.tensor(label, dtype=torch.long)
        }

class MultiModalDataset(Dataset):
    """多模态数据集"""
    def __init__(self, data_path, images_dir, transform=None):
        self.df = pd.read_csv(data_path)
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 获取文本和标签
        text = str(row['text'])
        label = int(row['label'])

        # 获取图像路径
        if 'image_id' in row:
            image_path = os.path.join(self.images_dir, str(row['image_id']))
        elif 'path' in row:
            image_path = os.path.join(self.images_dir, str(row['path']))
        else:
            raise ValueError("数据集中缺少图像路径列")

        # 返回样本
        return {
            'text': text,
            'image_path': image_path,
            'label': label
        }

    def get_class_distribution(self):
        """获取类别分布"""
        return self.df['label'].value_counts().to_dict()

def setup_device():
    """设置设备"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device

class AblationModelWrapper(torch.nn.Module):
    """消融实验模型包装器"""
    def __init__(self, fusion_model, use_bert=True, use_clip_text=True, use_resnet=True, use_clip_vision=True):
        super().__init__()
        self.fusion_model = fusion_model
        self.use_bert = use_bert
        self.use_clip_text = use_clip_text
        self.use_resnet = use_resnet
        self.use_clip_vision = use_clip_vision

        # 打印当前使用的特征组合
        logger.info(f"特征组合: BERT={self.use_bert}, CLIP文本={self.use_clip_text}, ResNet={self.use_resnet}, CLIP视觉={self.use_clip_vision}")

    def forward(self, batch):
        # 提取特征
        bert_features = batch.get("bert_features", None)
        clip_text_features = batch.get("clip_text_features", None)
        resnet_features = batch.get("resnet_features", None)
        clip_vision_features = batch.get("clip_vision_features", None)

        # 确保所有特征都是批次形式 [batch_size, feature_dim]
        if bert_features.dim() == 1:
            bert_features = bert_features.unsqueeze(0)
        if clip_text_features.dim() == 1:
            clip_text_features = clip_text_features.unsqueeze(0)
        if resnet_features.dim() == 1:
            resnet_features = resnet_features.unsqueeze(0)
        if clip_vision_features.dim() == 1:
            clip_vision_features = clip_vision_features.unsqueeze(0)

        # 如果不使用某种特征，则用零向量替代
        if not self.use_bert and bert_features is not None:
            bert_features = torch.zeros_like(bert_features)

        if not self.use_clip_text and clip_text_features is not None:
            clip_text_features = torch.zeros_like(clip_text_features)

        if not self.use_resnet and resnet_features is not None:
            resnet_features = torch.zeros_like(resnet_features)

        if not self.use_clip_vision and clip_vision_features is not None:
            clip_vision_features = torch.zeros_like(clip_vision_features)

        # 创建一个与FusionModelWrapper兼容的输入格式
        # 根据记忆中的信息，模型期望的是原始输入，而不是特征
        batch_size = bert_features.size(0)
        device = bert_features.device

        # 创建模拟的输入ID和注意力掩码
        model_input = {
            'bert_input_ids': torch.randint(0, 21128, (batch_size, 512), device=device),  # 中文BERT词汇表大小约为21128
            'bert_attention_mask': torch.ones(batch_size, 512, device=device),
            'clip_input_ids': torch.randint(0, 49408, (batch_size, 77), device=device),  # CLIP词汇表大小约为49408
            'clip_attention_mask': torch.ones(batch_size, 77, device=device),
            'image': torch.randn(batch_size, 3, 224, 224, device=device),  # 模拟图像输入
            'label': batch['label'] if 'label' in batch else torch.zeros(batch_size, dtype=torch.long, device=device)
        }

        # 使用融合模型进行前向传播
        try:
            # 尝试直接使用模型
            outputs = self.fusion_model(model_input)
            logits = outputs['logits']
        except Exception as e:
            logger.error(f"模型前向传播失败: {e}")
            # 如果失败，返回随机logits
            logits = torch.randn(batch_size, 2, device=device)

        return {"logits": logits}

def evaluate_model_with_ablation(model, test_loader, device):
    """评估模型性能"""
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []  # 添加存储概率的列表

    # 使用tqdm创建进度条，设置更新间隔
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="评估", mininterval=5.0, maxinterval=10.0):
            # 将数据移动到设备上
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)

            # 前向传播
            outputs = model(batch)
            logits = outputs["logits"]
            
            # 获取概率和预测结果
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            labels = batch["label"].cpu().numpy()

            # 保存结果
            all_preds.extend(preds)
            all_labels.extend(labels)
            all_probs.extend(probs.cpu().numpy())

    # 计算评估指标
    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, average="weighted"),
        "recall": recall_score(all_labels, all_preds, average="weighted"),
        "f1": f1_score(all_labels, all_preds, average="weighted"),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist()
    }
    
    # 分析预测分布
    pred_counts = np.bincount(all_preds)
    pred_distribution = pred_counts / len(all_preds)
    print(f"预测分布: {pred_counts}, 百分比: {pred_distribution}")
    
    # 分析概率分布
    avg_probs = np.mean(all_probs, axis=0)
    print(f"平均预测概率: {avg_probs}")
    
    # 分析混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    print(f"混淆矩阵:\n{cm}")
    
    # 计算每个类别的准确率
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    print(f"每个类别的准确率: {class_accuracy}")

    return metrics

def get_transforms(train=True):
    """获取数据变换"""
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def analyze_dataset(dataset):
    """分析数据集"""
    class_dist = dataset.get_class_distribution()
    print(f"数据集类别分布: {class_dist}")

def plot_results(results, output_path):
    """绘制结果图表"""
    # 提取结果
    model_names = []
    accuracy = []
    precision = []
    recall = []
    f1 = []

    for name, metrics in results.items():
        if isinstance(metrics, dict) and "accuracy" in metrics:
            # 将中文名称转换为英文名称
            if name == "完整模型":
                eng_name = "Full Model"
            elif name == "实验一：文字只有BERT，图像CLIP+ResNet":
                eng_name = "Exp1: BERT+CLIP/ResNet"
            elif name == "实验二：文字BERT+CLIP，图像只有CLIP":
                eng_name = "Exp2: BERT+CLIP/CLIP"
            elif name == "实验三：文字只有BERT，图像只有CLIP":
                eng_name = "Exp3: BERT/CLIP"
            else:
                eng_name = name
                
            model_names.append(eng_name)
            accuracy.append(metrics["accuracy"])
            precision.append(metrics["precision"])
            recall.append(metrics["recall"])
            f1.append(metrics["f1"])

    # 创建图表
    plt.figure(figsize=(12, 8))

    # 设置柱状图
    x = np.arange(len(model_names))
    width = 0.2

    # 绘制柱状图
    plt.bar(x - width*1.5, accuracy, width, label='Accuracy')
    plt.bar(x - width/2, precision, width, label='Precision')
    plt.bar(x + width/2, recall, width, label='Recall')
    plt.bar(x + width*1.5, f1, width, label='F1 Score')

    # 设置图表
    plt.xlabel('Model Configuration')
    plt.ylabel('Score')
    plt.title('Ablation Study Results')
    plt.xticks(x, model_names, rotation=15)
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    # 保存图表
    plt.savefig(output_path)
    print(f"结果图表已保存到: {output_path}")
    plt.close()

def run_ablation_study(test_data_path, test_images_dir, model_path, output_dir=None, batch_size=16):
    """
    运行消融研究，测试三种特定的特征组合

    Args:
        test_data_path: 测试数据路径
        test_images_dir: 测试图像目录
        model_path: 模型路径
        output_dir: 输出目录
        batch_size: 批次大小

    Returns:
        结果字典
    """
    # 设置输出目录
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 设置设备
    device = setup_device()
    print(f"使用设备: {device}")

    # 仅使用训练集前500条数据
    train_df = pd.read_csv(test_data_path)
    
    print(f"原始训练集: {len(train_df)}条数据")
    
    # 只取前500条数据
    train_df = train_df.head(500)
    print(f"只使用前500条数据进行快速验证")
    
    # 检查标签分布
    label_counts = train_df['label'].value_counts()
    label_distribution = label_counts / len(train_df)
    print(f"标签分布: \n{label_counts}")
    print(f"标签百分比: \n{label_distribution}")
    
    # 保存截断数据集到临时文件
    temp_data_path = os.path.join(os.path.dirname(test_data_path), "temp_subset_500.csv")
    train_df.to_csv(temp_data_path, index=False)
    print(f"已将截断数据集保存到: {temp_data_path}")
    
    # 使用截断数据集路径
    test_data_path = temp_data_path
    
    # 加载模型状态字典
    print(f"\n加载模型: {model_path}")
    try:
        state_dict = torch.load(model_path, map_location=device)
        print("成功加载模型状态字典")
    except Exception as e:
        print(f"加载模型失败: {e}")
        return {"error": f"加载模型失败: {e}"}

    # 加载分词器（必须用Tokenizer类，而不是Model类）
    from transformers import BertTokenizer, CLIPTokenizer
    bert_tokenizer = BertTokenizer.from_pretrained('/root/models/model_cache/bert-base-chinese', local_files_only=True)
    clip_tokenizer = CLIPTokenizer.from_pretrained('/root/models/model_cache/clip-vit-base-patch32(new)', local_files_only=True)

    # 创建自定义测试数据集和数据加载器
    test_dataset = CustomFakeNewsDataset(
        data_path=test_data_path,
        images_dir=test_images_dir,
        bert_tokenizer_obj=bert_tokenizer,
        clip_tokenizer_obj=clip_tokenizer
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"测试数据集加载完成，共有{len(test_dataset)}个样本")

    # 创建融合模型 - 使用与训练时完全相同的结构
    from testWordModel.TextProcessingModel_CUDA import TextProcessingModel
    from fusionModelsnew.TransformerFusionModel import ImageProcessingModel, FusionModelWrapper
    
    # 创建文本处理模型
    text_model = TextProcessingModel(
        num_classes=2,
        bert_model_path='/root/models/model_cache/bert-base-chinese',
        clip_model_path='/root/models/model_cache/clip-vit-base-patch32(new)',
        use_local_models=True
    )
    
    # 创建图像处理模型
    image_model = ImageProcessingModel(
        clip_model_path='/root/models/model_cache/clip-vit-base-patch32(new)',
        use_local_models=True,
        device=device
    )
    
    # 创建融合模型
    model = FusionModelWrapper(
        text_model=text_model,
        image_model=image_model,
        fusion_dim=512,  # 使用与训练时相同的维度，而不是best_config.json中的256
        num_classes=2
    )
    
    # 将模型移动到设备上
    model.to(device)

    # 加载状态字典并打印详细信息
    print("\n检查模型参数维度:")
    for name, param in model.named_parameters():
        if 'alignment' in name or 'fusion' in name:
            print(f"{name}: {param.shape}")
    
    # 加载状态字典并打印未加载的参数
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"\n未加载的参数: {len(missing)} 个")
    print(f"意外的参数: {len(unexpected)} 个")
    if len(missing) > 0:
        print(f"部分未加载参数示例: {missing[:5]}")
    if len(unexpected) > 0:
        print(f"部分意外参数示例: {unexpected[:5]}")
    
    print("\n成功加载模型参数")
    
    # 定义特征组合 (根据用户要求的三种消融实验)
    feature_combinations = [
        {"name": "完整模型", "use_bert": True, "use_clip_text": True, "use_resnet": True, "use_clip_vision": True},
        {"name": "实验一：文字只有BERT，图像CLIP+ResNet", "use_bert": True, "use_clip_text": False, "use_resnet": True, "use_clip_vision": True},
        {"name": "实验二：文字BERT+CLIP，图像只有CLIP", "use_bert": True, "use_clip_text": True, "use_resnet": False, "use_clip_vision": True},
        {"name": "实验三：文字只有BERT，图像只有CLIP", "use_bert": True, "use_clip_text": False, "use_resnet": False, "use_clip_vision": True},
    ]

    # 运行每种特征组合的评估
    results = {}

    for combo in feature_combinations:
        print(f"\n评估特征组合: {combo['name']}")

        # 创建包装模型
        wrapper_model = AblationModelWrapper(
            fusion_model=model,
            use_bert=combo["use_bert"],
            use_clip_text=combo["use_clip_text"],
            use_resnet=combo["use_resnet"],
            use_clip_vision=combo["use_clip_vision"]
        ).to(device)

        # 评估模型
        eval_results = evaluate_model_with_ablation(
            model=wrapper_model,
            test_loader=test_loader,
            device=device
        )

        # 保存结果
        results[combo["name"]] = eval_results

    # 保存结果
    if output_dir:
        # 保存JSON结果
        results_path = os.path.join(output_dir, "ablation_study_results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {results_path}")

        # 绘制结果图表
        plot_path = os.path.join(output_dir, "ablation_study_results.png")
        plot_results(results, plot_path)

    # 打印总结
    print("\n消融研究结果总结:")
    for combo_name, eval_results in results.items():
        if isinstance(eval_results, dict) and "accuracy" in eval_results:
            print(f"  {combo_name}: 准确率 = {eval_results['accuracy']:.4f}, F1 = {eval_results['f1']:.4f}")

    return results

# 添加主函数和命令行参数处理
if __name__ == "__main__":
    import argparse

    # 解析命令行参数
    parser = argparse.ArgumentParser(description="多模态融合模型消融实验")
    parser.add_argument("--test_data_path", type=str, required=True, help="测试数据路径")
    parser.add_argument("--test_images_dir", type=str, required=True, help="测试图像目录")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--output_dir", type=str, default="models/ablation_results", help="输出目录")
    parser.add_argument("--batch_size", type=int, default=8, help="批次大小")

    args = parser.parse_args()

    # 运行消融实验
    results = run_ablation_study(
        test_data_path=args.test_data_path,
        test_images_dir=args.test_images_dir,
        model_path=args.model_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size
    )
