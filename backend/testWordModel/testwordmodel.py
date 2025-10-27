import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, CLIPTokenizer, CLIPTextModel
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 假新闻数据集类
class FakeNewsDataset(Dataset):
    def __init__(self, csv_path, bert_tokenizer, clip_tokenizer, max_length=512, clip_max_length=77):
        """
        初始化数据集
        
        Args:
            csv_path: CSV文件路径
            bert_tokenizer: BERT分词器
            clip_tokenizer: CLIP分词器
            max_length: BERT最大序列长度
            clip_max_length: CLIP最大序列长度
        """
        self.bert_tokenizer = bert_tokenizer
        self.clip_tokenizer = clip_tokenizer
        self.max_length = max_length
        self.clip_max_length = clip_max_length
        
        # 加载CSV数据
        print(f"加载数据集: {csv_path}")
        self.df = pd.read_csv(csv_path)
        print(f"数据集加载完成，共有{len(self.df)}条记录")
        
        # 显示数据集的前几行
        print("数据集示例:")
        print(self.df.head())
        
        # 检查标签分布
        print("标签分布:")
        print(self.df['label'].value_counts())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['text'])
        label = int(row['label'])
        
        # 使用BERT分词器处理文本
        bert_encoding = self.bert_tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 使用CLIP分词器处理文本
        clip_encoding = self.clip_tokenizer(
            text,
            max_length=self.clip_max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'bert_input_ids': bert_encoding['input_ids'].squeeze(0),
            'bert_attention_mask': bert_encoding['attention_mask'].squeeze(0),
            'clip_input_ids': clip_encoding['input_ids'].squeeze(0),
            'clip_attention_mask': clip_encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label)
        }

class MultiModalTextFakeNewsDetector(nn.Module):
    def __init__(self, num_classes=2):
        super(MultiModalTextFakeNewsDetector, self).__init__()
        
        # 使用DistilBERT模型提取深层语义信息
        from transformers import DistilBertModel
        self.bert_encoder = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.bert_dim = 768
        
        # 使用CLIP文本编码器提取文本的视觉关联特征
        self.clip_text_encoder = CLIPTextModel.from_pretrained('openai/clip-vit-base-patch32')
        self.clip_dim = 512  # CLIP文本编码器输出维度
        
        # 特征对齐层 - 确保维度匹配
        self.bert_alignment = nn.Linear(self.bert_dim, 512)
        self.clip_alignment = nn.Linear(self.clip_dim, 512)
        
        # 特征融合层
        self.fusion = nn.Sequential(
            nn.Linear(512 + 512, 512),  # 输入维度是两个对齐后的特征拼接
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, bert_input_ids, bert_attention_mask, clip_input_ids, clip_attention_mask):
        # BERT文本特征提取（深层语义信息）
        bert_outputs = self.bert_encoder(
            input_ids=bert_input_ids,
            attention_mask=bert_attention_mask
        )
        # 使用[CLS]标记的输出作为BERT文本表示
        bert_features = bert_outputs.last_hidden_state[:, 0]  # [batch_size, bert_dim]
        
        # CLIP文本特征提取（视觉关联特征）
        clip_outputs = self.clip_text_encoder(
            input_ids=clip_input_ids,
            attention_mask=clip_attention_mask
        )
        # 使用CLIP文本编码器的输出
        clip_features = clip_outputs.pooler_output  # [batch_size, clip_dim]
        
        # 特征对齐 - 将BERT和CLIP特征映射到相同的维度空间
        bert_aligned = self.bert_alignment(bert_features)  # [batch_size, 512]
        clip_aligned = self.clip_alignment(clip_features)  # [batch_size, 512]
        
        # 特征融合 - 拼接对齐后的特征
        combined_features = torch.cat([bert_aligned, clip_aligned], dim=1)  # [batch_size, 512+512]
        fused_features = self.fusion(combined_features)  # [batch_size, 512]
        
        # 分类
        logits = self.classifier(fused_features)
        
        # 返回logits和原始特征，以便与融合模型兼容
        return logits, bert_features, clip_features

def test_model(model_path, test_loader, device='cpu'):
    """
    测试预训练模型的性能
    
    Args:
        model_path: 模型权重文件路径
        test_loader: 测试数据加载器
        device: 计算设备
    """
    print(f"正在测试模型: {model_path}")
    
    # 创建模型
    model = MultiModalTextFakeNewsDetector()
    
    # 加载模型权重
    try:
        print("开始加载模型，这可能需要一些时间...")
        # 添加进度显示
        import time
        import sys
        start_time = time.time()
        loading_chars = ['|', '/', '-', '\\']
        i = 0
        
        # 创建一个加载进度显示的线程
        import threading
        stop_loading = threading.Event()
        
        def loading_indicator():
            i = 0
            while not stop_loading.is_set():
                sys.stdout.write(f"\r加载模型中 {loading_chars[i % len(loading_chars)]} 已用时间: {int(time.time() - start_time)}秒")
                sys.stdout.flush()
                time.sleep(0.2)
                i += 1
        
        # 启动加载指示器线程
        loading_thread = threading.Thread(target=loading_indicator)
        loading_thread.daemon = True
        loading_thread.start()
        
        try:
            # 尝试直接加载模型状态字典
            checkpoint = torch.load(model_path, map_location=device)
            
            # 停止加载指示器
            stop_loading.set()
            loading_thread.join()
            sys.stdout.write("\r")
            sys.stdout.flush()
            
            print(f"模型加载完成，用时 {int(time.time() - start_time)} 秒")
            
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    print("成功从checkpoint的model_state_dict加载模型权重")
                elif 'state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['state_dict'])
                    print("成功从checkpoint的state_dict加载模型权重")
                else:
                    # 尝试直接加载字典
                    model.load_state_dict(checkpoint)
                    print("成功直接从字典加载模型权重")
            else:
                model.load_state_dict(checkpoint)
                print("成功加载模型权重")
        except Exception as e:
            # 确保停止加载指示器
            stop_loading.set()
            loading_thread.join()
            sys.stdout.write("\r")
            sys.stdout.flush()
            raise e
    except Exception as e:
        print(f"加载模型失败: {e}")
        return None
    
    # 将模型移动到指定设备
    model = model.to(device)
    
    # 评估模型
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="评估进度"):
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # 获取模型输出
            outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, clip_attention_mask)
            _, predicted = torch.max(outputs[0].data, 1)
            
            # 收集预测结果
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算各项指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted')
    recall = recall_score(all_labels, all_preds, average='weighted')
    f1 = f1_score(all_labels, all_preds, average='weighted')
    conf_matrix = confusion_matrix(all_labels, all_preds)
    
    # 打印结果
    print("\n模型评估结果:")
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1分数 (F1 Score): {f1:.4f}")
    
    # 打印混淆矩阵
    print("\n混淆矩阵:")
    print(conf_matrix)
    
    # 可视化混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    
    # 保存混淆矩阵图
    confusion_matrix_path = os.path.join(os.path.dirname(model_path), 'word_model_confusion_matrix.png')
    plt.savefig(confusion_matrix_path)
    print(f"混淆矩阵已保存到: {confusion_matrix_path}")
    
    # 计算每个类别的指标
    class_names = ['真新闻', '假新闻']
    for i, class_name in enumerate(class_names):
        class_precision = precision_score(all_labels, all_preds, labels=[i], average='weighted')
        class_recall = recall_score(all_labels, all_preds, labels=[i], average='weighted')
        class_f1 = f1_score(all_labels, all_preds, labels=[i], average='weighted')
        print(f"\n类别 '{class_name}' 的指标:")
        print(f"精确率: {class_precision:.4f}")
        print(f"召回率: {class_recall:.4f}")
        print(f"F1分数: {class_f1:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': conf_matrix
    }

def train_model(model, train_loader, val_loader, device, num_epochs=10, lr=2e-5, weight_decay=1e-4, save_path='text_model.pth'):
    """
    训练模型
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 设备
        num_epochs: 训练轮数
        lr: 学习率
        weight_decay: 权重衰减
        save_path: 模型保存路径
    """
    # 将模型移动到设备
    model = model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 训练循环
    best_val_loss = float('inf')
    
    # 梯度累积步数，减少内存使用
    accumulation_steps = 8  # 从4增加到8，以使用更大的有效批次大小
    
    for epoch in range(num_epochs):
        # 训练模式
        model.train()
        train_loss = 0.0
        
        # 使用tqdm显示进度条
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        
        optimizer.zero_grad()  # 在循环外部清零梯度
        
        for i, batch in enumerate(train_pbar):
            # 将数据移动到设备
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, clip_attention_mask)
            
            # 计算损失
            loss = criterion(outputs[0], labels)
            
            # 缩放损失以适应梯度累积
            loss = loss / accumulation_steps
            
            # 反向传播
            loss.backward()
            
            # 累加损失（使用未缩放的损失值进行显示）
            train_loss += loss.item() * accumulation_steps
            
            # 更新进度条
            train_pbar.set_postfix({'loss': loss.item() * accumulation_steps})
            
            # 梯度累积更新
            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()
                
                # 手动清理一些内存
                if device == torch.device('mps'):
                    # MPS设备特殊处理
                    torch.mps.empty_cache()
                elif device == torch.device('cuda'):
                    # CUDA设备特殊处理
                    torch.cuda.empty_cache()
        
        # 计算平均训练损失
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证模式
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        # 使用tqdm显示进度条
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        
        with torch.no_grad():
            for batch in val_pbar:
                # 将数据移动到设备
                bert_input_ids = batch['bert_input_ids'].to(device)
                bert_attention_mask = batch['bert_attention_mask'].to(device)
                clip_input_ids = batch['clip_input_ids'].to(device)
                clip_attention_mask = batch['clip_attention_mask'].to(device)
                labels = batch['label'].to(device)
                
                # 前向传播
                outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, clip_attention_mask)
                
                # 计算损失
                loss = criterion(outputs[0], labels)
                
                # 累加损失
                val_loss += loss.item()
                
                # 计算准确率
                _, predicted = torch.max(outputs[0].data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # 更新进度条
                val_pbar.set_postfix({'loss': loss.item()})
        
        # 计算平均验证损失和准确率
        avg_val_loss = val_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        # 打印训练信息
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.2f}%")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"保存最佳模型到 {save_path}")
            
            # 确保保存目录存在
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            
            # 保存模型
            torch.save(model.state_dict(), save_path)
    
    return model

def main():
    """
    主函数
    """
    # 设置设备（支持CUDA、MPS和CPU）
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"使用设备: {device}")
    
    # 设置数据路径
    data_dir = '/Users/wujianxiang/Documents/GitHub/models/data'
    train_path = os.path.join(data_dir, 'train.csv')
    val_path = os.path.join(data_dir, 'val.csv')
    test_path = os.path.join(data_dir, 'test.csv')
    
    # 设置模型保存路径
    model_save_dir = '/Users/wujianxiang/Documents/GitHub/models/saved_models'
    os.makedirs(model_save_dir, exist_ok=True)
    model_save_path = os.path.join(model_save_dir, 'text_model.pth')
    
    # 使用部分数据集进行训练
    use_small_dataset = False  # 设置为False以使用全部数据集
    small_dataset_size = 100  # 小数据集的大小
    
    # 使用部分训练数据（30%）以加快训练速度
    use_partial_data = True
    partial_data_ratio = 0.3  # 使用30%的训练数据
    
    # 初始化分词器
    print("加载分词器...")
    bert_tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    clip_tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    
    # 创建数据集
    print("创建数据集...")
    
    # 如果使用小数据集，则直接只加载部分数据
    if use_small_dataset:
        print(f"使用小数据集进行测试（每个集合最多{small_dataset_size}条数据）")
        
        # 加载小数据集
        train_df = pd.read_csv(train_path).head(small_dataset_size)
        val_df = pd.read_csv(val_path).head(small_dataset_size)
        test_df = pd.read_csv(test_path).head(small_dataset_size)
        
        # 保存小数据集临时文件
        small_train_path = os.path.join(data_dir, 'small_train.csv')
        small_val_path = os.path.join(data_dir, 'small_val.csv')
        small_test_path = os.path.join(data_dir, 'small_test.csv')
        
        train_df.to_csv(small_train_path, index=False)
        val_df.to_csv(small_val_path, index=False)
        test_df.to_csv(small_test_path, index=False)
        
        # 使用小数据集创建数据集对象
        train_dataset = FakeNewsDataset(small_train_path, bert_tokenizer, clip_tokenizer)
        val_dataset = FakeNewsDataset(small_val_path, bert_tokenizer, clip_tokenizer)
        test_dataset = FakeNewsDataset(small_test_path, bert_tokenizer, clip_tokenizer)
        
        print(f"训练集: {len(train_dataset)}条, 验证集: {len(val_dataset)}条, 测试集: {len(test_dataset)}条")
    else:
        # 使用完整数据集或部分数据集
        if use_partial_data:
            print(f"使用部分训练数据（{int(partial_data_ratio*100)}%）以加快训练速度")
            # 加载数据
            train_df = pd.read_csv(train_path)
            # 随机抽样30%的数据
            train_df = train_df.sample(frac=partial_data_ratio, random_state=42).reset_index(drop=True)
            # 保存部分数据集临时文件
            partial_train_path = os.path.join(data_dir, 'partial_train.csv')
            train_df.to_csv(partial_train_path, index=False)
            train_dataset = FakeNewsDataset(partial_train_path, bert_tokenizer, clip_tokenizer)
        else:
            train_dataset = FakeNewsDataset(train_path, bert_tokenizer, clip_tokenizer)
        
        val_dataset = FakeNewsDataset(val_path, bert_tokenizer, clip_tokenizer)
        test_dataset = FakeNewsDataset(test_path, bert_tokenizer, clip_tokenizer)
        
        print(f"训练集: {len(train_dataset)}条, 验证集: {len(val_dataset)}条, 测试集: {len(test_dataset)}条")
    
    # 创建数据加载器
    batch_size = 8  # 从16改回8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 创建模型
    print("创建模型...")
    model = MultiModalTextFakeNewsDetector()
    
    # 训练模型
    print("开始训练模型...")
    model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=10,  # 设置为10
        lr=2e-5,
        weight_decay=1e-4,
        save_path=model_save_path
    )
    
    # 测试模型
    print("测试模型性能...")
    test_model(model_save_path, test_loader, device)
    
    print("训练和评估完成！")

if __name__ == '__main__':
    main()