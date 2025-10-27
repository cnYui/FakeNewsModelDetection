import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, AdamW, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
import os
import time
from datetime import datetime

# --- 使用Optuna找到的最佳超参数配置 ---
MODEL_PATH = '/root/models/model_cache/bert_model_local'
# 更新数据路径为新的数据集路径
DATA_PATH = '/root/models/data_hankai'
OUTPUT_DIR = '/root/models/testWordModel/bert_lstm_attention_best_model'
MAX_LEN = 128
BATCH_SIZE = 64
EPOCHS = 10
VALIDATION_SPLIT = 0.2  # 验证集比例
# 最佳超参数 (来自Optuna Trial 19)
LEARNING_RATE = 5.21e-05  # 优化后的学习率
LSTM_HIDDEN_DIM = 256     # 优化后的LSTM隐藏层维度
LSTM_LAYERS = 2           # 优化后的LSTM层数
DROPOUT = 0.33            # 优化后的Dropout比率
DEVICE = torch.device("cuda" if torch.cuda.is_available() else 
                     "mps" if torch.backends.mps.is_available() else "cpu")
EARLY_STOPPING_PATIENCE = 3
RANDOM_SEED = 42  # 设置随机种子，确保结果可重现

print(f"使用设备: {DEVICE}")
print(f"使用最佳超参数: LR={LEARNING_RATE}, LSTM_Dim={LSTM_HIDDEN_DIM}, LSTM_Layers={LSTM_LAYERS}, Dropout={DROPOUT}")

# --- Dataset Class ---
class TextDataset(Dataset):
    def __init__(self, data, tokenizer, max_len):
        # 修改初始化方法，接受DataFrame或文件路径
        if isinstance(data, pd.DataFrame):
            self.data = data
        else:
            self.data = pd.read_csv(data)
            
        if 'text' not in self.data.columns:
            raise ValueError(f"'text' column not found in dataset")
        self.data['text'] = self.data['text'].fillna('')
        
        # 对于中文BERT，不需要进行英文的文本清洗
        self.texts = self.data['text'].tolist()
        self.labels = self.data['label'].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def _preprocess_text(self, text):
        """简单的文本预处理，适用于中文文本"""
        # 移除多余的空格
        text = ' '.join(str(text).split())
        return text

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = int(self.labels[item])

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=True,  # 对于BERT模型需要返回token_type_ids
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding['token_type_ids'].flatten(),  # 添加token_type_ids
            'labels': torch.tensor(label, dtype=torch.long)
        }

# --- Attention Mechanism ---
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention_dim = hidden_dim
        # Linear layer to project LSTM hidden states
        self.W = nn.Linear(hidden_dim, hidden_dim)
        # Linear layer to compute attention scores (context vector)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_output):
        # lstm_output shape: (batch_size, seq_len, hidden_dim)

        # Project hidden states
        # score shape: (batch_size, seq_len, hidden_dim)
        score = torch.tanh(self.W(lstm_output))

        # Compute attention scores
        # attention_score shape: (batch_size, seq_len, 1)
        attention_score = self.v(score)

        # Apply softmax to get weights
        # attention_weights shape: (batch_size, seq_len, 1)
        attention_weights = F.softmax(attention_score, dim=1)

        # Compute context vector (weighted sum of hidden states)
        # context_vector shape: (batch_size, seq_len, hidden_dim)
        context_vector = attention_weights * lstm_output

        # Sum across sequence dimension to get final context vector
        # context_vector shape: (batch_size, hidden_dim)
        context_vector = torch.sum(context_vector, dim=1)

        return context_vector, attention_weights


# --- BERT+LSTM+Attention Model Definition ---
class BertLSTMClassifier(nn.Module):
    def __init__(self, bert_model_path, lstm_hidden_dim, num_labels, lstm_layers=1, dropout=0.1):
        super(BertLSTMClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_path)
        lstm_input_size = self.bert.config.hidden_size
        lstm_output_dim = lstm_hidden_dim * 2 # Bidirectional LSTM

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True
        )
        # Add the attention layer
        self.attention = Attention(lstm_output_dim)
        self.dropout = nn.Dropout(dropout)
        # Classifier input is now the output of the attention layer
        self.classifier = nn.Linear(lstm_output_dim, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        sequence_output = outputs.last_hidden_state

        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(sequence_output)
        # lstm_out shape: (batch_size, seq_len, lstm_hidden_dim * 2)

        # Attention forward pass
        # context_vector shape: (batch_size, lstm_hidden_dim * 2)
        context_vector, attention_weights = self.attention(lstm_out)

        # Apply dropout to the context vector
        dropped_output = self.dropout(context_vector)

        # Classification layer using the attention context vector
        logits = self.classifier(dropped_output)
        return logits

# --- Helper Functions ---
def compute_metrics(preds, labels):
    # Handle potential case where only one class is predicted
    try:
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
    except ValueError:
        # If only one class present in labels or preds, binary metrics might fail
        precision, recall, f1 = 0.0, 0.0, 0.0
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# --- 可视化函数 ---
def plot_training_history(history, save_dir):
    """绘制训练历史记录图表"""
    plt.figure(figsize=(12, 10))
    
    # 绘制损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='训练损失')
    plt.plot(history['val_loss'], label='验证损失')
    plt.title('训练和验证损失')
    plt.xlabel('轮次')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)
    
    # 绘制准确率曲线
    plt.subplot(2, 2, 2)
    plt.plot(history['val_accuracy'], label='验证准确率')
    plt.title('验证准确率')
    plt.xlabel('轮次')
    plt.ylabel('准确率')
    plt.legend()
    plt.grid(True)
    
    # 绘制F1分数曲线
    plt.subplot(2, 2, 3)
    plt.plot(history['val_f1'], label='验证F1分数')
    plt.title('验证F1分数')
    plt.xlabel('轮次')
    plt.ylabel('F1分数')
    plt.legend()
    plt.grid(True)
    
    # 绘制精确率和召回率曲线
    plt.subplot(2, 2, 4)
    plt.plot(history['val_precision'], label='验证精确率')
    plt.plot(history['val_recall'], label='验证召回率')
    plt.title('验证精确率和召回率')
    plt.xlabel('轮次')
    plt.ylabel('分数')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'))
    plt.close()
    print(f"训练历史记录图表已保存到 {os.path.join(save_dir, 'training_history.png')}")

def plot_confusion_matrix(y_true, y_pred, class_names, save_dir):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.close()
    print(f"混淆矩阵已保存到 {os.path.join(save_dir, 'confusion_matrix.png')}")

def generate_classification_report_plot(y_true, y_pred, class_names, save_dir):
    """生成分类报告并可视化"""
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    
    # 提取主要指标
    metrics_df = report_df.iloc[:-3]  # 排除avg行
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(metrics_df[['precision', 'recall', 'f1-score']], annot=True, cmap='YlGnBu', fmt='.3f')
    plt.title('分类报告')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'classification_report.png'))
    plt.close()
    
    # 保存分类报告为CSV
    report_df.to_csv(os.path.join(save_dir, 'classification_report.csv'))
    print(f"分类报告已保存到 {os.path.join(save_dir, 'classification_report.png')} 和 {os.path.join(save_dir, 'classification_report.csv')}")

# --- Main Training Logic ---
def train_model():
    # 设置随机种子，确保结果可重现
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    
    # 创建输出目录
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # 创建日志目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(OUTPUT_DIR, f"logs_{timestamp}")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    print(f"加载tokenizer: {MODEL_PATH}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)

    print(f"加载并处理数据集...")
    # 读取新的数据集格式（True.csv和Fake.csv）
    true_df = pd.read_csv(os.path.join(DATA_PATH, 'True.csv'))
    fake_df = pd.read_csv(os.path.join(DATA_PATH, 'Fake.csv'))
    
    # 添加标签列：0表示真实新闻，1表示虚假新闻
    true_df['label'] = 0
    fake_df['label'] = 1
    
    # 合并数据集
    df = pd.concat([true_df, fake_df], ignore_index=True)
    
    print(f"原始数据集大小: {len(df)} 条记录")
    print(f"真实新闻数量: {len(true_df)} 条记录")
    print(f"虚假新闻数量: {len(fake_df)} 条记录")
    
    # 划分训练集和验证集
    train_df, val_df = train_test_split(
        df, 
        test_size=VALIDATION_SPLIT, 
        random_state=RANDOM_SEED, 
        stratify=df['label']  # 确保标签分布一致
    )
    
    print(f"训练集大小: {len(train_df)} 条记录")
    print(f"验证集大小: {len(val_df)} 条记录")
    
    # 创建数据集对象
    train_dataset = TextDataset(train_df, tokenizer, MAX_LEN)
    val_dataset = TextDataset(val_df, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    num_labels = len(df['label'].unique())
    print(f"标签数量: {num_labels}")
    
    # 获取标签名称映射
    label_names = ["真实新闻", "虚假新闻"]
    
    print(f"初始化BERT+LSTM+Attention模型...")
    model = BertLSTMClassifier(
        bert_model_path=MODEL_PATH,
        lstm_hidden_dim=LSTM_HIDDEN_DIM,
        num_labels=num_labels,
        lstm_layers=LSTM_LAYERS,
        dropout=DROPOUT
    )
    model.to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    loss_fn = nn.CrossEntropyLoss().to(DEVICE)

    # 初始化训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_f1': [],
        'val_precision': [],
        'val_recall': []
    }
    
    # 记录训练开始时间
    start_time = time.time()

    print("开始训练...")
    best_val_accuracy = 0.0
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", leave=True, mininterval=5.0, maxinterval=10.0)

        for batch in progress_bar:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            token_type_ids = batch['token_type_ids'].to(DEVICE)  # 使用token_type_ids
            labels = batch['labels'].to(DEVICE)

            model.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            loss = loss_fn(logits, labels)

            total_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            progress_bar.set_postfix({'Training Loss': '{:.3f}'.format(loss.item())})

        avg_train_loss = total_loss / len(train_loader)
        print(f"\nEpoch {epoch + 1} 平均训练损失: {avg_train_loss:.4f}")

        model.eval()
        val_preds = []
        val_labels = []
        val_loss = 0
        val_progress_bar = tqdm(val_loader, desc="验证中", leave=False)

        with torch.no_grad():
            for batch in val_progress_bar:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                token_type_ids = batch['token_type_ids'].to(DEVICE)  # 使用token_type_ids
                labels = batch['labels'].to(DEVICE)

                logits = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
                loss = loss_fn(logits, labels)
                val_loss += loss.item()

                preds = torch.argmax(logits, dim=1).flatten()
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_metrics = compute_metrics(val_preds, val_labels)

        print(f"验证损失: {avg_val_loss:.4f}")
        print(f"验证准确率: {val_metrics['accuracy']:.4f}")
        print(f"验证F1分数: {val_metrics['f1']:.4f}")

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_precision'].append(val_metrics['precision'])
        history['val_recall'].append(val_metrics['recall'])

        if val_metrics['accuracy'] > best_val_accuracy:
            print(f"验证准确率提升 ({best_val_accuracy:.4f} --> {val_metrics['accuracy']:.4f}). 保存模型...")
            best_val_accuracy = val_metrics['accuracy']
            if not os.path.exists(OUTPUT_DIR):
                os.makedirs(OUTPUT_DIR)
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_model.pt'))
            tokenizer.save_pretrained(OUTPUT_DIR)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"验证准确率未提升 {epochs_no_improve} 个epoch. 最佳准确率: {best_val_accuracy:.4f}")
            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"\n早停触发，在第 {epoch + 1} 个epoch后停止训练.")
                break

    print(f"训练完成. 最佳模型已保存到 {OUTPUT_DIR}，验证准确率: {best_val_accuracy:.4f}")
    print(f"训练耗时: {(time.time() - start_time) / 60:.2f} 分钟")

    # 保存训练历史记录
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(log_dir, 'train_history.csv'), index=False)

    # 加载最佳模型进行最终评估
    print("加载最佳模型进行最终评估...")
    best_model = BertLSTMClassifier(
        bert_model_path=MODEL_PATH,
        lstm_hidden_dim=LSTM_HIDDEN_DIM,
        num_labels=num_labels,
        lstm_layers=LSTM_LAYERS,
        dropout=DROPOUT
    )
    best_model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_model.pt')))
    best_model.to(DEVICE)
    best_model.eval()
    
    # 在验证集上进行预测
    final_val_preds = []
    final_val_labels = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="最终评估中"):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            token_type_ids = batch['token_type_ids'].to(DEVICE)  # 使用token_type_ids
            labels = batch['labels'].to(DEVICE)
            
            logits = best_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            preds = torch.argmax(logits, dim=1).flatten()
            
            final_val_preds.extend(preds.cpu().numpy())
            final_val_labels.extend(labels.cpu().numpy())
    
    # 绘制训练历史记录图表
    plot_training_history(history, log_dir)

    # 绘制混淆矩阵
    plot_confusion_matrix(final_val_labels, final_val_preds, label_names, log_dir)

    # 生成分类报告并可视化
    generate_classification_report_plot(final_val_labels, final_val_preds, label_names, log_dir)
    
    # 打印最终评估结果
    final_metrics = compute_metrics(final_val_preds, final_val_labels)
    print("\n最终评估结果:")
    print(f"准确率: {final_metrics['accuracy']:.4f}")
    print(f"F1分数: {final_metrics['f1']:.4f}")
    print(f"精确率: {final_metrics['precision']:.4f}")
    print(f"召回率: {final_metrics['recall']:.4f}")

if __name__ == "__main__":
    train_model()
