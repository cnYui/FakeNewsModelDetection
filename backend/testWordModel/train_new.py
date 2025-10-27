import pandas as pd
import numpy as np
import matplotlib
# 使用Agg后端，适用于无头服务器环境
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import os
import time
import pickle
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# PyTorch相关导入
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.utils.rnn import pad_sequence

# 检查是否有可用的GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 创建日志目录
timestamp = time.strftime("%Y%m%d_%H%M%S")
log_dir = f"logs_{timestamp}"
os.makedirs(log_dir, exist_ok=True)
print(f"日志将保存在: {log_dir}")

# 设置随机种子，确保结果可复现
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# 超参数设置
MAX_VOCAB_SIZE = 20000
MAX_SEQ_LENGTH = 300
EMBEDDING_DIM = 256
HIDDEN_DIM = 256
LSTM_LAYERS = 2
DROPOUT = 0.4
LEARNING_RATE = 0.001
BATCH_SIZE = 128
EPOCHS = 20
PATIENCE = 5

# 自定义数据集类
class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer=None):
        # 将pandas Series转换为列表，避免索引问题
        self.texts = texts.reset_index(drop=True).tolist()
        self.labels = labels.reset_index(drop=True).tolist()
        self.tokenizer = tokenizer
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        # 如果有tokenizer，使用它进行编码
        if self.tokenizer:
            tokens = self.tokenizer.encode(text)
            return {'tokens': torch.tensor(tokens, dtype=torch.long), 
                    'label': torch.tensor(label, dtype=torch.float)}
        else:
            return {'text': text, 'label': label}

# 简单的Tokenizer类
class SimpleTokenizer:
    def __init__(self, max_vocab_size=10000):
        self.max_vocab_size = max_vocab_size
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.word_counts = {}
        self.vocab_size = 2  # 初始词汇量（PAD和UNK）
    
    def fit(self, texts):
        # 统计词频
        for text in texts:
            for word in text.lower().split():
                if word not in self.word_counts:
                    self.word_counts[word] = 0
                self.word_counts[word] += 1
        
        # 按词频排序并选择前max_vocab_size个词
        sorted_words = sorted(self.word_counts.items(), key=lambda x: x[1], reverse=True)
        for word, _ in sorted_words[:self.max_vocab_size - 2]:  # 减去PAD和UNK
            self.word2idx[word] = self.vocab_size
            self.idx2word[self.vocab_size] = word
            self.vocab_size += 1
        
        print(f"词汇表大小: {self.vocab_size}")
    
    def encode(self, text):
        # 将文本转换为索引序列
        tokens = []
        for word in text.lower().split():
            if word in self.word2idx:
                tokens.append(self.word2idx[word])
            else:
                tokens.append(self.word2idx['<UNK>'])
        
        # 截断或填充到固定长度
        if len(tokens) > MAX_SEQ_LENGTH:
            tokens = tokens[:MAX_SEQ_LENGTH]
        else:
            tokens = tokens + [self.word2idx['<PAD>']] * (MAX_SEQ_LENGTH - len(tokens))
        
        return tokens
    
    def decode(self, indices):
        # 将索引序列转换回文本
        return ' '.join([self.idx2word.get(idx, '<UNK>') for idx in indices if idx != self.word2idx['<PAD>']])

# 定义注意力机制
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False)
        )
    
    def forward(self, lstm_output):
        # lstm_output: [batch_size, seq_len, hidden_dim]
        attention_weights = F.softmax(self.attention(lstm_output).squeeze(-1), dim=1)
        # attention_weights: [batch_size, seq_len]
        
        # 计算上下文向量
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_output).squeeze(1)
        # context: [batch_size, hidden_dim]
        
        return context, attention_weights

# 定义LSTM+Attention模型
class LSTMAttentionModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super(LSTMAttentionModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, 
                           batch_first=True, bidirectional=True, dropout=dropout)
        self.attention = Attention(hidden_dim * 2)  # 双向LSTM，隐藏层维度翻倍
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)
    
    def forward(self, x):
        # x: [batch_size, seq_len]
        embedded = self.embedding(x)
        # embedded: [batch_size, seq_len, embedding_dim]
        
        lstm_output, (hidden, cell) = self.lstm(embedded)
        # lstm_output: [batch_size, seq_len, hidden_dim*2]
        
        context, attention_weights = self.attention(lstm_output)
        # context: [batch_size, hidden_dim*2]
        
        output = self.dropout(context)
        output = self.fc(output)
        # output: [batch_size, 1]
        
        return torch.sigmoid(output), attention_weights

# 定义训练函数
def train_epoch(model, data_loader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0
    epoch_acc = 0
    
    for batch in data_loader:
        # 获取数据
        tokens = batch['tokens'].to(device)
        labels = batch['label'].to(device)
        
        # 前向传播
        optimizer.zero_grad()
        predictions, _ = model(tokens)
        predictions = predictions.squeeze(1)
        
        # 计算损失
        loss = criterion(predictions, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        predicted_labels = (predictions > 0.5).float()
        correct = (predicted_labels == labels).float().sum()
        accuracy = correct / len(labels)
        
        epoch_loss += loss.item()
        epoch_acc += accuracy.item()
    
    return epoch_loss / len(data_loader), epoch_acc / len(data_loader)

# 定义评估函数
def evaluate(model, data_loader, criterion, device):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0
    
    with torch.no_grad():
        for batch in data_loader:
            # 获取数据
            tokens = batch['tokens'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            predictions, _ = model(tokens)
            predictions = predictions.squeeze(1)
            
            # 计算损失
            loss = criterion(predictions, labels)
            
            # 计算准确率
            predicted_labels = (predictions > 0.5).float()
            correct = (predicted_labels == labels).float().sum()
            accuracy = correct / len(labels)
            
            epoch_loss += loss.item()
            epoch_acc += accuracy.item()
    
    return epoch_loss / len(data_loader), epoch_acc / len(data_loader)

# 读取数据
print("读取数据...")
df = pd.read_csv('/root/models/fakenewsData/train.csv')

# 检查是否有缺失值
print(df.isnull().sum())

# 填充或删除缺失值
df['text'] = df['text'].fillna('')
df['label'] = df['label'].fillna(0)

# 确保所有文本数据是字符串类型
df['text'] = df['text'].astype(str)

# 分割数据集
X = df['text']
y = df['label']

# 将数据集分为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)

print(f"训练集大小: {len(X_train)}")
print(f"测试集大小: {len(X_test)}")

# 创建并训练tokenizer
print("创建并训练tokenizer...")
tokenizer = SimpleTokenizer(max_vocab_size=MAX_VOCAB_SIZE)
tokenizer.fit(X_train)

# 创建数据集
train_dataset = NewsDataset(X_train, y_train, tokenizer)
test_dataset = NewsDataset(X_test, y_test, tokenizer)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# 计算类别权重（解决数据不平衡）
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights = torch.FloatTensor(class_weights).to(device)
print(f"类别权重: {class_weights}")

# 创建模型
model = LSTMAttentionModel(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=LSTM_LAYERS,
    dropout=DROPOUT
)
model = model.to(device)

# 打印模型结构
print(model)

# 定义损失函数和优化器
criterion = nn.BCELoss()
optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

# 训练模型
best_valid_loss = float('inf')
best_epoch = 0
train_losses = []
train_accs = []
valid_losses = []
valid_accs = []
patience_counter = 0

print("开始训练...")
start_time = time.time()

for epoch in range(EPOCHS):
    print(f"Epoch {epoch+1}/{EPOCHS}")
    
    # 训练
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    
    # 验证
    valid_loss, valid_acc = evaluate(model, test_loader, criterion, device)
    valid_losses.append(valid_loss)
    valid_accs.append(valid_acc)
    
    # 更新学习率
    scheduler.step(valid_loss)
    
    # 打印结果
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"Valid Loss: {valid_loss:.4f} | Valid Acc: {valid_acc*100:.2f}%")
    
    # 保存最佳模型
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        best_epoch = epoch
        patience_counter = 0
        
        # 保存模型
        torch.save(model.state_dict(), os.path.join(log_dir, 'best_model.pt'))
        print(f"保存最佳模型，验证损失: {best_valid_loss:.4f}")
    else:
        patience_counter += 1
        print(f"验证损失未改善，耐心计数: {patience_counter}/{PATIENCE}")
    
    # 早停
    if patience_counter >= PATIENCE:
        print(f"早停触发，停止训练")
        break

end_time = time.time()
training_time = end_time - start_time
print(f"训练完成！总训练时间: {training_time:.2f} 秒")
print(f"最佳模型在第 {best_epoch+1} 轮，验证损失: {best_valid_loss:.4f}")

# 保存训练历史
history = {
    'train_loss': train_losses,
    'train_acc': train_accs,
    'val_loss': valid_losses,
    'val_acc': valid_accs
}

# 保存为CSV
history_df = pd.DataFrame(history)
history_df.to_csv(os.path.join(log_dir, 'train_history.csv'), index=False)

# 保存tokenizer
with open(os.path.join(log_dir, 'tokenizer.pkl'), 'wb') as f:
    pickle.dump(tokenizer, f)

# 绘制训练历史
plt.figure(figsize=(12, 5))

# 绘制损失
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='训练损失')
plt.plot(valid_losses, label='验证损失')
plt.title('训练和验证损失')
plt.xlabel('轮次')
plt.ylabel('损失')
plt.legend()

# 绘制准确率
plt.subplot(1, 2, 2)
plt.plot(train_accs, label='训练准确率')
plt.plot(valid_accs, label='验证准确率')
plt.title('训练和验证准确率')
plt.xlabel('轮次')
plt.ylabel('准确率')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(log_dir, 'training_history.png'))
plt.show()

# 加载最佳模型进行最终评估
model.load_state_dict(torch.load(os.path.join(log_dir, 'best_model.pt')))
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
print(f"最终测试损失: {test_loss:.4f} | 测试准确率: {test_acc*100:.2f}%")

# 定义预测函数
def predict(text, model, tokenizer, device):
    model.eval()
    tokens = tokenizer.encode(text)
    tokens = torch.tensor([tokens]).to(device)
    
    with torch.no_grad():
        prediction, attention_weights = model(tokens)
        prediction = prediction.squeeze().item()
    
    # 返回预测结果和置信度
    label = 1 if prediction > 0.5 else 0
    confidence = prediction if label == 1 else 1 - prediction
    
    return label, confidence, attention_weights.squeeze().cpu().numpy()

# 测试预测函数
test_text = "这是一条测试新闻，用于验证模型的预测功能。"
label, confidence, attention_weights = predict(test_text, model, tokenizer, device)
print(f"\n测试文本: {test_text}")
print(f"预测标签: {'虚假新闻' if label == 1 else '真实新闻'}")
print(f"置信度: {confidence*100:.2f}%")

# 保存完整模型（包括结构和权重）
torch.save(model, os.path.join(log_dir, 'full_model.pt'))
print(f"完整模型已保存到: {os.path.join(log_dir, 'full_model.pt')}")

print("\n训练和评估完成!")
