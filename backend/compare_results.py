import json
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns

# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题

# 加载评估结果
eval_results_path = 'fusionModels/evaluation_results.json'

# 创建比较结果的目录
results_dir = 'comparison_results'
os.makedirs(results_dir, exist_ok=True)

# 读取结果文件
with open(eval_results_path, 'r', encoding='utf-8') as f:
    results_with_aug = json.load(f)

# 手动添加不使用文本增强的结果
results_no_aug = {
    "accuracy": 0.6800,
    "precision": 0.4624,
    "recall": 0.6800,
    "f1": 0.5505
}

# 创建对比数据
metrics = ['准确率', '精确率', '召回率', 'F1值']
no_aug_values = [results_no_aug['accuracy'], results_no_aug['precision'], 
                results_no_aug['recall'], results_no_aug['f1']]
with_aug_values = [results_with_aug['accuracy'], results_with_aug['precision'], 
                 results_with_aug['recall'], results_with_aug['f1']]

# 创建DataFrame用于绘图
df = pd.DataFrame({
    '指标': metrics * 2,
    '值': no_aug_values + with_aug_values,
    '模型': ['无文本增强'] * 4 + ['有文本增强'] * 4
})

# 绘制对比柱状图
plt.figure(figsize=(12, 8))
sns.set_style("whitegrid")
ax = sns.barplot(x='指标', y='值', hue='模型', data=df, palette='viridis')

# 添加数值标签
for i, p in enumerate(ax.patches):
    height = p.get_height()
    ax.text(p.get_x() + p.get_width()/2., height + 0.01,
            f'{height:.4f}', ha="center", fontsize=10)

# 设置图表标题和标签
plt.title('有无文本增强的模型性能对比', fontsize=16)
plt.xlabel('评估指标', fontsize=14)
plt.ylabel('得分', fontsize=14)
plt.ylim(0, 1.0)
plt.legend(title='模型类型', fontsize=12)

# 保存图表
plt.tight_layout()
plt.savefig(f'{results_dir}/performance_comparison.png', dpi=300)

# 打印结果对比
print("\n性能对比:")
print("="*50)
print(f"{'指标':<10} {'无文本增强':<15} {'有文本增强':<15} {'差异':<10}")
print("-"*50)
for i, metric in enumerate(metrics):
    diff = no_aug_values[i] - with_aug_values[i]
    print(f"{metric:<10} {no_aug_values[i]:<15.4f} {with_aug_values[i]:<15.4f} {diff:<10.4f}")
print("="*50)

# 创建提升/下降百分比表格
print("\n性能变化百分比:")
print("="*50)
print(f"{'指标':<10} {'变化百分比':<15}")
print("-"*50)
for i, metric in enumerate(metrics):
    change = (with_aug_values[i] - no_aug_values[i]) / no_aug_values[i] * 100
    direction = "提升" if change > 0 else "下降"
    print(f"{metric:<10} {abs(change):<10.2f}% ({direction})")
print("="*50)

print(f"\n结果图表已保存至: {results_dir}/performance_comparison.png")

# 创建混淆矩阵可视化（如果有）
if 'confusion_matrix' in results_with_aug:
    cm_with_aug = np.array(results_with_aug['confusion_matrix'])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_with_aug, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['预测为0', '预测为1'], 
                yticklabels=['实际为0', '实际为1'])
    plt.title('有文本增强的混淆矩阵')
    plt.tight_layout()
    plt.savefig(f'{results_dir}/confusion_matrix_with_aug.png', dpi=300)
    print(f"混淆矩阵图表已保存至: {results_dir}/confusion_matrix_with_aug.png")
