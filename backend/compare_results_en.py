import json
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns

# Set English font
plt.rcParams['font.sans-serif'] = ['Arial']  # Use Arial font
plt.rcParams['axes.unicode_minus'] = False  # Fix minus sign display issue

# Load evaluation results
eval_results_path = 'fusionModels/evaluation_results.json'

# Create directory for comparison results
results_dir = 'comparison_results_en'
os.makedirs(results_dir, exist_ok=True)

# Read results file
with open(eval_results_path, 'r', encoding='utf-8') as f:
    results_with_aug = json.load(f)

# Manually add results without text augmentation
results_no_aug = {
    "accuracy": 0.6800,
    "precision": 0.4624,
    "recall": 0.6800,
    "f1": 0.5505
}

# Create comparison data
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
no_aug_values = [results_no_aug['accuracy'], results_no_aug['precision'], 
                results_no_aug['recall'], results_no_aug['f1']]
with_aug_values = [results_with_aug['accuracy'], results_with_aug['precision'], 
                 results_with_aug['recall'], results_with_aug['f1']]

# Create DataFrame for plotting
df = pd.DataFrame({
    'Metric': metrics * 2,
    'Value': no_aug_values + with_aug_values,
    'Model': ['Without Text Augmentation'] * 4 + ['With Text Augmentation'] * 4
})

# Plot comparison bar chart
plt.figure(figsize=(12, 8))
sns.set_style("whitegrid")
ax = sns.barplot(x='Metric', y='Value', hue='Model', data=df, palette='viridis')

# Add value labels
for i, p in enumerate(ax.patches):
    height = p.get_height()
    ax.text(p.get_x() + p.get_width()/2., height + 0.01,
            f'{height:.4f}', ha="center", fontsize=10)

# Set chart title and labels
plt.title('Model Performance Comparison: With vs. Without Text Augmentation', fontsize=16)
plt.xlabel('Evaluation Metrics', fontsize=14)
plt.ylabel('Score', fontsize=14)
plt.ylim(0, 1.0)
plt.legend(title='Model Type', fontsize=12)

# Save chart
plt.tight_layout()
plt.savefig(f'{results_dir}/performance_comparison.png', dpi=300)

# Print comparison results
print("\nPerformance Comparison:")
print("="*50)
print(f"{metrics[0]:<10} {no_aug_values[0]:<15.4f} {with_aug_values[0]:<15.4f} {no_aug_values[0]-with_aug_values[0]:<10.4f}")
print("-"*50)
for i, metric in enumerate(metrics):
    if i == 0:  # Skip the first one as we already printed it
        continue
    diff = no_aug_values[i] - with_aug_values[i]
    print(f"{metric:<10} {no_aug_values[i]:<15.4f} {with_aug_values[i]:<15.4f} {diff:<10.4f}")
print("="*50)

# Create percentage change table
print("\nPerformance Change Percentage:")
print("="*50)
print(f"{metrics[0]:<10} {abs((with_aug_values[0]-no_aug_values[0])/no_aug_values[0]*100):<10.2f}% ({'Increase' if with_aug_values[0] > no_aug_values[0] else 'Decrease'})")
print("-"*50)
for i, metric in enumerate(metrics):
    if i == 0:  # Skip the first one as we already printed it
        continue
    change = (with_aug_values[i] - no_aug_values[i]) / no_aug_values[i] * 100
    direction = "Increase" if change > 0 else "Decrease"
    print(f"{metric:<10} {abs(change):<10.2f}% ({direction})")
print("="*50)

print(f"\nResults chart saved to: {results_dir}/performance_comparison.png")

# Create confusion matrix visualization (if available)
if 'confusion_matrix' in results_with_aug:
    cm_with_aug = np.array(results_with_aug['confusion_matrix'])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_with_aug, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicted 0', 'Predicted 1'], 
                yticklabels=['Actual 0', 'Actual 1'])
    plt.title('Confusion Matrix with Text Augmentation')
    plt.tight_layout()
    plt.savefig(f'{results_dir}/confusion_matrix_with_aug.png', dpi=300)
    print(f"Confusion matrix chart saved to: {results_dir}/confusion_matrix_with_aug.png")
