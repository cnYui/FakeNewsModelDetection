#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Ablation study script for the multi-modal fusion model.
This script runs multiple experiments by removing different components
of the model to analyze their impact on performance.
"""

import os
import json
import argparse
import subprocess
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

# Set up command-line arguments
parser = argparse.ArgumentParser(description='Run ablation studies for the fusion model')
parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
parser.add_argument('--num_epochs', type=int, default=5, help='Number of epochs for training')
parser.add_argument('--base_results_dir', type=str, default='ablation_results', 
                    help='Base directory to save all ablation results')
parser.add_argument('--skip_existing', action='store_true', 
                    help='Skip experiments that already have result directories')
args = parser.parse_args()

# Create base results directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
base_dir = f"{args.base_results_dir}_{timestamp}"
os.makedirs(base_dir, exist_ok=True)

# Define ablation configurations
ablation_configs = [
    {
        'name': 'baseline',
        'description': 'Full model with all features',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method fgm',
        'result_dir': os.path.join(base_dir, '01_baseline')
    },
    {
        'name': 'no_adversarial',
        'description': 'Without adversarial training',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method none',
        'result_dir': os.path.join(base_dir, '02_no_adversarial')
    },
    {
        'name': 'no_text_augmentation',
        'description': 'Without text augmentation',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method fgm --disable_text_aug',
        'result_dir': os.path.join(base_dir, '03_no_text_augmentation')
    },
    {
        'name': 'no_image_augmentation',
        'description': 'Without image augmentation',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method fgm --disable_image_aug',
        'result_dir': os.path.join(base_dir, '04_no_image_augmentation')
    },
    {
        'name': 'text_only',
        'description': 'Using only text features',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method fgm --text_only',
        'result_dir': os.path.join(base_dir, '05_text_only')
    },
    {
        'name': 'image_only',
        'description': 'Using only image features',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method fgm --image_only',
        'result_dir': os.path.join(base_dir, '06_image_only')
    },
    {
        'name': 'no_fusion',
        'description': 'Without fusion module (simple concatenation)',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method fgm --no_fusion',
        'result_dir': os.path.join(base_dir, '07_no_fusion')
    },
    {
        'name': 'no_mixup_cutmix',
        'description': 'Without Mixup and CutMix',
        'cmd_args': f'--batch_size {args.batch_size} --num_epochs {args.num_epochs} --adv_method fgm --disable_mixup_cutmix',
        'result_dir': os.path.join(base_dir, '08_no_mixup_cutmix')
    }
]

# Create a DataFrame to store results
results_df = pd.DataFrame(columns=[
    'Experiment', 'Description', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'Test Loss'
])

# Run each ablation experiment
for config in ablation_configs:
    print(f"\n{'='*80}")
    print(f"Running experiment: {config['name']} - {config['description']}")
    print(f"{'='*80}")
    
    # Create result directory
    os.makedirs(config['result_dir'], exist_ok=True)
    
    # Skip if results already exist and skip_existing is True
    metrics_file = os.path.join(config['result_dir'], 'metrics.json')
    if args.skip_existing and os.path.exists(metrics_file):
        print(f"Results already exist for {config['name']}. Skipping...")
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
    else:
        # Run the experiment
        cmd = f"python run_enhanced_training.py {config['cmd_args']} --result_dir {config['result_dir']}"
        print(f"Running command: {cmd}")
        
        try:
            subprocess.run(cmd, shell=True, check=True)
            
            # Check if metrics.json was created
            if not os.path.exists(metrics_file):
                print(f"Warning: metrics.json not found for {config['name']}!")
                continue
                
            # Load metrics
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
                
        except subprocess.CalledProcessError as e:
            print(f"Error running experiment {config['name']}: {e}")
            continue
    
    # Add results to DataFrame
    results_df = results_df.append({
        'Experiment': config['name'],
        'Description': config['description'],
        'Accuracy': metrics.get('accuracy', float('nan')),
        'Precision': metrics.get('precision', float('nan')),
        'Recall': metrics.get('recall', float('nan')),
        'F1-score': metrics.get('f1', float('nan')),
        'Test Loss': metrics.get('test_loss', float('nan'))
    }, ignore_index=True)
    
    # Save updated results after each experiment
    results_csv = os.path.join(base_dir, 'ablation_results.csv')
    results_df.to_csv(results_csv, index=False)
    print(f"Updated results saved to {results_csv}")

# After all experiments, generate visualizations
print("\nGenerating visualizations...")

# 1. Bar chart of all metrics
plt.figure(figsize=(14, 8))
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-score']
results_subset = results_df[['Experiment'] + metrics_to_plot].melt(
    id_vars=['Experiment'], 
    value_vars=metrics_to_plot,
    var_name='Metric', 
    value_name='Value'
)

sns.barplot(x='Experiment', y='Value', hue='Metric', data=results_subset)
plt.title('Performance Metrics Across Ablation Experiments', fontsize=16)
plt.xlabel('Experiment', fontsize=14)
plt.ylabel('Value', fontsize=14)
plt.xticks(rotation=45, ha='right')
plt.legend(title='Metric')
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'metrics_comparison.png'))

# 2. Heatmap of all metrics
plt.figure(figsize=(12, 8))
heatmap_data = results_df.set_index('Experiment')[metrics_to_plot]
sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt='.3f', linewidths=.5)
plt.title('Performance Metrics Heatmap', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'metrics_heatmap.png'))

# 3. Test Loss comparison
plt.figure(figsize=(10, 6))
sns.barplot(x='Experiment', y='Test Loss', data=results_df, palette='rocket')
plt.title('Test Loss Across Ablation Experiments', fontsize=16)
plt.xlabel('Experiment', fontsize=14)
plt.ylabel('Test Loss', fontsize=14)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'test_loss_comparison.png'))

# 4. Radar chart of metrics
plt.figure(figsize=(10, 8))
# Number of variables
categories = metrics_to_plot
N = len(categories)

# Create angles for each metric
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]  # Close the loop

# Create the plot
ax = plt.subplot(111, polar=True)

# Draw one experiment at a time
for i, row in results_df.iterrows():
    values = row[metrics_to_plot].values.flatten().tolist()
    values += values[:1]  # Close the loop
    
    # Plot values
    ax.plot(angles, values, linewidth=2, linestyle='solid', label=row['Experiment'])
    ax.fill(angles, values, alpha=0.1)

# Fix axis to go in the right order and start at 12 o'clock
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# Draw axis lines for each angle and label
plt.xticks(angles[:-1], categories)

# Draw y-axis labels
ax.set_rlabel_position(0)
plt.yticks([0.7, 0.8, 0.9, 1.0], ["0.7", "0.8", "0.9", "1.0"], color="grey", size=8)
plt.ylim(0.7, 1.0)

# Add legend
plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))

plt.title('Radar Chart of Performance Metrics', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'radar_chart.png'))

# 5. Performance drop chart (relative to baseline)
if len(results_df) > 1:
    plt.figure(figsize=(12, 8))
    
    # Get baseline results
    baseline = results_df[results_df['Experiment'] == 'baseline'].iloc[0]
    
    # Calculate performance drops
    drops_data = []
    for i, row in results_df.iterrows():
        if row['Experiment'] == 'baseline':
            continue
            
        for metric in metrics_to_plot:
            # Calculate percentage drop
            baseline_value = baseline[metric]
            current_value = row[metric]
            drop_pct = ((baseline_value - current_value) / baseline_value) * 100
            
            drops_data.append({
                'Experiment': row['Experiment'],
                'Metric': metric,
                'Drop (%)': drop_pct
            })
    
    drops_df = pd.DataFrame(drops_data)
    
    # Plot
    sns.barplot(x='Experiment', y='Drop (%)', hue='Metric', data=drops_df)
    plt.title('Performance Drop Relative to Baseline (%)', fontsize=16)
    plt.xlabel('Experiment', fontsize=14)
    plt.ylabel('Performance Drop (%)', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Metric')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, 'performance_drop.png'))

# Save a summary text file
with open(os.path.join(base_dir, 'summary.txt'), 'w') as f:
    f.write("Ablation Study Results Summary\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Number of experiments: {len(results_df)}\n\n")
    
    f.write("Performance Metrics:\n")
    f.write(results_df.to_string(index=False))
    
    f.write("\n\nKey Findings:\n")
    
    # Find the experiment with the biggest impact on accuracy
    if len(results_df) > 1:
        non_baseline = results_df[results_df['Experiment'] != 'baseline']
        worst_acc_exp = non_baseline.loc[non_baseline['Accuracy'].idxmin()]
        f.write(f"- Removing '{worst_acc_exp['Description']}' had the largest negative impact on accuracy.\n")
        
        # Find the experiment with the smallest impact
        best_acc_exp = non_baseline.loc[non_baseline['Accuracy'].idxmax()]
        f.write(f"- Removing '{best_acc_exp['Description']}' had the smallest impact on accuracy.\n")

print(f"\nAll ablation experiments completed. Results saved to {base_dir}")
print(f"Generated visualizations: metrics_comparison.png, metrics_heatmap.png, test_loss_comparison.png, radar_chart.png, performance_drop.png")
