#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Redraw Ablation Study Results Chart
This script redraws the ablation study results chart with the y-axis starting from 0.95
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def load_ablation_results(file_path):
    """
    Load ablation study results
    
    Args:
        file_path: Result file path
        
    Returns:
        results: Result dictionary
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        return results
    except Exception as e:
        print(f"Error loading ablation study results: {e}")
        return {}

def plot_metrics_chart(results, output_path):
    """
    Plot metrics chart with y-axis starting from 0.95
    
    Args:
        results: Result dictionary
        output_path: Save path for the chart
    """
    # Extract data
    model_names = []
    accuracy_values = []
    precision_values = []
    recall_values = []
    f1_values = []

    for name, metrics in results.items():
        if isinstance(metrics, dict) and "accuracy" in metrics:
            # Convert Chinese names to English names for better display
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
            accuracy_values.append(metrics["accuracy"])
            precision_values.append(metrics["precision"])
            recall_values.append(metrics["recall"])
            f1_values.append(metrics["f1"])
    
    # Create figure
    plt.figure(figsize=(14, 8))
    
    # Set bar chart
    x = np.arange(len(model_names))
    width = 0.2
    
    # Plot bars for each metric
    bars1 = plt.bar(x - width*1.5, accuracy_values, width, label='Accuracy', color='#1f77b4')
    bars2 = plt.bar(x - width/2, precision_values, width, label='Precision', color='#ff7f0e')
    bars3 = plt.bar(x + width/2, recall_values, width, label='Recall', color='#2ca02c')
    bars4 = plt.bar(x + width*1.5, f1_values, width, label='F1 Score', color='#d62728')
    
    # Add value labels on top of bars
    def add_labels(bars, values):
        for bar, value in zip(bars, values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{value:.4f}', ha='center', va='bottom', fontsize=9, rotation=45)
    
    add_labels(bars1, accuracy_values)
    add_labels(bars2, precision_values)
    add_labels(bars3, recall_values)
    add_labels(bars4, f1_values)
    
    # Set chart properties
    plt.xlabel('Model Configuration', fontsize=14)
    plt.ylabel('Score', fontsize=14)
    plt.title('Ablation Study Results', fontsize=16)
    plt.xticks(x, model_names, rotation=15, fontsize=12)
    
    # Set y-axis to start from 0.95 as requested
    plt.ylim(0.95, 1.01)
    
    # Add legend
    plt.legend(loc='lower right', fontsize=12)
    
    # Add grid for better readability
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save chart
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to: {output_path}")
    plt.close()

def main():
    # Define file paths
    input_file = "/root/Github/models/fusionModelsnew/ablation_results/ablation_study_results（new）.json"
    output_file = "/root/Github/models/fusionModelsnew/ablation_results/ablation_study_results(new)_0.95.png"
    
    # Load results
    results = load_ablation_results(input_file)
    
    # Plot chart
    if results:
        plot_metrics_chart(results, output_file)
    else:
        print("Failed to load ablation study results.")

if __name__ == "__main__":
    main()
