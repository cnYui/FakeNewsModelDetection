#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Redraw Ablation Study Results Chart (Accuracy Only)
This script redraws the ablation study results chart with only accuracy and y-axis starting from 0.95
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

def plot_accuracy_chart(results, output_path):
    """
    Plot accuracy chart with y-axis starting from 0.95
    
    Args:
        results: Result dictionary
        output_path: Save path for the chart
    """
    # Extract data
    model_names = []
    accuracy_values = []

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
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Set bar chart
    x = np.arange(len(model_names))
    bars = plt.bar(x, accuracy_values, width=0.6, color=sns.color_palette("muted", len(model_names)))
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=12)
    
    # Set chart properties
    plt.xlabel('Model Configuration', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.title('Ablation Study Results', fontsize=16)
    plt.xticks(x, model_names, rotation=15, fontsize=12)
    
    # Set y-axis to start from 0.95 as requested
    plt.ylim(0.95, 1.0)
    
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
    output_file = "/root/Github/models/fusionModelsnew/ablation_results/ablation_study_results(new)_accuracy_only.png"
    
    # Load results
    results = load_ablation_results(input_file)
    
    # Plot chart
    if results:
        plot_accuracy_chart(results, output_file)
    else:
        print("Failed to load ablation study results.")

if __name__ == "__main__":
    main()
