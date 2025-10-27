#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Visualize Ablation Study Results
Plot performance comparison of different feature combinations
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import argparse

def load_ablation_results(file_path):
    """
    Load ablation study results
    
    Args:
        file_path: Result file path
        
    Returns:
        results: Result list
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        return results
    except Exception as e:
        print(f"Error loading ablation study results: {e}")
        return []

def plot_bar_chart(results, metric='accuracy', save_path=None):
    """
    Plot bar chart
    
    Args:
        results: Result list
        metric: Metric name
        save_path: Save path
    """
    # Extract data
    feature_combinations = [r['feature_combination'] for r in results]
    metric_values = [r[metric] for r in results]
    
    # Create chart
    plt.figure(figsize=(12, 8))
    bars = plt.bar(feature_combinations, metric_values, color=sns.color_palette("muted", len(results)))
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.4f}', ha='center', va='bottom')
    
    # Set title and labels
    plt.title(f'{metric.capitalize()} Comparison of Different Feature Combinations', fontsize=16)
    plt.xlabel('Feature Combination', fontsize=14)
    plt.ylabel(metric.capitalize(), fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, max(metric_values) * 1.1)  # Set y-axis range
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save chart
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Chart saved to: {save_path}")
    
    plt.close()

def plot_radar_chart(results, metrics=['accuracy', 'precision', 'recall', 'f1'], save_path=None):
    """
    Plot radar chart
    
    Args:
        results: Result list
        metrics: Metric list
        save_path: Save path
    """
    # Create chart
    fig = plt.figure(figsize=(12, 10))
    
    # Calculate angles
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the radar chart
    
    # Create subplot
    ax = plt.subplot(111, polar=True)
    
    # Set radar chart angles and labels
    plt.xticks(angles[:-1], metrics, fontsize=12)
    
    # Plot radar chart for each feature combination
    for i, result in enumerate(results):
        values = [result[metric] for metric in metrics]
        values += values[:1]  # Close the radar chart
        ax.plot(angles, values, linewidth=2, label=result['feature_combination'])
        ax.fill(angles, values, alpha=0.1)
    
    # Add legend
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=10)
    
    # Set title
    plt.title('Performance Metrics Radar Chart of Different Feature Combinations', fontsize=16, y=1.1)
    
    # Save chart
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Radar chart saved to: {save_path}")
    
    plt.close()

def plot_heatmap(results, metrics=['accuracy', 'precision', 'recall', 'f1'], save_path=None):
    """
    Plot heatmap
    
    Args:
        results: Result list
        metrics: Metric list
        save_path: Save path
    """
    # Create dataframe
    data = []
    for result in results:
        row = {metric: result[metric] for metric in metrics}
        row['feature_combination'] = result['feature_combination']
        data.append(row)
    
    df = pd.DataFrame(data)
    df = df.set_index('feature_combination')
    
    # Create heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(df, annot=True, cmap='YlGnBu', fmt='.4f', linewidths=.5)
    
    # Set title and labels
    plt.title('Performance Metrics Heatmap of Different Feature Combinations', fontsize=16)
    plt.ylabel('Feature Combination', fontsize=14)
    plt.xlabel('Evaluation Metric', fontsize=14)
    
    plt.tight_layout()
    
    # Save chart
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to: {save_path}")
    
    plt.close()

def plot_confusion_matrices(results, save_dir=None):
    """
    Plot confusion matrices
    
    Args:
        results: Result list
        save_dir: Save directory
    """
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    for result in results:
        feature_combination = result['feature_combination']
        cm = np.array(result['confusion_matrix'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Real', 'Fake'], 
                    yticklabels=['Real', 'Fake'])
        
        plt.title(f'Confusion Matrix of {feature_combination}', fontsize=14)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        # Save chart
        if save_dir:
            # Convert feature combination name to valid filename
            file_name = feature_combination.replace(' ', '_').lower()
            save_path = os.path.join(save_dir, f'confusion_matrix_{file_name}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix of {feature_combination} saved to: {save_path}")
        
        plt.close()

def plot_feature_importance(results, save_path=None):
    """
    Plot feature importance chart
    
    Args:
        results: Result list
        save_path: Save path
    """
    # Extract single feature results
    single_features = [r for r in results if 'Only' in r['feature_combination']]
    
    # Extract data
    feature_names = [r['feature_combination'].replace(' Only', '') for r in single_features]
    accuracies = [r['accuracy'] for r in single_features]
    f1_scores = [r['f1'] for r in single_features]
    
    # Create chart
    plt.figure(figsize=(10, 6))
    
    x = np.arange(len(feature_names))
    width = 0.35
    
    # Plot bar chart
    plt.bar(x - width/2, accuracies, width, label='Accuracy', color='skyblue')
    plt.bar(x + width/2, f1_scores, width, label='F1 Score', color='lightcoral')
    
    # Add value labels
    for i, v in enumerate(accuracies):
        plt.text(i - width/2, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    
    for i, v in enumerate(f1_scores):
        plt.text(i + width/2, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    
    # Set title and labels
    plt.title('Performance Comparison of Single Features', fontsize=16)
    plt.xlabel('Feature', fontsize=14)
    plt.ylabel('Score', fontsize=14)
    plt.xticks(x, feature_names)
    plt.legend()
    
    plt.ylim(0, max(max(accuracies), max(f1_scores)) * 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save chart
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance chart saved to: {save_path}")
    
    plt.close()

def main():
    """Main function"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Visualize Ablation Study Results")
    parser.add_argument("--results_file", type=str, default="ablation_results/ablation_study_results.json", 
                        help="Ablation study results file path")
    parser.add_argument("--output_dir", type=str, default="ablation_results/plots", 
                        help="Output directory")
    args = parser.parse_args()
    
    # Load ablation study results
    results = load_ablation_results(args.results_file)
    
    if not results:
        print("No valid ablation study results found, exiting program")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Plot bar charts
    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        save_path = os.path.join(args.output_dir, f'bar_chart_{metric}.png')
        plot_bar_chart(results, metric, save_path)
    
    # Plot radar chart
    radar_save_path = os.path.join(args.output_dir, 'radar_chart.png')
    plot_radar_chart(results, save_path=radar_save_path)
    
    # Plot heatmap
    heatmap_save_path = os.path.join(args.output_dir, 'heatmap.png')
    plot_heatmap(results, save_path=heatmap_save_path)
    
    # Plot confusion matrices
    confusion_matrices_dir = os.path.join(args.output_dir, 'confusion_matrices')
    plot_confusion_matrices(results, confusion_matrices_dir)
    
    # Plot feature importance chart
    feature_importance_save_path = os.path.join(args.output_dir, 'feature_importance.png')
    plot_feature_importance(results, feature_importance_save_path)
    
    print(f"All visualization charts saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
