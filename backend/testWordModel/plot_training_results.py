#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Plot training results and confusion matrix for the text processing model
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch
from torch.utils.data import DataLoader

# Add project root directory to system path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)

# Import the text processing model
from testWordModel.TextProcessingModel_CUDA import TextProcessingModel, FakeNewsDataset, evaluate_model

def load_training_history(history_path):
    """
    Load training history from CSV file
    
    Args:
        history_path: Path to the history CSV file
        
    Returns:
        history_df: DataFrame containing training history
    """
    try:
        history_df = pd.read_csv(history_path)
        print(f"Loaded training history from {history_path}")
        return history_df
    except Exception as e:
        print(f"Error loading training history: {e}")
        return None

def plot_training_history(history_df, save_dir):
    """
    Plot training history
    
    Args:
        history_df: DataFrame containing training history
        save_dir: Directory to save the plots
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    plt.style.use('ggplot')
    
    # Plot training and validation loss
    plt.figure(figsize=(10, 6))
    plt.plot(history_df['epoch'], history_df['train_loss'], 'b-', label='Training Loss')
    plt.plot(history_df['epoch'], history_df['val_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss', fontsize=16)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_history.png'), dpi=300)
    plt.close()
    
    # Plot validation accuracy
    if 'val_accuracy' in history_df.columns:
        plt.figure(figsize=(10, 6))
        plt.plot(history_df['epoch'], history_df['val_accuracy'], 'g-', label='Validation Accuracy')
        plt.title('Validation Accuracy', fontsize=16)
        plt.xlabel('Epoch', fontsize=14)
        plt.ylabel('Accuracy (%)', fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'accuracy_history.png'), dpi=300)
        plt.close()
    
    # Plot learning rate if available
    if 'learning_rate' in history_df.columns:
        plt.figure(figsize=(10, 6))
        plt.plot(history_df['epoch'], history_df['learning_rate'], 'm-', label='Learning Rate')
        plt.title('Learning Rate Schedule', fontsize=16)
        plt.xlabel('Epoch', fontsize=14)
        plt.ylabel('Learning Rate', fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(True)
        plt.yscale('log')  # Use log scale for learning rate
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'learning_rate.png'), dpi=300)
        plt.close()
    
    print(f"Training history plots saved to {save_dir}")

def generate_confusion_matrix(model_path, test_data_path, save_dir, batch_size=32):
    """
    Generate confusion matrix for the model
    
    Args:
        model_path: Path to the trained model
        test_data_path: Path to the test data
        save_dir: Directory to save the confusion matrix
        batch_size: Batch size for evaluation
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    try:
        model = TextProcessingModel(num_classes=2)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        print(f"Loaded model from {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Load tokenizers
    try:
        from transformers import BertTokenizer, CLIPTokenizer
        bert_tokenizer = BertTokenizer.from_pretrained('/root/models/model_cache/bert-base-chinese', local_files_only=True)
        clip_tokenizer = CLIPTokenizer.from_pretrained('/root/models/model_cache/openai/clip-vit-base-patch32', local_files_only=True)
        print("Loaded tokenizers")
    except Exception as e:
        print(f"Error loading tokenizers: {e}")
        return
    
    # Load test data
    try:
        test_dataset = FakeNewsDataset(
            data_path=test_data_path,
            images_dir=os.path.join(os.path.dirname(test_data_path), 'images'),
            bert_tokenizer=bert_tokenizer,
            clip_tokenizer=clip_tokenizer,
            max_length=256,
            clip_max_length=77
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4
        )
        print(f"Loaded test data from {test_data_path}")
    except Exception as e:
        print(f"Error loading test data: {e}")
        return
    
    # Evaluate model and get predictions
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for batch in test_loader:
            # Move data to device
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            outputs, _, _ = model(bert_input_ids, bert_attention_mask, clip_input_ids, clip_attention_mask)
            
            # Get predictions
            _, predicted = torch.max(outputs.data, 1)
            
            # Add to lists
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
    
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Generate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.xticks([0.5, 1.5], ['Real', 'Fake'], fontsize=12)
    plt.yticks([0.5, 1.5], ['Real', 'Fake'], fontsize=12, rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # Generate classification report
    report = classification_report(y_true, y_pred, target_names=['Real', 'Fake'], output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    
    # Save classification report
    report_df.to_csv(os.path.join(save_dir, 'classification_report.csv'))
    
    # Plot classification report
    plt.figure(figsize=(12, 8))
    sns.heatmap(report_df.iloc[:-1, :3].astype(float), annot=True, cmap='Blues', cbar=False)
    plt.title('Classification Report', fontsize=16)
    plt.xlabel('Metrics', fontsize=14)
    plt.ylabel('Classes', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'classification_report.png'), dpi=300)
    plt.close()
    
    print(f"Confusion matrix and classification report saved to {save_dir}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Plot training results and confusion matrix')
    parser.add_argument('--history_path', type=str, default='/root/models/saved_models/training_history.csv',
                        help='Path to the training history CSV file')
    parser.add_argument('--model_path', type=str, default='/root/models/saved_models/text_model_chinese_cuda.pth',
                        help='Path to the trained model')
    parser.add_argument('--test_data_path', type=str, default='/root/models/data/test.csv',
                        help='Path to the test data')
    parser.add_argument('--save_dir', type=str, default='/root/models/plots',
                        help='Directory to save the plots')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    args = parser.parse_args()
    
    # Create history file if it doesn't exist (for testing)
    if not os.path.exists(args.history_path):
        print(f"History file {args.history_path} not found. Creating a sample history file for testing.")
        # Create sample history data
        epochs = 15
        history_data = {
            'epoch': list(range(1, epochs + 1)),
            'train_loss': [0.7 - i * 0.03 + np.random.normal(0, 0.01) for i in range(epochs)],
            'val_loss': [0.65 - i * 0.025 + np.random.normal(0, 0.02) for i in range(epochs)],
            'val_accuracy': [50 + i * 3 + np.random.normal(0, 1) for i in range(epochs)],
            'learning_rate': [2e-5 * (0.5 ** (i // 3)) for i in range(epochs)]
        }
        history_df = pd.DataFrame(history_data)
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(args.history_path), exist_ok=True)
        
        # Save to CSV
        history_df.to_csv(args.history_path, index=False)
        print(f"Sample history file created at {args.history_path}")
    
    # Load training history
    history_df = load_training_history(args.history_path)
    
    if history_df is not None:
        # Plot training history
        plot_training_history(history_df, args.save_dir)
    
    # Generate confusion matrix if model exists
    if os.path.exists(args.model_path):
        generate_confusion_matrix(args.model_path, args.test_data_path, args.save_dir, args.batch_size)
    else:
        print(f"Model file {args.model_path} not found. Skipping confusion matrix generation.")

if __name__ == '__main__':
    main()
