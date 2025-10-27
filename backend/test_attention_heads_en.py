#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Test the impact of increasing attention heads on model performance
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
import logging
import argparse
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torchvision import transforms
from transformers import BertTokenizer, CLIPTokenizer, CLIPProcessor

# Add project root directory to system path
root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root_dir)

# Import models and dataset
from fusionModels.train_fusion_model import MultiModalDataset, setup_mps_device
from testWordModel.TextProcessingModel import TextProcessingModel
from testPictureModel.ImageProcessingModel import ImageProcessingModel
from fusionModels.TransformerFusionModel import create_fusion_model

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Set random seed
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Train model
def train_model(model, train_loader, val_loader, device, num_epochs=5, lr=2e-5, weight_decay=1e-4):
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': []
    }
    
    # Best model state
    best_val_f1 = 0.0
    best_model_state = None
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        # Training phase
        train_progress = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch in train_progress:
            # Move data to device
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            resnet_image = batch['resnet_image'].to(device)
            clip_pixel_values = batch['clip_pixel_values'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, 
                           clip_attention_mask, resnet_image, clip_pixel_values)
            
            # If output is a tuple, take the first element (logits)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # Calculate loss
            loss = criterion(outputs, labels)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Update training loss
            train_loss += loss.item()
            train_progress.set_postfix({'loss': loss.item()})
        
        # Calculate average training loss
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            val_progress = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for batch in val_progress:
                # Move data to device
                bert_input_ids = batch['bert_input_ids'].to(device)
                bert_attention_mask = batch['bert_attention_mask'].to(device)
                clip_input_ids = batch['clip_input_ids'].to(device)
                clip_attention_mask = batch['clip_attention_mask'].to(device)
                resnet_image = batch['resnet_image'].to(device)
                clip_pixel_values = batch['clip_pixel_values'].to(device)
                labels = batch['label'].to(device)
                
                # Forward pass
                outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, 
                               clip_attention_mask, resnet_image, clip_pixel_values)
                
                # If output is a tuple, take the first element (logits)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                # Calculate loss
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # Get predictions
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate average validation loss and metrics
        val_loss /= len(val_loader)
        val_accuracy = accuracy_score(all_labels, all_preds)
        val_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        
        # Update history
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)
        history['val_f1'].append(val_f1)
        
        # Print metrics
        logger.info(f'Epoch {epoch+1}/{num_epochs} - '
                  f'Train Loss: {train_loss:.4f}, '
                  f'Val Loss: {val_loss:.4f}, '
                  f'Val Accuracy: {val_accuracy:.4f}, '
                  f'Val Precision: {val_precision:.4f}, '
                  f'Val Recall: {val_recall:.4f}, '
                  f'Val F1: {val_f1:.4f}')
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = model.state_dict().copy()
            logger.info(f'Epoch {epoch+1}: New best F1 score: {best_val_f1:.4f}')
    
    # Restore best model state
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history

# Evaluate model
def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        test_progress = tqdm(test_loader, desc='Evaluating')
        for batch in test_progress:
            # Move data to device
            bert_input_ids = batch['bert_input_ids'].to(device)
            bert_attention_mask = batch['bert_attention_mask'].to(device)
            clip_input_ids = batch['clip_input_ids'].to(device)
            clip_attention_mask = batch['clip_attention_mask'].to(device)
            resnet_image = batch['resnet_image'].to(device)
            clip_pixel_values = batch['clip_pixel_values'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            outputs = model(bert_input_ids, bert_attention_mask, clip_input_ids, 
                           clip_attention_mask, resnet_image, clip_pixel_values)
            
            # If output is a tuple, take the first element (logits)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # Get predictions
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    # Create results dictionary
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist()
    }
    
    # Print results
    logger.info(f'Test Results:')
    logger.info(f'Accuracy: {accuracy:.4f}')
    logger.info(f'Precision: {precision:.4f}')
    logger.info(f'Recall: {recall:.4f}')
    logger.info(f'F1 Score: {f1:.4f}')
    logger.info(f'Confusion Matrix:\n{cm}')
    
    return results

# Plot training history
def plot_training_history(history, save_path='attention_heads_history.png'):
    plt.figure(figsize=(15, 10))
    
    # Plot loss
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(2, 2, 2)
    plt.plot(history['val_accuracy'], label='Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot precision and recall
    plt.subplot(2, 2, 3)
    plt.plot(history['val_precision'], label='Precision')
    plt.plot(history['val_recall'], label='Recall')
    plt.title('Precision and Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    
    # Plot F1 score
    plt.subplot(2, 2, 4)
    plt.plot(history['val_f1'], label='F1 Score')
    plt.title('F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    logger.info(f'Training history plot saved to {save_path}')

# Main function
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Test the impact of increasing attention heads on model performance')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='/Users/wujianxiang/Documents/GitHub/models/Data',
                        help='Data directory')
    parser.add_argument('--train_file', type=str, default='small_train.txt',
                        help='Training data filename')
    parser.add_argument('--val_file', type=str, default='small_val.txt',
                        help='Validation data filename')
    parser.add_argument('--test_file', type=str, default='small_test.txt',
                        help='Test data filename')
    parser.add_argument('--images_dir', type=str, default='twitter_dataset/devset/images',
                        help='Images directory name')
    parser.add_argument('--max_samples', type=int, default=50,
                        help='Maximum number of samples, for debugging')
    
    # Model parameters
    parser.add_argument('--fusion_dim', type=int, default=512,
                        help='Fusion feature dimension')
    parser.add_argument('--num_classes', type=int, default=2,
                        help='Number of classification classes')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=5,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    
    # Text augmentation parameters
    parser.add_argument('--augment_text', action='store_true',
                        help='Whether to enable text augmentation')
    parser.add_argument('--synonym_prob', type=float, default=0.1,
                        help='Synonym replacement probability')
    parser.add_argument('--synonym_percent', type=float, default=0.1,
                        help='Synonym replacement percentage')
    
    # Other parameters
    parser.add_argument('--model_cache_dir', type=str, default='/Users/wujianxiang/Documents/GitHub/models/model_cache',
                        help='Model cache directory')
    parser.add_argument('--results_dir', type=str, default='attention_heads_results_en',
                        help='Results save directory')
    
    args = parser.parse_args()
    
    # Create results directory
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Set random seed
    set_seed(42)
    
    # Setup device
    device = setup_mps_device()
    logger.info(f'Using device: {device}')
    
    # Load tokenizers and processors
    logger.info('Loading tokenizers and processors...')
    bert_tokenizer = BertTokenizer.from_pretrained('bert-base-chinese', cache_dir=args.model_cache_dir)
    clip_tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32', cache_dir=args.model_cache_dir)
    clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32', cache_dir=args.model_cache_dir)
    
    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Prepare dataset paths
    train_path = os.path.join(args.data_dir, args.train_file)
    val_path = os.path.join(args.data_dir, args.val_file)
    test_path = os.path.join(args.data_dir, args.test_file)
    images_dir = os.path.join(args.data_dir, args.images_dir)
    
    # Create datasets
    logger.info('Creating datasets...')
    train_dataset = MultiModalDataset(
        data_path=train_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        clip_processor=clip_processor,
        transform=transform,
        max_samples=args.max_samples,
        augment_text=args.augment_text,
        split='train',
        synonym_prob=args.synonym_prob,
        synonym_percent=args.synonym_percent
    )
    
    val_dataset = MultiModalDataset(
        data_path=val_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        clip_processor=clip_processor,
        transform=transform,
        max_samples=args.max_samples,
        augment_text=False,  # No text augmentation for validation set
        split='val'
    )
    
    test_dataset = MultiModalDataset(
        data_path=test_path,
        images_dir=images_dir,
        bert_tokenizer=bert_tokenizer,
        clip_tokenizer=clip_tokenizer,
        clip_processor=clip_processor,
        transform=transform,
        max_samples=args.max_samples,
        augment_text=False,  # No text augmentation for test set
        split='test'
    )
    
    # Create data loaders
    logger.info('Creating data loaders...')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    
    # Create text and image models
    logger.info('Creating text and image models...')
    text_model = TextProcessingModel()
    image_model = ImageProcessingModel()
    
    # Create fusion model
    logger.info('Creating fusion model...')
    fusion_model = create_fusion_model(
        text_model=text_model,
        image_model=image_model,
        fusion_dim=args.fusion_dim,
        num_classes=args.num_classes
    )
    fusion_model = fusion_model.to(device)
    
    # Train model
    logger.info('Starting model training...')
    fusion_model, history = train_model(
        model=fusion_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=args.epochs,
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Plot training history
    plot_training_history(history, save_path=os.path.join(args.results_dir, 'training_history.png'))
    
    # Evaluate model
    logger.info('Evaluating model...')
    results = evaluate_model(fusion_model, test_loader, device)
    
    # Save results
    results_path = os.path.join(args.results_dir, 'evaluation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    logger.info(f'Evaluation results saved to {results_path}')
    
    # Save model
    model_path = os.path.join(args.results_dir, 'fusion_model.pth')
    torch.save(fusion_model.state_dict(), model_path)
    logger.info(f'Model saved to {model_path}')

if __name__ == '__main__':
    main()
