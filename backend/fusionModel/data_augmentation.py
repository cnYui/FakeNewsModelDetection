#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Data augmentation module for image and text.
"""

import random
import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageFilter
import nltk
from nltk.corpus import wordnet
import jieba
import re

# 尝试下载nltk资源，如果失败则忽略
try:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except:
    print("无法下载NLTK资源，同义词替换功能可能受限")

# 图像增强
class ImageAugmentation:
    """Image augmentation class, provides various image augmentation methods."""
    
    @staticmethod
    def get_train_transforms(size=224):
        # Get train image transforms
        return transforms.Compose([
            transforms.RandomResizedCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),  # Random rotation
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # Color jitter
            transforms.RandomGrayscale(p=0.1),  # Random grayscale
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.1),  # Random Gaussian blur
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    @staticmethod
    def get_val_transforms(size=224):
        # Get validation image transforms
        return transforms.Compose([
            transforms.Resize(int(size * 1.1)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    @staticmethod
    def mixup(images, labels, alpha=0.2):
        # Mixup data augmentation
        batch_size = images.size(0)
        indices = torch.randperm(batch_size).to(images.device)
        
        # Generate mixup weights
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
        
        # Mix images
        mixed_images = lam * images + (1 - lam) * images[indices]
        
        # Mix labels (using one-hot encoding)
        num_classes = 2  # Assume binary classification
        labels_onehot = torch.zeros(batch_size, num_classes).to(images.device)
        labels_onehot.scatter_(1, labels.unsqueeze(1), 1)
        
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[indices]
        
        return mixed_images, mixed_labels, lam
    
    @staticmethod
    def cutmix(images, labels, alpha=1.0):
        # CutMix data augmentation
        batch_size = images.size(0)
        indices = torch.randperm(batch_size).to(images.device)
        
        # Generate mixup weights
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
        
        # Image size
        _, _, h, w = images.shape
        
        # Randomly crop region
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        
        # Random center point
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        
        # Bounding box
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        
        # Apply cropping
        mixed_images = images.clone()
        mixed_images[:, :, bby1:bby2, bbx1:bbx2] = images[indices, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust mixup weights
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
        
        # Mix labels (using one-hot encoding)
        num_classes = 2  # Assume binary classification
        labels_onehot = torch.zeros(batch_size, num_classes).to(images.device)
        labels_onehot.scatter_(1, labels.unsqueeze(1), 1)
        
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[indices]
        
        return mixed_images, mixed_labels, lam

# 文本增强
class TextAugmentation:
    """Text augmentation class, provides various text augmentation methods."""
    
    @staticmethod
    def synonym_replacement(text, n=None, p=0.3, language='zh'):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Synonym replacement
        if language == 'zh':
            return TextAugmentation._synonym_replacement_zh(text, n, p)
        else:
            return TextAugmentation._synonym_replacement_en(text, n, p)
    
    @staticmethod
    def _synonym_replacement_zh(text, n=None, p=0.3):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Chinese synonym replacement
        # Tokenize
        words = list(jieba.cut(text))
        
        # Calculate number of replacements
        if n is None:
            n = max(1, int(len(words) * p))
        n = min(n, len(words))
        
        # Randomly select words to replace
        indexes = random.sample(range(len(words)), n)
        
        # Replace words
        for i in indexes:
            # Simple replacement strategy, in practice use Chinese synonym dictionary
            if len(words[i]) > 1:
                # Randomly swap characters
                chars = list(words[i])
                if len(chars) > 1:
                    j, k = random.sample(range(len(chars)), 2)
                    chars[j], chars[k] = chars[k], chars[j]
                    words[i] = ''.join(chars)
        
        # Join text
        return ''.join(words)
    
    @staticmethod
    def _synonym_replacement_en(text, n=None, p=0.3):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # English synonym replacement
        # Tokenize
        words = text.split()
        
        # Calculate number of replacements
        if n is None:
            n = max(1, int(len(words) * p))
        n = min(n, len(words))
        
        # Randomly select words to replace
        indexes = random.sample(range(len(words)), n)
        
        # Replace words
        for i in indexes:
            # Get synonyms
            synonyms = TextAugmentation._get_synonyms(words[i])
            if synonyms:
                words[i] = random.choice(synonyms)
        
        # Join text
        return ' '.join(words)
    
    @staticmethod
    def _get_synonyms(word):
        # Get synonyms
        synonyms = []
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym != word:
                    synonyms.append(synonym)
        return list(set(synonyms))
    
    @staticmethod
    def random_insertion(text, n=None, p=0.1, language='zh'):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Random insertion
        if language == 'zh':
            return TextAugmentation._random_insertion_zh(text, n, p)
        else:
            return TextAugmentation._random_insertion_en(text, n, p)
    
    @staticmethod
    def _random_insertion_zh(text, n=None, p=0.1):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Chinese random insertion
        # Tokenize
        words = list(jieba.cut(text))
        
        # Calculate number of insertions
        if n is None:
            n = max(1, int(len(words) * p))
        
        # Randomly insert
        for _ in range(n):
            # Randomly select insertion position
            index = random.randint(0, len(words))
            
            # Randomly select a word to insert
            word_to_insert = random.choice(words)
            words.insert(index, word_to_insert)
        
        # Join text
        return ''.join(words)
    
    @staticmethod
    def _random_insertion_en(text, n=None, p=0.1):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # English random insertion
        # Tokenize
        words = text.split()
        
        # Calculate number of insertions
        if n is None:
            n = max(1, int(len(words) * p))
        
        # Randomly insert
        for _ in range(n):
            # Randomly select insertion position
            index = random.randint(0, len(words))
            
            # Randomly select a word to insert
            word_to_insert = random.choice(words)
            words.insert(index, word_to_insert)
        
        # Join text
        return ' '.join(words)
    
    @staticmethod
    def random_swap(text, n=None, p=0.1, language='zh'):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Random swap
        if language == 'zh':
            return TextAugmentation._random_swap_zh(text, n, p)
        else:
            return TextAugmentation._random_swap_en(text, n, p)
    
    @staticmethod
    def _random_swap_zh(text, n=None, p=0.1):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Chinese random swap
        # Tokenize
        words = list(jieba.cut(text))
        
        # Calculate number of swaps
        if n is None:
            n = max(1, int(len(words) * p))
        
        # Randomly swap
        for _ in range(n):
            if len(words) > 1:
                # Randomly select two positions
                i, j = random.sample(range(len(words)), 2)
                words[i], words[j] = words[j], words[i]
        
        # Join text
        return ''.join(words)
    
    @staticmethod
    def _random_swap_en(text, n=None, p=0.1):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # English random swap
        # Tokenize
        words = text.split()
        
        # Calculate number of swaps
        if n is None:
            n = max(1, int(len(words) * p))
        
        # Randomly swap
        for _ in range(n):
            if len(words) > 1:
                # Randomly select two positions
                i, j = random.sample(range(len(words)), 2)
                words[i], words[j] = words[j], words[i]
        
        # Join text
        return ' '.join(words)
    
    @staticmethod
    def random_deletion(text, p=0.1, language='zh'):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Random deletion
        if language == 'zh':
            return TextAugmentation._random_deletion_zh(text, p)
        else:
            return TextAugmentation._random_deletion_en(text, p)
    
    @staticmethod
    def _random_deletion_zh(text, p=0.1):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Chinese random deletion
        # Tokenize
        words = list(jieba.cut(text))
        
        # Randomly delete
        words = [word for word in words if random.random() > p]
        
        # Ensure text is not empty
        if not words:
            return text
        
        # Join text
        return ''.join(words)
    
    @staticmethod
    def _random_deletion_en(text, p=0.1):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # English random deletion
        # Tokenize
        words = text.split()
        
        # Randomly delete
        words = [word for word in words if random.random() > p]
        
        # Ensure text is not empty
        if not words:
            return text
        
        # Join text
        return ' '.join(words)
    
    @staticmethod
    def back_translation(text, translator=None):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # Back translation
        # If no translator is provided, return original text
        if translator is None:
            return text
        
        # Translate to English
        english = translator.translate(text, src='zh', dest='en').text
        
        # Translate back to Chinese
        chinese = translator.translate(english, src='en', dest='zh').text
        
        return chinese
    
    @staticmethod
    def eda(text, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, p_rd=0.1, language='zh'):
        # Ensure text is a string
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        # EDA text augmentation
        # Synonym replacement
        text = TextAugmentation.synonym_replacement(text, p=alpha_sr, language=language)
        
        # Random insertion
        text = TextAugmentation.random_insertion(text, p=alpha_ri, language=language)
        
        # Random swap
        text = TextAugmentation.random_swap(text, p=alpha_rs, language=language)
        
        # Random deletion
        text = TextAugmentation.random_deletion(text, p=p_rd, language=language)
        
        return text
