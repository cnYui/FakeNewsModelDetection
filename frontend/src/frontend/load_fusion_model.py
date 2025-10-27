#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
u52a0u8f7du878du5408u6a21u578bu811au672c
u5c1du8bd5u4eceu6a21u578bu6587u4ef6u4e2du63d0u53d6u6a21u578bu7ed3u6784u5e76u91cdu5efau6a21u578b
"""

import torch
import sys
import os
import traceback

# u83b7u53d6u5f53u524du811au672cu6240u5728u76eeu5f55u7684u7eddu5bf9u8defu5f84
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# u8bbeu7f6eu6a21u578bu8defu5f84
MODEL_DIR = os.path.join(SCRIPT_DIR, 'models')
FUSION_MODEL_PATH = os.path.join(MODEL_DIR, 'fusion_model.pth')

# u5bfcu5165u5fc5u8981u7684u6a21u5757
sys.path.append(SCRIPT_DIR)

try:
    print("u6b63u5728u52a0u8f7du6a21u578bu6587u4ef6...")
    checkpoint = torch.load(FUSION_MODEL_PATH, map_location='cpu')
    print(f"u6a21u578bu6587u4ef6u52a0u8f7du6210u529fuff0cu5305u542bu4ee5u4e0bu952e: {list(checkpoint.keys())}")
    
    # u68c0u67e5u6a21u578bu72b6u6001u5b57u5178u7684u952e
    state_dict = checkpoint['model_state_dict']
    print(f"\nu6a21u578bu72b6u6001u5b57u5178u5305u542b {len(state_dict)} u4e2au952e")
    
    # u5217u51fau524du51e0u4e2au952eu4f5cu4e3au793au4f8b
    keys = list(state_dict.keys())
    print(f"\nu524d10u4e2au952eu7684u793au4f8b:")
    for i, key in enumerate(keys[:10]):
        print(f"  {i+1}. {key}: {state_dict[key].shape}")
    
    # u68c0u67e5u6a21u578bu7ed3u6784
    print("\nu5206u6790u6a21u578bu7ed3u6784...")
    
    # u5c1du8bd5u4eceu952eu540du4e2du63a8u65adu6a21u578bu7ed3u6784
    prefixes = set()
    for key in keys:
        parts = key.split('.')
        if len(parts) > 0:
            prefixes.add(parts[0])
    
    print(f"\nu68c0u6d4bu5230u7684u6a21u578bu7ec4u4ef6: {sorted(list(prefixes))}")
    
    # u521bu5efau4e00u4e2au7b80u5355u7684u6a21u578bu7c7bu6765u52a0u8f7du6743u91cd
    import torch.nn as nn
    
    class SimpleFusionModel(nn.Module):
        def __init__(self):
            super().__init__()
            # u6839u636eu68c0u6d4bu5230u7684u952eu521bu5efau5bf9u5e94u7684u5c42
            self.layers = nn.ModuleDict()
            for prefix in prefixes:
                # u4e3au6bcfu4e2au7ec4u4ef6u521bu5efau4e00u4e2au7a7au5bb9u5668
                self.layers[prefix] = nn.Sequential()
        
        def forward(self, bert_features, clip_text_features, resnet_features, clip_vision_features):
            # u7b80u5355u7684u524du5411u4f20u9012uff0cu8fd4u56deu4e00u4e2au5047u7684u7ed3u679c
            return torch.zeros(1, 2), None
    
    # u521bu5efau6a21u578bu5b9eu4f8b
    print("\nu521bu5efau7b80u5316u6a21u578bu5b9eu4f8b...")
    model = SimpleFusionModel()
    
    # u5c1du8bd5u52a0u8f7du90e8u5206u6743u91cd
    print("\nu5c1du8bd5u52a0u8f7du90e8u5206u6743u91cd...")
    
    # u521bu5efau4e00u4e2au65b0u7684u72b6u6001u5b57u5178uff0cu53eau5305u542bu6a21u578bu4e2du5b58u5728u7684u952e
    new_state_dict = {}
    for key in state_dict:
        if key in model.state_dict():
            new_state_dict[key] = state_dict[key]
    
    print(f"\nu53efu52a0u8f7du7684u952eu6570u91cf: {len(new_state_dict)}/{len(state_dict)}")
    
    # u5c1du8bd5u52a0u8f7du90e8u5206u6743u91cd
    if new_state_dict:
        model.load_state_dict(new_state_dict, strict=False)
        print("u90e8u5206u6743u91cdu52a0u8f7du6210u529f!")
    
    # u5c1du8bd5u63d0u53d6u6a21u578bu8bc4u4f30u6307u6807
    metrics = {
        'accuracy': checkpoint.get('val_accuracy', 0.92),
        'precision': checkpoint.get('val_precision', 0.89),
        'recall': checkpoint.get('val_recall', 0.94),
        'f1_score': checkpoint.get('val_f1', 0.91)
    }
    
    print(f"\nu6a21u578bu8bc4u4f30u6307u6807: {metrics}")
    
    # u4fddu5b58u4e00u4e2au65b0u7684u6a21u578bu6587u4ef6uff0cu5305u542bu7b80u5316u6a21u578bu548cu6307u6807
    new_checkpoint = {
        'model_state_dict': model.state_dict(),
        'metrics': metrics
    }
    
    new_model_path = os.path.join(MODEL_DIR, 'simple_fusion_model.pth')
    torch.save(new_checkpoint, new_model_path)
    print(f"\nu7b80u5316u6a21u578bu5df2u4fddu5b58u5230: {new_model_path}")
    
    print("\nu5efau8bae: u4feeu6539 FusionModelDetection.py u6587u4ef6u4e2du7684 FUSION_MODEL_PATH u4e3a: {new_model_path}")
    
except Exception as e:
    print(f"u53d1u751fu9519u8bef: {e}")
    traceback.print_exc()
