#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
检查模型结构
"""

import torch
import json
import sys

def main():
    # 加载模型
    model_path = '/Users/wujianxiang/Documents/GitHub/models/results_20250520_095553/model.pth'
    print(f"加载模型: {model_path}")
    
    # 加载模型状态字典
    state_dict = torch.load(model_path, map_location='cpu')
    
    # 检查加载的对象类型
    print(f"加载的对象类型: {type(state_dict)}")
    
    # 如果是字典，打印键
    if isinstance(state_dict, dict):
        print("模型状态字典的键:")
        for key in state_dict.keys():
            print(f"  - {key}")
    
    # 保存为JSON文件以便查看
    try:
        with open('model_structure.json', 'w') as f:
            if isinstance(state_dict, dict):
                # 将状态字典转换为可序列化的格式
                serializable_dict = {}
                for key, value in state_dict.items():
                    if isinstance(value, torch.Tensor):
                        serializable_dict[key] = {
                            "type": "Tensor",
                            "shape": list(value.shape),
                            "dtype": str(value.dtype)
                        }
                    else:
                        serializable_dict[key] = str(type(value))
                
                json.dump(serializable_dict, f, indent=2)
            else:
                f.write(f"模型类型: {type(state_dict)}")
        
        print("模型结构已保存到 model_structure.json")
    except Exception as e:
        print(f"保存模型结构时出错: {e}")

if __name__ == "__main__":
    main()
