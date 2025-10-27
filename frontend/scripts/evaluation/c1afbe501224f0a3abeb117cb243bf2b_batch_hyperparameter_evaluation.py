�)#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
批量超参数评估脚本
自动测试多组预定义的超参数组合
"""

import os
import sys
import subprocess
import json
import time
from datetime import datetime
import logging
import itertools

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('batch_hyperparameter_evaluation.log')
    ]
)
logger = logging.getLogger(__name__)

# 超参数搜索空间
hyperparameter_space = {
    'lr': [1e-5, 2e-5, 5e-5],
    'batch_size': [8, 16, 32],
    'fusion_dim': [384, 512, 640],
    'weight_decay': [1e-5, 1e-4, 1e-3],
    'adv_method': ['fgm', 'pgd', 'none']
}

# 固定参数
fixed_params = {
    'train_file': '/root/models/data/train.csv',
    'val_file': '/root/models/data/val.csv',
    'test_file': '/root/models/data/test.csv',
    'images_dir': '/root/models/data/images',
    'bert_model': '/root/models/model_cache(new)/bert-base-chinese',
    'clip_model': '/root/models/model_cache(new)/clip-vit-base-patch32',
    'num_epochs': 3,
    'adv_epsilon': 1.0,
    'use_amp': True
}

def run_evaluation(params):
    """
    运行单次超参数评估
    
    Args:
        params: 超参数字典
    
    Returns:
        result_dir: 结果目录
        success: 是否成功
    """
    # 创建命令行参数
    cmd = ['python', 'single_hyperparameter_evaluation.py']
    
    # 添加固定参数
    for key, value in fixed_params.items():
        if isinstance(value, bool):
            if value:
                cmd.append(f'--{key}')
        else:
            cmd.append(f'--{key}')
            cmd.append(str(value))
    
    # 添加当前超参数组合
    for key, value in params.items():
        if isinstance(value, bool):
            if value:
                cmd.append(f'--{key}')
        else:
            cmd.append(f'--{key}')
            cmd.append(str(value))
    
    # 记录命令
    logger.info(f"运行命令: {' '.join(cmd)}")
    
    # 运行命令
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"命令执行成功，退出码: {result.returncode}")
        
        # 从输出中提取结果目录
        for line in result.stdout.split('\n'):
            if '结果保存目录:' in line:
                result_dir = line.split('结果保存目录:')[1].strip()
                return result_dir, True
        
        return None, True
    except subprocess.CalledProcessError as e:
        logger.error(f"命令执行失败，退出码: {e.returncode}")
        logger.error(f"错误输出: {e.stderr}")
        return None, False

def main():
    """主函数"""
    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"batch_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    
    # 记录超参数搜索空间
    with open(os.path.join(results_dir, 'hyperparameter_space.json'), 'w') as f:
        json.dump(hyperparameter_space, f, indent=2)
    
    # 记录固定参数
    with open(os.path.join(results_dir, 'fixed_params.json'), 'w') as f:
        json.dump(fixed_params, f, indent=2)
    
    # 计算总试验次数
    total_combinations = 1
    for values in hyperparameter_space.values():
        total_combinations *= len(values)
    
    logger.info(f"开始批量超参数评估，共 {total_combinations} 组超参数组合")
    
    # 创建所有超参数组合
    keys = hyperparameter_space.keys()
    values = hyperparameter_space.values()
    combinations = list(itertools.product(*values))
    
    # 创建结果列表
    results = []
    
    # 运行每个超参数组合
    for i, combination in enumerate(combinations):
        params = dict(zip(keys, combination))
        logger.info(f"评估超参数组合 {i+1}/{total_combinations}: {params}")
        
        # 运行评估
        result_dir, success = run_evaluation(params)
        
        # 记录结果
        result = {
            'params': params,
            'result_dir': result_dir,
            'success': success,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        results.append(result)
        
        # 保存中间结果
        with open(os.path.join(results_dir, 'results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        # 等待一段时间，避免资源竞争
        time.sleep(5)
    
    # 分析结果
    successful_runs = [r for r in results if r['success'] and r['result_dir']]
    logger.info(f"批量评估完成，成功运行 {len(successful_runs)}/{total_combinations} 组超参数组合")
    
    # 如果有成功的运行，尝试找出最佳组合
    if successful_runs:
        # 这里可以添加代码来分析每个运行的结果，找出最佳组合
        logger.info("成功的超参数组合:")
        for run in successful_runs:
            logger.info(f"  参数: {run['params']}, 结果目录: {run['result_dir']}")
    
    logger.info(f"批量超参数评估完成，结果保存在 {results_dir}")

if __name__ == "__main__":
    main()
�)2Ffile:///root/models/fusionModelsnew/batch_hyperparameter_evaluation.py