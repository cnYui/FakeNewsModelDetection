#!/bin/bash

# 使用最佳超参数训练模型的运行脚本

# 检查参数
if [ "$#" -ne 1 ]; then
    echo "用法: $0 <配置文件路径>"
    echo "例如: $0 models/tuning/best_config_20250413_084500.json"
    exit 1
fi

CONFIG_PATH=$1

# 确保配置文件存在
if [ ! -f "$CONFIG_PATH" ]; then
    echo "错误: 配置文件 '$CONFIG_PATH' 不存在"
    exit 1
fi

# 确保输出目录存在
mkdir -p models/best

# 运行训练
echo "开始使用最佳超参数训练模型..."
python train_with_best_params.py \
    --data_dir /root/models/data \
    --train_file train.csv \
    --val_file val.csv \
    --test_file test.csv \
    --images_dir /root/models/data/images \
    --model_cache_dir /root/models/model_cache \
    --fusion_model_path models/best/fusion_model_best.pth \
    --device cuda \
    --num_epochs 15 \
    --early_stopping_patience 3 \
    --config_path $CONFIG_PATH

echo "使用最佳超参数的训练完成！"
