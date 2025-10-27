#!/bin/bash

# 创建输出目录
OUTPUT_DIR="models/ablation_results"
mkdir -p $OUTPUT_DIR

# 设置模型路径
MODEL_PATH="models/best/fusion_model_best.pth"

# 检查模型文件是否存在
if [ ! -f "$MODEL_PATH" ]; then
    echo "错误: 模型文件 '$MODEL_PATH' 不存在"
    exit 1
fi

# 运行消融实验
echo "开始运行消融实验..."
python ablation_study.py \
    --test_data_path /root/models/data/test.csv \
    --test_images_dir /root/models/data/images \
    --model_path $MODEL_PATH \
    --output_dir $OUTPUT_DIR \
    --batch_size 8

echo "消融实验完成！结果保存在 $OUTPUT_DIR 目录中"
