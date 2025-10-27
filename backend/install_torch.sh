#!/bin/bash

# 激活conda环境
source /root/miniconda3/bin/activate fusion_model

# 安装PyTorch
pip install torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 --index-url https://download.pytorch.org/whl/cpu

echo "PyTorch安装完成！"
