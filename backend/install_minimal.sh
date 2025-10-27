#!/bin/bash

# 激活conda环境
source /root/miniconda3/bin/activate fusion_model

# 安装最小依赖项集
pip install transformers==4.27.0 tokenizers==0.13.2 pandas==1.5.3 numpy==1.24.2 scikit-learn==1.2.2 Pillow==9.4.0 tqdm==4.65.0

echo "最小依赖项安装完成！"
