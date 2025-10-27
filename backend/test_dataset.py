import os
import torch
import sys
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

# 添加项目根目录到系统路径
sys.path.append('/Users/wujianxiang/Documents/GitHub/models')
from testPictureModel.ImageProcessingModel import FakeNewsImageDataset

# 设置数据路径
data_path = '/Users/wujianxiang/Documents/GitHub/models/data/train.csv'
images_dir = '/Users/wujianxiang/Documents/GitHub/models/data/images'

# 检查路径是否存在
if not os.path.exists(data_path):
    print(f"错误：数据文件不存在：{data_path}")
    sys.exit(1)

if not os.path.exists(images_dir):
    print(f"错误：图像目录不存在：{images_dir}")
    sys.exit(1)
else:
    print(f"图像目录存在：{images_dir}")
    # 检查目录中的图像文件数量
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp'))]
    print(f"图像目录中有 {len(image_files)} 个图像文件")

# 自定义collate函数，处理None值
def custom_collate_fn(batch):
    batch = [item for item in batch if item is not None]  # 过滤None值
    if len(batch) == 0:
        return None
    
    elem = batch[0]
    if isinstance(elem, dict):
        result = {}
        for key in elem:
            # 如果所有项的该键值均为None，则结果为None
            if all(d[key] is None for d in batch):
                result[key] = None
            else:
                # 过滤掉该键值为None的项
                valid_items = [d[key] for d in batch if d[key] is not None]
                if len(valid_items) > 0:
                    if isinstance(valid_items[0], torch.Tensor):
                        result[key] = torch.stack(valid_items)
                    else:
                        result[key] = valid_items
                else:
                    result[key] = None
        return result
    else:
        return torch.utils.data.dataloader.default_collate(batch)

# 创建数据集
print("开始创建数据集...")
try:
    dataset = FakeNewsImageDataset(
        data_path=data_path,
        images_dir=images_dir,
        use_cache=False,  # 不使用缓存，强制重新加载数据
        verbose=True,     # 显示详细信息
        max_samples=10    # 仅加载10个样本进行测试
    )
    
    print(f"数据集创建成功，大小: {len(dataset)}")
    
    # 创建数据加载器，使用自定义collate函数
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=custom_collate_fn)
    
    # 测试获取几个样本
    for i, batch in enumerate(dataloader):
        if batch is None:
            print(f"\n批次 {i+1}: 跳过空批次")
            continue
            
        print(f"\n批次 {i+1}:")
        print(f"ResNet图像形状: {batch['resnet_image'].shape if 'resnet_image' in batch else 'None'}")
        print(f"标签: {batch['label'] if 'label' in batch else 'None'}")
        print(f"CLIP图像: {'None' if 'clip_image' not in batch or batch['clip_image'] is None else batch['clip_image'].shape}")
        
        # 仅测试前2个批次
        if i >= 1:
            break
    
    print("\n测试完成！")
except Exception as e:
    print(f"创建数据集时出错: {e}")
    import traceback
    traceback.print_exc()
