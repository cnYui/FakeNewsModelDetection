#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
检查并修复数据集中损坏的图像文件
"""

import os
import sys
import shutil
from PIL import Image
import glob
import time
from tqdm import tqdm

# 设置默认图像路径
default_image_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'default_image.jpg')

# 如果默认图像不存在，创建一个
def create_default_image():
    if not os.path.exists(default_image_path):
        print(f"创建默认图像: {default_image_path}")
        img = Image.new('RGB', (224, 224), color = (128, 128, 128))
        img.save(default_image_path)
        print(f"默认图像已创建")
    return default_image_path

# 检查图像是否有效
def is_valid_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()  # 验证图像文件
        return True
    except Exception as e:
        return False

# 修复或替换损坏的图像
def fix_corrupt_images(image_dir, replace=True):
    # 确保默认图像存在
    default_image = create_default_image()
    
    # 获取所有图像文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, '**', ext), recursive=True))
    
    print(f"找到 {len(image_files)} 个图像文件，开始检查...")
    
    # 创建备份目录
    backup_dir = os.path.join(os.path.dirname(image_dir), 'corrupted_images_backup')
    os.makedirs(backup_dir, exist_ok=True)
    
    # 检查每个图像
    corrupted_count = 0
    fixed_count = 0
    start_time = time.time()
    
    for image_path in tqdm(image_files, desc="检查图像"):
        if not is_valid_image(image_path):
            corrupted_count += 1
            print(f"发现损坏的图像: {image_path}")
            
            # 备份损坏的图像
            backup_path = os.path.join(backup_dir, os.path.basename(image_path))
            try:
                shutil.copy2(image_path, backup_path)
                print(f"已备份到: {backup_path}")
            except Exception as e:
                print(f"备份失败: {e}")
            
            if replace:
                try:
                    # 替换损坏的图像
                    shutil.copy2(default_image, image_path)
                    print(f"已替换为默认图像")
                    fixed_count += 1
                except Exception as e:
                    print(f"替换失败: {e}")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"\n检查完成! 用时: {elapsed_time:.2f}秒")
    print(f"总共检查了 {len(image_files)} 个图像文件")
    print(f"发现 {corrupted_count} 个损坏的图像")
    if replace:
        print(f"成功修复 {fixed_count} 个损坏的图像")
    
    return corrupted_count, fixed_count

# 主函数
def main():
    if len(sys.argv) < 2:
        print("使用方法: python check_and_fix_images.py <图像目录路径> [--no-replace]")
        return
    
    image_dir = sys.argv[1]
    replace = True
    
    if len(sys.argv) > 2 and sys.argv[2] == '--no-replace':
        replace = False
        print("仅检查模式，不会替换损坏的图像")
    else:
        print("检查并替换模式，损坏的图像将被替换为默认图像")
    
    if not os.path.isdir(image_dir):
        print(f"错误: {image_dir} 不是有效的目录")
        return
    
    print(f"开始检查图像目录: {image_dir}")
    corrupted_count, fixed_count = fix_corrupt_images(image_dir, replace)
    
    if corrupted_count == 0:
        print("恭喜! 未发现损坏的图像文件")
    elif replace:
        if fixed_count == corrupted_count:
            print("所有损坏的图像已成功修复")
        else:
            print(f"警告: 只有 {fixed_count}/{corrupted_count} 个损坏的图像被修复")

if __name__ == "__main__":
    main()
