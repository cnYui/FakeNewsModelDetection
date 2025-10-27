#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
目录重命名脚本
将中文目录名重命名为英文目录名
"""

import os
import shutil
import sys

def rename_directories():
    """重命名中文目录"""
    base_path = "/root/归档"
    
    # 检查当前目录
    print(f"当前工作目录: {os.getcwd()}")
    print(f"目标目录: {base_path}")
    
    if not os.path.exists(base_path):
        print(f"错误: 目录 {base_path} 不存在")
        return False
    
    # 列出所有目录并找到需要重命名的目录
    print("\n当前目录内容:")
    directories_to_rename = []
    
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path):
            print(f"目录: {item}")
            # 检查是否包含前端相关字符
            if "鍓" in item or "前" in item:
                directories_to_rename.append((item, "frontend_web"))
            elif "鍚" in item or "后" in item:
                directories_to_rename.append((item, "backend"))
        else:
            print(f"文件: {item}")
    
    print(f"\n找到需要重命名的目录: {len(directories_to_rename)} 个")
    
    success_count = 0
    
    for old_name, new_name in directories_to_rename:
        old_path = os.path.join(base_path, old_name)
        new_path = os.path.join(base_path, new_name)
        
        print(f"\n处理目录: {old_name} -> {new_name}")
        
        if os.path.exists(new_path):
            print(f"警告: 目标目录 {new_name} 已存在，跳过重命名")
            continue
        
        try:
            # 使用shutil.move进行重命名
            shutil.move(old_path, new_path)
            print(f"成功: {old_name} -> {new_name}")
            success_count += 1
            
            # 验证重命名结果
            if os.path.exists(new_path):
                print(f"验证: {new_name} 目录存在")
                # 列出目录内容
                try:
                    contents = os.listdir(new_path)
                    print(f"目录内容数量: {len(contents)} 个项目")
                    if len(contents) <= 10:  # 只显示前10个项目
                        for item in contents[:10]:
                            print(f"  - {item}")
                    else:
                        print(f"  - 显示前5个: {contents[:5]}")
                        print(f"  - ... 还有 {len(contents)-5} 个项目")
                except Exception as e:
                    print(f"无法列出目录内容: {e}")
            else:
                print(f"错误: 重命名后目录 {new_name} 不存在")
                
        except Exception as e:
            print(f"错误: 重命名 {old_name} 失败: {e}")
    
    print(f"\n重命名完成，成功处理 {success_count} 个目录")
    
    # 最终验证
    print("\n最终目录结构:")
    for item in sorted(os.listdir(base_path)):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path):
            print(f"目录: {item}")
    
    return success_count > 0

if __name__ == "__main__":
    try:
        success = rename_directories()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"脚本执行失败: {e}")
        sys.exit(1)