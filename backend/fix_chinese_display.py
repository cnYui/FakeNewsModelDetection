#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
修复中文显示问题，确保所有中文字符正确显示
"""

import os
import re
import sys

def fix_chinese_encoding(file_path):
    print(f"开始修复文件: {file_path}")
    
    # 读取文件内容
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找所有类似 u4e2d u6587 的模式
    unicode_pattern = r'u([0-9a-f]{4})'
    
    # 检查是否存在需要修复的内容
    if re.search(unicode_pattern, content):
        print("发现需要修复的Unicode编码")
        
        # 定义替换函数
        def replace_unicode(match):
            hex_code = match.group(1)
            try:
                # 将十六进制编码转换为字符
                char = chr(int(hex_code, 16))
                return char
            except:
                return match.group(0)
        
        # 替换所有匹配项
        new_content = re.sub(unicode_pattern, replace_unicode, content)
        
        # 备份原文件
        backup_path = file_path + '.bak'
        with open(backup_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"原文件已备份到: {backup_path}")
        
        # 写入修复后的内容
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        
        print(f"文件已修复并保存")
        return True
    else:
        print("未发现需要修复的Unicode编码")
        return False

def main():
    if len(sys.argv) < 2:
        print("使用方法: python fix_chinese_display.py <文件路径>")
        return
    
    file_path = sys.argv[1]
    if not os.path.isfile(file_path):
        print(f"错误: {file_path} 不是有效的文件")
        return
    
    fixed = fix_chinese_encoding(file_path)
    if fixed:
        print("中文显示问题已修复！")
    else:
        print("文件不需要修复或修复失败")

if __name__ == "__main__":
    main()
