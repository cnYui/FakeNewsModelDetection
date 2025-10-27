import os
import pandas as pd
from pathlib import Path

def check_image_directory(directory_path):
    """检查目录中的图片文件是否存在，并统计缺失情况"""
    if not os.path.exists(directory_path):
        print(f"目录不存在: {directory_path}")
        return {}
    
    # 获取目录中所有文件
    try:
        files = os.listdir(directory_path)
        # 过滤掉隐藏文件和非图片文件
        image_files = [f for f in files if not f.startswith('.') and f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif'))]
        
        # 检查文件是否可以打开
        corrupted_files = []
        for img_file in image_files:
            img_path = os.path.join(directory_path, img_file)
            if not os.path.isfile(img_path) or os.path.getsize(img_path) == 0:
                corrupted_files.append(img_file)
        
        return {
            "total_files": len(files),
            "image_files": len(image_files),
            "corrupted_files": corrupted_files,
            "corrupted_count": len(corrupted_files)
        }
    except Exception as e:
        print(f"检查目录时出错: {e}")
        return {}

def check_tweet_image_urls(tweet_file_path, image_dir):
    """检查推文文件中的图片URL是否存在于图片目录中"""
    if not os.path.exists(tweet_file_path):
        print(f"推文文件不存在: {tweet_file_path}")
        return {}
    
    try:
        # 读取推文文件
        with open(tweet_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 解析URL行（通常是每两行一组，第二行包含URL）
        image_urls = []
        for i in range(1, len(lines), 3):  # 假设每3行一条记录，第2行是图片URL
            if i < len(lines):
                url_line = lines[i].strip()
                # 分割多个URL
                urls = url_line.split('|')
                for url in urls:
                    if url and 'http' in url and 'sinaimg' in url:
                        image_urls.append(url)
        
        # 从URL中提取文件名
        image_filenames = []
        for url in image_urls:
            try:
                # 从URL中提取文件名
                filename = url.split('/')[-1]
                if '.' in filename:  # 确保是有效的文件名
                    image_filenames.append(filename)
            except:
                pass
        
        # 检查文件是否存在于图片目录中
        existing_images = set(os.listdir(image_dir))
        missing_images = []
        for filename in image_filenames:
            if filename not in existing_images:
                missing_images.append(filename)
        
        return {
            "total_urls": len(image_urls),
            "extracted_filenames": len(image_filenames),
            "missing_images": missing_images,
            "missing_count": len(missing_images),
            "missing_percentage": round(len(missing_images) / len(image_filenames) * 100, 2) if image_filenames else 0
        }
    except Exception as e:
        print(f"检查推文图片URL时出错: {e}")
        return {}

def main():
    base_dir = "/Users/wujianxiang/Documents/GitHub/models/Data/weibo_dataset"
    
    # 检查谣言和非谣言图片目录
    rumor_dir = os.path.join(base_dir, "rumor_images")
    nonrumor_dir = os.path.join(base_dir, "nonrumor_images")
    
    print("\n===== 检查谣言图片目录 =====")
    rumor_stats = check_image_directory(rumor_dir)
    print(f"总文件数: {rumor_stats.get('total_files', 0)}")
    print(f"图片文件数: {rumor_stats.get('image_files', 0)}")
    print(f"损坏文件数: {rumor_stats.get('corrupted_count', 0)}")
    
    print("\n===== 检查非谣言图片目录 =====")
    nonrumor_stats = check_image_directory(nonrumor_dir)
    print(f"总文件数: {nonrumor_stats.get('total_files', 0)}")
    print(f"图片文件数: {nonrumor_stats.get('image_files', 0)}")
    print(f"损坏文件数: {nonrumor_stats.get('corrupted_count', 0)}")
    
    # 检查推文中的URL与实际图片的对应关系
    print("\n===== 检查谣言推文中的图片URL =====")
    rumor_tweet_file = os.path.join(base_dir, "tweets", "train_rumor.txt")
    rumor_url_stats = check_tweet_image_urls(rumor_tweet_file, rumor_dir)
    print(f"总URL数: {rumor_url_stats.get('total_urls', 0)}")
    print(f"提取的文件名数: {rumor_url_stats.get('extracted_filenames', 0)}")
    print(f"缺失图片数: {rumor_url_stats.get('missing_count', 0)}")
    print(f"缺失比例: {rumor_url_stats.get('missing_percentage', 0)}%")
    
    print("\n===== 检查非谣言推文中的图片URL =====")
    nonrumor_tweet_file = os.path.join(base_dir, "tweets", "train_nonrumor.txt")
    nonrumor_url_stats = check_tweet_image_urls(nonrumor_tweet_file, nonrumor_dir)
    print(f"总URL数: {nonrumor_url_stats.get('total_urls', 0)}")
    print(f"提取的文件名数: {nonrumor_url_stats.get('extracted_filenames', 0)}")
    print(f"缺失图片数: {nonrumor_url_stats.get('missing_count', 0)}")
    print(f"缺失比例: {nonrumor_url_stats.get('missing_percentage', 0)}%")
    
    # 同样检查测试集
    print("\n===== 检查测试集谣言推文中的图片URL =====")
    test_rumor_tweet_file = os.path.join(base_dir, "tweets", "test_rumor.txt")
    test_rumor_url_stats = check_tweet_image_urls(test_rumor_tweet_file, rumor_dir)
    print(f"总URL数: {test_rumor_url_stats.get('total_urls', 0)}")
    print(f"提取的文件名数: {test_rumor_url_stats.get('extracted_filenames', 0)}")
    print(f"缺失图片数: {test_rumor_url_stats.get('missing_count', 0)}")
    print(f"缺失比例: {test_rumor_url_stats.get('missing_percentage', 0)}%")
    
    print("\n===== 检查测试集非谣言推文中的图片URL =====")
    test_nonrumor_tweet_file = os.path.join(base_dir, "tweets", "test_nonrumor.txt")
    test_nonrumor_url_stats = check_tweet_image_urls(test_nonrumor_tweet_file, nonrumor_dir)
    print(f"总URL数: {test_nonrumor_url_stats.get('total_urls', 0)}")
    print(f"提取的文件名数: {test_nonrumor_url_stats.get('extracted_filenames', 0)}")
    print(f"缺失图片数: {test_nonrumor_url_stats.get('missing_count', 0)}")
    print(f"缺失比例: {test_nonrumor_url_stats.get('missing_percentage', 0)}%")

if __name__ == "__main__":
    main()
