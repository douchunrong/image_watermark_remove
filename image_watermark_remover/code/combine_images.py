#!/usr/bin/env python3
"""
这个模块接收原始图像和水印图像，并将它们合并为一张训练数据图片。两张图片分别是无水印原始图与带有水印的同款图片。

注意：
- 原始图像（无水印）和水印图像文件名需相同，以便正确匹配
- 原始图像需指定输入目录
- 水印图像需指定输入目录
- 合并后的数据图片将按比例划分为训练集和验证集，分别保存至指定目录
- 本脚本可以自动将数据拆分为训练集和验证集
"""

import os
from PIL import Image
import argparse
import settings
import random


def combine_images(original_image_path: str, watermarked_image_path: str, output_path: str) -> None:
    """
    将原始图片和带水印图片合并为一张训练数据图片，两张图片水平排列。新图片保存到指定输出路径。
    
    参数：
        original_image_path (str): 原始无水印图片的路径
        watermarked_image_path (str): 带水印图片的路径
        output_path (str): 保存合并后图片的路径
    """
    try:
        # 打开两张图片
        original_image = Image.open(original_image_path).convert('RGB')
        watermarked_image = Image.open(watermarked_image_path).convert('RGB')
        
        # 确保两张图片尺寸一致
        if original_image.size != watermarked_image.size:
            print(f"警告：图片尺寸不匹配 {os.path.basename(original_image_path)}。正在调整带水印图片尺寸以匹配原始图片。")
            watermarked_image = watermarked_image.resize(original_image.size)
        
        # 创建新的合并图像
        combined_width = original_image.width + watermarked_image.width
        combined_height = max(original_image.height, watermarked_image.height)
        
        combined_image = Image.new('RGB', (combined_width, combined_height))
        
        # 粘贴两张图片
        combined_image.paste(original_image, (0, 0))
        combined_image.paste(watermarked_image, (original_image.width, 0))
        
        # 保存合并后的图片
        combined_image.save(output_path)
        print(f"成功创建：{output_path}")
        
    except Exception as e:
        print(f"合并 {os.path.basename(original_image_path)} 时出错：{str(e)}")


def process_directory(original_dir: str, watermarked_dir: str, train_output_dir: str, val_output_dir: str, split_ratio: float = 0.8) -> None:
    """
    处理目录中所有图片，将原始图像与对应的带水印图像合并，然后按比例保存合并后的训练和验证数据图片。
    
    步骤：
        1. 获取原始图片目录下的所有图片文件名
        2. 随机打乱文件列表并按比例拆分训练集和验证集
        3. 遍历每个文件，调用combine_images函数进行图片合并并保存
    
    假设原始图片和带水印图片的文件名匹配（例如，"image1.jpg" 和 "image1.jpg"）。
    
    参数：
        original_dir (str): 原始图片目录
        watermarked_dir (str): 带水印图片目录
        train_output_dir (str): 保存训练集合并图片的目录
        val_output_dir (str): 保存验证集合并图片的目录
        split_ratio (float): 用于训练的数据比例（默认：0.8）
    """
    # 如果输出目录不存在，则创建它们
    os.makedirs(train_output_dir, exist_ok=True)
    os.makedirs(val_output_dir, exist_ok=True)
    
    # 获取文件列表
    original_files = [f for f in os.listdir(original_dir) if os.path.isfile(os.path.join(original_dir, f))]
    
    # 随机打乱文件以进行分割
    random.shuffle(original_files)
    
    # 将文件分为训练集和验证集
    split_index = int(len(original_files) * split_ratio)
    train_files = original_files[:split_index]
    val_files = original_files[split_index:]
    
    print(f"将 {len(original_files)} 张图片分割为 {len(train_files)} 张训练图片和 {len(val_files)} 张验证图片。")
    
    # 处理训练图片
    print("\n正在处理训练图片：")
    for original_file in train_files:
        original_path = os.path.join(original_dir, original_file)
        watermarked_path = os.path.join(watermarked_dir, original_file)
        
        if os.path.exists(watermarked_path):
            output_path = os.path.join(train_output_dir, original_file)
            combine_images(original_path, watermarked_path, output_path)
        else:
            print(f"警告：未找到 {original_file} 的对应带水印图片")
    
    # 处理验证图片
    print("\n正在处理验证图片：")
    for original_file in val_files:
        original_path = os.path.join(original_dir, original_file)
        watermarked_path = os.path.join(watermarked_dir, original_file)
        
        if os.path.exists(watermarked_path):
            output_path = os.path.join(val_output_dir, original_file)
            combine_images(original_path, watermarked_path, output_path)
        else:
            print(f"警告：未找到 {original_file} 的对应带水印图片")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='将原始图片和带水印图片合并为训练数据格式。')
    parser.add_argument('--original-dir', help='包含原始图片的目录', required=True)
    parser.add_argument('--watermarked-dir', help='包含带水印图片的目录', required=True)
    parser.add_argument('--train-output', help='保存训练集合并图片的目录', default=settings.TRAINING_DATA_DIRECTORY)
    parser.add_argument('--val-output', help='保存验证集合并图片的目录', default=settings.VAL_DATA_DIRECTORY)
    parser.add_argument('--split-ratio', help='用于训练的数据比例（默认：0.8）', type=float, default=0.8)
    
    args = parser.parse_args()
    
    process_directory(args.original_dir, args.watermarked_dir, args.train_output, args.val_output, args.split_ratio)
    print("\n图片合并完成！")