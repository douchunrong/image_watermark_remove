#!/usr/bin/env python3
"""
分析训练数据的结构和质量，确保模型是在正确的数据上训练的
"""

import os
import sys
import numpy as np
from PIL import Image

# 添加code目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'code'))
import settings

def analyze_training_data():
    """分析训练数据的结构和质量"""
    # 检查训练数据目录
    train_data_dir = settings.TRAINING_DATA_DIRECTORY
    if not os.path.exists(train_data_dir):
        print(f"训练数据目录不存在: {train_data_dir}")
        return
    
    # 获取训练数据文件列表
    train_files = [f for f in os.listdir(train_data_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not train_files:
        print(f"训练数据目录中没有图片文件: {train_data_dir}")
        return
    
    print(f"找到 {len(train_files)} 个训练数据文件")
    
    # 分析前5个文件
    for i, file_name in enumerate(train_files[:5]):
        file_path = os.path.join(train_data_dir, file_name)
        print(f"\n分析文件 {i+1}: {file_name}")
        
        # 加载图片
        try:
            img = Image.open(file_path).convert('RGB')
            img_array = np.array(img)
            
            print(f"  原始尺寸: {img.size}")
            print(f"  数组形状: {img_array.shape}")
            
            # 分割图像
            center_width = int(img_array.shape[1] / 2)
            left_half = img_array[:, :center_width, :]  # 左半部分（目标，无水印）
            right_half = img_array[:, center_width:, :]  # 右半部分（输入，有水印）
            
            print(f"  左半部分形状: {left_half.shape}")
            print(f"  右半部分形状: {right_half.shape}")
            
            # 检查像素值范围
            print(f"  左半部分像素范围: {left_half.min()} - {left_half.max()}")
            print(f"  右半部分像素范围: {right_half.min()} - {right_half.max()}")
            
            # 计算像素值统计信息
            print(f"  左半部分平均值: {np.mean(left_half):.2f}")
            print(f"  右半部分平均值: {np.mean(right_half):.2f}")
            print(f"  左半部分标准差: {np.std(left_half):.2f}")
            print(f"  右半部分标准差: {np.std(right_half):.2f}")
            
            # 检查左右半部分的差异
            diff = np.abs(left_half - right_half)
            print(f"  左右半部分差异平均值: {np.mean(diff):.2f}")
            print(f"  左右半部分差异最大值: {np.max(diff):.2f}")
            
            # 保存示例
            if i == 0:
                # 保存原始图像
                original_path = os.path.join(settings.BASE_DIRECTORY, 'data', 'original_sample.png')
                img.save(original_path)
                print(f"  原始图像已保存至: {original_path}")
                
                # 保存左半部分（无水印）
                left_img = Image.fromarray(left_half)
                left_path = os.path.join(settings.BASE_DIRECTORY, 'data', 'left_half_sample.png')
                left_img.save(left_path)
                print(f"  左半部分（无水印）已保存至: {left_path}")
                
                # 保存右半部分（有水印）
                right_img = Image.fromarray(right_half)
                right_path = os.path.join(settings.BASE_DIRECTORY, 'data', 'right_half_sample.png')
                right_img.save(right_path)
                print(f"  右半部分（有水印）已保存至: {right_path}")
                
        except Exception as e:
            print(f"  分析失败: {e}")

def check_training_data_balance():
    """检查训练数据的平衡性"""
    # 检查训练数据目录
    train_data_dir = settings.TRAINING_DATA_DIRECTORY
    if not os.path.exists(train_data_dir):
        print(f"训练数据目录不存在: {train_data_dir}")
        return
    
    # 获取训练数据文件列表
    train_files = [f for f in os.listdir(train_data_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not train_files:
        print(f"训练数据目录中没有图片文件: {train_data_dir}")
        return
    
    print(f"\n检查训练数据平衡性:")
    print(f"总训练文件数: {len(train_files)}")
    
    # 计算平均尺寸
    total_width = 0
    total_height = 0
    for file_name in train_files:
        file_path = os.path.join(train_data_dir, file_name)
        try:
            img = Image.open(file_path)
            total_width += img.width
            total_height += img.height
        except Exception as e:
            print(f"  无法打开文件 {file_name}: {e}")
    
    if train_files:
        avg_width = total_width / len(train_files)
        avg_height = total_height / len(train_files)
        print(f"平均图像尺寸: {avg_width:.2f} x {avg_height:.2f}")

if __name__ == "__main__":
    analyze_training_data()
    check_training_data_balance()
