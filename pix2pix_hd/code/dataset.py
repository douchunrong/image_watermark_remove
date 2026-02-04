"""
这个模块包含了用于创建训练数据集的类。
"""

import os
import sys
import numpy as np
import torch
from PIL import Image
import albumentations as A
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image

import settings


class WatermarkDataset(Dataset):
    def __init__(self, root_directory) -> None:
        """使用指定的根目录初始化WatermarkDataset。"""
        self.root_directory = root_directory
        self.list_files = os.listdir(self.root_directory)
    
    def __len__(self) -> int:
        """返回数据集中文件的数量。"""
        return len(self.list_files)
    
    def __getitem__(self, index: int) -> tuple:
        """获取一个图像并将其分割为两个部分。一个是输入图像，另一个是目标图像。

        Args:
            index (int): 图像列表中当前图像的索引。

        Returns:
            tuple: 两个数组组成的元组。第一个是输入图像，第二个是目标图像。
        """
        image_file = self.list_files[index]
        image_path = os.path.join(self.root_directory, image_file)
        
        # 安全加载图像
        try:
            image_object = Image.open(image_path).convert('RGB')
            image = np.array(image_object)
            
            # 确保图像尺寸至少为2x2
            if image.shape[0] < 2 or image.shape[1] < 2:
                raise ValueError(f"图像尺寸过小: {image.shape}")
            
            # 沿宽度方向的中心点，用于将图像分割为两部分。
            center_width = int(image.shape[1] / 2)
            
            # 将图像分割为两部分。输入图像和目标图像。
            input_image = image[:, center_width:, :]
            target_image = image[:, :center_width, :]

            # 对输入和目标图像应用相同的变换
            augmented = settings.both_transform(image=input_image, mask=target_image)
            input_image = augmented['image']
            target_image = augmented['mask']

            # 仅对输入图像应用变换
            input_image = settings.transform_only_input(image=input_image)['image']
            target_image = settings.transform_only_mask(image=target_image)['image']
            
            return input_image, target_image
        except Exception as e:
            print(f"加载图像 {image_file} 时出错: {e}")
            # 返回一个默认的零张量作为错误处理
            return torch.zeros(3, 1024, 1024), torch.zeros(3, 1024, 1024)
    
    
if __name__ == "__main__":
    dataset = WatermarkDataset(settings.TRAINING_DATA_DIRECTORY + "/")
    loader = DataLoader(dataset, batch_size=5)
    for x, y, in loader:
        print(x.shape)
        # 对图像进行反归一化
        x = x * 0.5 + 0.5
        y = y * 0.5 + 0.5
        save_image(x, "x.png")
        save_image(y, "y.png")
        
        sys.exit()