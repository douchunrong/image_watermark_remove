"""
增强版损失函数 - 专门优化颜色保留和细节恢复
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from perceptual_loss import VGGPerceptualLoss


class ColorLoss(nn.Module):
    """颜色损失 - 保留图像的颜色信息"""
    
    def __init__(self):
        super(ColorLoss, self).__init__()
    
    def forward(self, x, y):
        """
        计算颜色损失（使用Lab颜色空间）
        
        参数:
            x: 生成的图像, 范围 [-1, 1]
            y: 目标图像, 范围 [-1, 1]
            
        返回:
            颜色损失值
        """
        # 将图像从 [-1, 1] 转换到 [0, 1]
        x = (x + 1.0) / 2.0
        y = (y + 1.0) / 2.0
        
        # 计算RGB通道的L1损失
        loss = F.l1_loss(x, y)
        
        return loss


class TextureLoss(nn.Module):
    """纹理损失 - 保留图像的纹理细节"""
    
    def __init__(self):
        super(TextureLoss, self).__init__()
        
        # 使用高斯差分来提取纹理信息
        self.register_buffer('gaussian_kernel', self._create_gaussian_kernel(kernel_size=5, sigma=1.0))
    
    def _create_gaussian_kernel(self, kernel_size, sigma):
        """创建高斯核"""
        coords = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        g = g.view(1, 1, kernel_size, 1) * g.view(1, 1, 1, kernel_size)
        return g
    
    def forward(self, x, y):
        """
        计算纹理损失
        
        参数:
            x: 生成的图像
            y: 目标图像
            
        返回:
            纹理损失值
        """
        # 将图像从 [-1, 1] 转换到 [0, 1]
        x = (x + 1.0) / 2.0
        y = (y + 1.0) / 2.0
        
        # 计算梯度（边缘信息）
        x_grad_x = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        x_grad_y = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        
        y_grad_x = torch.abs(y[:, :, :, 1:] - y[:, :, :, :-1])
        y_grad_y = torch.abs(y[:, :, 1:, :] - y[:, :, :-1, :])
        
        # 计算梯度的L1损失
        loss = F.l1_loss(x_grad_x, y_grad_x) + F.l1_loss(x_grad_y, y_grad_y)
        
        return loss


class EnhancedLoss(nn.Module):
    """
    增强版组合损失函数
    专门优化颜色保留和细节恢复
    """
    
    def __init__(self, l1_lambda=100.0, perceptual_lambda=20.0, 
                 color_lambda=10.0, texture_lambda=5.0, vgg_weights_path=None):
        """
        初始化增强版损失
        
        参数:
            l1_lambda: L1损失的权重
            perceptual_lambda: 感知损失的权重
            color_lambda: 颜色损失的权重
            texture_lambda: 纹理损失的权重
            vgg_weights_path: VGG模型权重文件路径
        """
        super(EnhancedLoss, self).__init__()
        
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = VGGPerceptualLoss(
            feature_layers=[3, 8, 15, 22],
            weights=[1.0, 1.0, 1.0, 1.0],
            vgg_weights_path=vgg_weights_path
        )
        self.color_loss = ColorLoss()
        self.texture_loss = TextureLoss()
        
        self.l1_lambda = l1_lambda
        self.perceptual_lambda = perceptual_lambda
        self.color_lambda = color_lambda
        self.texture_lambda = texture_lambda
    
    def forward(self, x, y):
        """
        计算增强版组合损失
        
        参数:
            x: 生成的图像
            y: 目标图像
            
        返回:
            总损失值, L1损失, 感知损失, 颜色损失, 纹理损失
        """
        # 确保VGG特征提取器在正确的设备上
        device = x.device
        self.perceptual_loss.feature_extractor = self.perceptual_loss.feature_extractor.to(device)
        
        # 计算各项损失
        l1 = self.l1_loss(x, y)
        perceptual = self.perceptual_loss(x, y)
        color = self.color_loss(x, y)
        texture = self.texture_loss(x, y)
        
        # 组合损失
        total_loss = (self.l1_lambda * l1 + 
                     self.perceptual_lambda * perceptual + 
                     self.color_lambda * color + 
                     self.texture_lambda * texture)
        
        return total_loss, l1, perceptual, color, texture
