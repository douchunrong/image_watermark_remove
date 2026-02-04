"""
这个模块包含了用于生成图像的pix2pixHD生成器模型。
模型的架构参考了NVIDIA pix2pixHD论文。
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """残差块，用于生成器的下采样和上采样部分"""
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        return self.relu(out)


class CoarseGenerator(nn.Module):
    """粗生成器G1，用于生成低分辨率图像"""
    def __init__(self, in_channels=3, base_channels=64):
        super(CoarseGenerator, self).__init__()
        
        # 下采样
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, 1, 3, padding_mode="reflect"),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels*2, 3, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels*4, 3, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(inplace=True)
        )
        
        # 残差块 - 增加到6个以增强特征学习能力
        self.residual_blocks = nn.Sequential(
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
        )
        
        # 上采样
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*4, base_channels*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*2, base_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # 输出层
        self.final = nn.Sequential(
            nn.Conv2d(base_channels, 3, 7, 1, 3, padding_mode="reflect"),
            nn.Tanh()
        )
    
    def forward(self, x):
        out = self.initial(x)
        out = self.down1(out)
        out = self.down2(out)
        out = self.residual_blocks(out)
        out = self.up1(out)
        out = self.up2(out)
        out = self.final(out)
        return out


class FineGenerator(nn.Module):
    """精生成器G2，用于生成高分辨率图像"""
    def __init__(self, in_channels=6, base_channels=64):
        super(FineGenerator, self).__init__()
        
        # 下采样
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, 1, 3, padding_mode="reflect"),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels*2, 3, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels*4, 3, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(inplace=True)
        )
        
        # 残差块 - 增加到6个以增强特征学习能力
        self.residual_blocks = nn.Sequential(
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4, base_channels*4),
        )
        
        # 上采样
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*4, base_channels*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels*2, base_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # 输出层
        self.final = nn.Sequential(
            nn.Conv2d(base_channels, 3, 7, 1, 3, padding_mode="reflect"),
            nn.Tanh()
        )
    
    def forward(self, x, coarse_output):
        # 确保x和coarse_output尺寸匹配
        if x.shape[2] != coarse_output.shape[2] or x.shape[3] != coarse_output.shape[3]:
            # 使用插值调整coarse_output尺寸以匹配x
            coarse_output = torch.nn.functional.interpolate(
                coarse_output, 
                size=(x.shape[2], x.shape[3]), 
                mode='bilinear', 
                align_corners=False
            )
        
        combined = torch.cat([x, coarse_output], dim=1)
        out = self.initial(combined)
        out = self.down1(out)
        out = self.down2(out)
        out = self.residual_blocks(out)
        out = self.up1(out)
        out = self.up2(out)
        out = self.final(out)
        return out


class Generator(nn.Module):
    """pix2pixHD生成器，结合粗生成器和精生成器"""
    def __init__(self, in_channels=3):
        super(Generator, self).__init__()
        self.g1 = CoarseGenerator(in_channels=in_channels)
        self.g2 = FineGenerator(in_channels=in_channels*2)
    
    def forward(self, x):
        coarse_output = self.g1(x)
        # 确保x和coarse_output尺寸匹配
        if x.shape[2] != coarse_output.shape[2] or x.shape[3] != coarse_output.shape[3]:
            # 使用插值调整coarse_output尺寸以匹配x
            coarse_output = torch.nn.functional.interpolate(
                coarse_output, 
                size=(x.shape[2], x.shape[3]), 
                mode='bilinear', 
                align_corners=False
            )
        fine_output = self.g2(x, coarse_output)
        return coarse_output, fine_output
    