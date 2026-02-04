"""
轻量级生成器模型 - 用于水印去除
采用更高效的架构设计，大幅减少参数量
"""

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积 - 大幅减少参数量"""
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding, 
            groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 1, 1, 0, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.2)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class DepthwiseSeparableConvTranspose(nn.Module):
    """深度可分离转置卷积"""
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1):
        super().__init__()
        self.depthwise = nn.ConvTranspose2d(
            in_channels, in_channels, kernel_size, stride, padding,
            groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 1, 1, 0, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class LightweightBlock(nn.Module):
    """轻量级块 - 使用深度可分离卷积"""
    def __init__(self, in_channels, out_channels, down=True, use_dropout=False):
        super().__init__()
        if down:
            self.conv = DepthwiseSeparableConv(in_channels, out_channels)
        else:
            self.conv = DepthwiseSeparableConvTranspose(in_channels, out_channels)
        
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.conv(x)
        return self.dropout(x) if self.use_dropout else x


class LightweightGenerator(nn.Module):
    """
    轻量级生成器 - 专为水印去除任务优化
    
    改进：
    1. 使用深度可分离卷积，参数量减少约8倍
    2. 减少下采样层数（从7层减少到5层）
    3. 使用更少的特征通道
    4. 优化跳跃连接，减少内存占用
    """
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        
        self.initial_down = nn.Sequential(
            nn.Conv2d(in_channels, features, 4, 2, 1, padding_mode="reflect"),
            nn.LeakyReLU(0.2),
        )
        
        self.down1 = LightweightBlock(features, features*2, down=True, use_dropout=False)
        self.down2 = LightweightBlock(features*2, features*4, down=True, use_dropout=False)
        self.down3 = LightweightBlock(features*4, features*8, down=True, use_dropout=False)
        self.down4 = LightweightBlock(features*8, features*8, down=True, use_dropout=False)
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features*8, features*8, 4, 2, 1, padding_mode="reflect"),
            nn.ReLU(),
        )
        
        self.up1 = LightweightBlock(features*8, features*8, down=False, use_dropout=True)
        self.up2 = LightweightBlock(features*8*2, features*8, down=False, use_dropout=True)
        self.up3 = LightweightBlock(features*8*2, features*4, down=False, use_dropout=False)
        self.up4 = LightweightBlock(features*4*2, features*2, down=False, use_dropout=False)
        self.up5 = LightweightBlock(features*2*2, features, down=False, use_dropout=False)
        
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(features*2, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )
        
    def forward(self, x):
        d1 = self.initial_down(x)
        d2 = self.down1(d1)
        d3 = self.down2(d2)
        d4 = self.down3(d3)
        d5 = self.down4(d4)
        bottleneck = self.bottleneck(d5)
        
        up1 = self.up1(bottleneck)
        up2 = self.up2(torch.cat([up1, d5], dim=1))
        up3 = self.up3(torch.cat([up2, d4], dim=1))
        up4 = self.up4(torch.cat([up3, d3], dim=1))
        up5 = self.up5(torch.cat([up4, d2], dim=1))
        
        return self.final_up(torch.cat([up5, d1], dim=1))


def test_generator():
    """测试生成器"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    gen = LightweightGenerator(in_channels=3, features=64).to(device)
    
    x = torch.randn((1, 3, 256, 256)).to(device)
    print(f"输入形状: {x.shape}")
    
    y = gen(x)
    print(f"输出形状: {y.shape}")
    
    total_params = sum(p.numel() for p in gen.parameters())
    print(f"总参数量: {total_params:,}")
    print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    test_generator()
