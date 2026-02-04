"""
这个模块包含了用于生成图像的pix2pixHD判别器模型。
模型的架构参考了NVIDIA pix2pixHD论文。
"""

import torch
import torch.nn as nn


class CNNBlock(nn.Module):
    """CNN块，用于判别器构建"""
    def __init__(self, in_channels, out_channels, stride):
        super(CNNBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=False, padding_mode="reflect"),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2),
        )
    
    def forward(self, x):
        return self.conv(x)


class SingleDiscriminator(nn.Module):
    """单尺度判别器，用于Pix2PixHD多尺度判别器结构"""
    def __init__(self, in_channels=3, features=[64, 128, 256, 512]):
        super().__init__()
        layers = []
        # 初始卷积
        layers.append(nn.Sequential(
            nn.Conv2d(in_channels*2, features[0], 4, 2, 1, padding_mode="reflect"),
            nn.LeakyReLU(0.2),
        ))
        
        in_channels = features[0]
        for feature in features[1:]:
            layers.append(CNNBlock(in_channels, feature, stride=1 if feature == features[-1] else 2))
            in_channels = feature
        
        # 最终卷积输出
        layers.append(nn.Conv2d(in_channels, 1, 4, 1, 1, padding_mode="reflect"))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x, y):
        # x = 输入图像
        # y = 生成/目标图像
        x = torch.cat([x, y], dim=1)   # channel-wise 拼接
        return self.model(x)


class Discriminator(nn.Module):
    """Pix2PixHD多尺度判别器"""
    def __init__(self, num_discriminators=3, in_channels=3, features=[64, 128, 256, 512]):
        super().__init__()
        self.num_discriminators = num_discriminators
        self.discriminators = nn.ModuleList()
        
        for _ in range(num_discriminators):
            self.discriminators.append(SingleDiscriminator(in_channels=in_channels, features=features))
        
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)
        
    def forward(self, x, y):
        outputs = []
        for disc in self.discriminators:
            outputs.append(disc(x, y))
            x = self.downsample(x)
            y = self.downsample(y)
        return outputs
    