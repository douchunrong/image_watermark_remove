# Pix2PixHD Conversion Guide

## 从Pix2Pix转换到Pix2PixHD

### 主要修改点

#### 1. 生成器模型（generator_model.py）

- **原Pix2Pix**：采用U-Net结构，包含跳连接
- **新Pix2PixHD**：采用Coarse-to-Fine两级生成器结构

- **Coarse Generator (G1)**：先将输入下采样到1/4分辨率，通过9个残差块，再上采样到原始分辨率
- **Fine Generator (G2)**：以原始分辨率输入（原始输入图像与G1输出的拼接），进一步优化图像细节
- **残差块**：使用ResidualBlock类替代原有的U-Net跳连接，在粗生成器中使用9个

#### 2. 判别器模型（discriminator_model.py）

- **原Pix2Pix**：单一判别器，PatchGAN结构
- **新Pix2PixHD**：多尺度判别器（默认3个），每个判别器处理不同分辨率

- **单尺度判别器类**：SingleDiscriminator实现单判别器结构
- **多尺度判别器**：Discriminator类包含3个SingleDiscriminator，平均池化后处理降采样图像
- **判别器输出**：对每个尺度的图像分别计算判别损失，并将结果平均

#### 3. 训练脚本（train.py）

- 判别器损失：平均每个尺度的判别损失结果
- 生成器损失：同时使用粗生成和细生成两个输出，分别计算L1损失
- 损失计算：对抗损失和L1损失的计算调整为适应多尺度输出

## 模型使用示例

```python
import torch
from generator_model import Generator
from discriminator_model import Discriminator

# 初始化模型
gen = Generator(in_channels=3, coarse_out_channels=3, fine_out_channels=3).to(DEVICE)
disc = Discriminator(num_discriminators=3).to(DEVICE)

# 训练循环示例
# 详细实现参考train.py
```

## 数据集格式

- 输入图像和目标图像需分别存储在两个不同文件夹
- 图像名称必须匹配，便于数据加载

## 训练参数调整建议

- 初始学习率设置为0.0002
- 建议使用Adam优化器（默认beta1=0.5，beta2=0.999）
- 对于高分辨率图像（如2048x1024），建议使用更大的批量大小
- 训练时可适当调整L1损失的权重（L1_LAMBDA），默认值100

## 注意事项

1. 确保输入分辨率是4的倍数，以适应下采样和上采样步骤
2. 对于显存有限的设备，可能需要调整图像分辨率或批量大小
3. 高分辨率图像需要更长的训练时间才能获得较好的效果
4. 建议使用混合精度训练以提高效率
