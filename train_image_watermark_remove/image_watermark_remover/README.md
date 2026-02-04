# Image Watermark Remover

一个基于Pix2Pix GAN的深度学习模型，用于自动去除图片上的水印。

## 目录

- [项目介绍](#项目介绍)
- [技术实现](#技术实现)
- [快速开始](#快速开始)
  - [环境准备](#环境准备)
  - [数据准备](#数据准备)
  - [训练模型](#训练模型)
  - [测试模型](#测试模型)
- [自定义数据](#自定义数据)
  - [已有原图和水印图](#已有原图和水印图)
  - [使用自动水印生成](#使用自动水印生成)
- [文件结构](#文件结构)
- [模型架构](#模型架构)
- [训练结果](#训练结果)
- [常见问题](#常见问题)
- [许可证](#许可证)

## 项目介绍

本项目利用Pix2Pix GAN架构，实现了自动去除图片水印的功能。通过训练模型学习水印的特征，能够有效地去除图片上的水印，恢复原始图片的细节和色彩。

主要特点：
- 使用Pix2Pix GAN实现水印去除
- 支持标准U-Net和轻量级U-Net两种生成器架构
- 采用增强损失函数（L1 + GAN + 感知 + 颜色 + 纹理）保证输出质量
- 模型大小从2.4GB优化到22MB，大幅提升推理速度
- 支持多种水印类型和位置
- 提供自动数据准备和训练流程
- 包含测试和验证功能

## 技术实现

- **框架**: PyTorch
- **模型架构**: Pix2Pix GAN
- **生成器**: U-Net架构 / 轻量级U-Net架构（可选）
- **判别器**: PatchGAN架构
- **损失函数**: L1损失 + GAN损失 + 感知损失 + 颜色损失 + 纹理损失

## 快速开始

### 环境准备

1. 克隆项目到本地
```bash
git clone https://github.com/your-repo/image_watermark_remover.git
cd image_watermark_remover
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

### 数据准备

项目提供了三种数据准备方式：
#### 方式0: 自己生成

```shell
# 生成
python code/mock/create_train_data.py --num 100 --angle 15 --density 0.8 --font-size 12
# 合并
python code/combine_images.py --original-dir ./data/clean --watermarked-dir ./data/watermarked_images --train-output ./data/train_data

python combine_images.py --original-dir ../data/original_images --watermarked-dir ../data/watermarked_images
```
#### 方式1：使用项目提供的数据

项目中已包含一些示例数据，存放在以下目录：
- `data/train_data/`: 训练数据
- `data/val_data/`: 验证数据
- `data/original_images/`: 原始无水印图片
- `data/watermarked_images/`: 带水印图片

#### 方式2：自动生成训练数据

你可以使用`data_collection.py`自动下载图片并添加随机水印：

```bash
cd code
python data_collection.py
```

这将从Unsplash数据集下载图片并自动生成训练数据。

### 训练模型

运行训练脚本开始训练：

```bash
cd code && python train.py
```

训练过程中，每个epoch会保存模型检查点到`code/checkpoints/`目录。

**训练配置**：
- 可以在`settings.py`文件中调整训练参数
- 支持通过`USE_LIGHTWEIGHT_GENERATOR`参数选择使用轻量级生成器
- 支持通过`USE_ENHANCED_LOSS`参数选择使用增强损失函数

### 测试模型

使用训练好的模型去除水印：

```bash
cd code
python test.py
```

测试结果将保存到`evaluation/`目录。

**测试配置**：
- 测试脚本会根据`settings.py`中的配置自动选择对应的模型架构
- 确保`CHECKPOINT_GEN`参数指向正确的模型检查点文件

## 自定义数据

### 已有原图和水印图

如果你已经有分开的原图和带水印的图片，可以使用`combine_images.py`将它们合并为训练数据格式：

```bash
cd code
python combine_images.py --original-dir ../data/original_images --watermarked-dir ../data/watermarked_images
```

参数说明：
- `--original-dir`: 包含无水印原始图片的目录
- `--watermarked-dir`: 包含带水印图片的目录（文件名需与原图一一对应）
- `--train-output`: 合并后的训练图片保存目录（默认：`../data/train_data/`）
- `--val-output`: 合并后的验证图片保存目录（默认：`../data/val_data/`）
- `--split-ratio`: 训练集与验证集的划分比例（默认：0.8，即80%用于训练，20%用于验证）

示例：
```bash
# 使用默认参数（80%训练，20%验证）
python combine_images.py --original-dir ../data/original_images --watermarked-dir ../data/watermarked_images

# 自定义划分比例（70%训练，30%验证）
python combine_images.py --original-dir ../data/original_images --watermarked-dir ../data/watermarked_images --split-ratio 0.7

# 自定义输出目录
python combine_images.py --original-dir ../data/original_images --watermarked-dir ../data/watermarked_images --train-output ../data/train_data --val-output ../data/val_data
```

### 使用自动水印生成

如果你只有原图而没有带水印的图片，可以使用`data_collection.py`自动生成水印图片：

```bash
cd code
python data_collection.py --original-dir /path/to/original/images
```

## 文件结构

```
image_watermark_remover/
├── README.md              # 项目说明文档
├── LICENSE               # 许可证
├── requirements.txt      # 依赖列表
├── code/                 # 源代码目录
│   ├── checkpoints/      # 模型检查点保存目录
│   ├── mock/             # 模拟数据生成目录
│   │   └── create_train_data.py # 训练数据生成脚本
│   ├── data_collection.py# 数据收集脚本
│   ├── dataset.py        # 数据集类定义
│   ├── discriminator_model.py # 判别器模型
│   ├── enhanced_loss.py  # 增强损失函数
│   ├── generator_model.py # 生成器模型
│   ├── lightweight_generator.py # 轻量级生成器模型
│   ├── perceptual_loss.py # 感知损失函数
│   ├── settings.py       # 配置文件
│   ├── test.py           # 测试脚本
│   ├── test_generator.py # 生成器测试脚本
│   ├── train.py          # 训练脚本
│   ├── utilities.py      # 实用工具函数
│   └── combine_images.py # 自定义数据合并脚本
├── data/                 # 数据目录
│   ├── clean/            # 干净的原始图片
│   ├── original_images/  # 原始无水印图片
│   ├── test/             # 测试数据
│   ├── train_data/       # 训练数据
│   ├── val_data/         # 验证数据
│   ├── watermarked_images/ # 带水印图片
│   └── unsplash_dataset/ # Unsplash数据集
└── evaluation/           # 评估结果目录
```

## 模型架构

### 生成器

项目提供两种生成器架构：

**1. 标准U-Net架构**
- 编码器：5个卷积层，用于提取特征
- 解码器：5个上采样层，用于重建图像
- 跳跃连接：将编码器和解码器对应层连接，保留细节信息

**2. 轻量级U-Net架构**
- 使用深度可分离卷积（Depthwise Separable Convolution）减少参数量
- 参数量从54M减少到5.8M，模型大小从2.4GB减少到22MB
- 保持U-Net的基本结构，但通过轻量化设计提高推理速度

### 判别器

采用PatchGAN架构，输出一个NxN的矩阵，每个元素表示输入图像中对应块为真或假的概率。

## 训练结果

训练完成后，可以查看`evaluation/`目录下的结果：

- `input_image_*.png`: 带水印的输入图片
- `generated_image_*.png`: 模型去除水印后的图片
- `target_image_*.png`: 原始无水印图片（用于比较）

## 常见问题

### Q: 如何提高去水印效果？

A:
- 增加训练样本数量（建议至少300张）
- 增加训练epoch数
- 调整学习率和批大小等超参数
- 尝试不同的水印生成方式
- 启用增强损失函数（设置`USE_ENHANCED_LOSS = True`）

### Q: 为什么训练结果不好？

A:
- 训练样本数量不足
- 样本质量不佳（水印不明显或多样化）
- 训练轮数不够
- 模型参数设置不当
- 未启用增强损失函数

### Q: 如何调整训练参数？

A: 修改`settings.py`文件中的配置参数，包括学习率、批大小、训练轮数等。

### Q: 如何切换使用轻量级生成器？

A: 在`settings.py`文件中设置`USE_LIGHTWEIGHT_GENERATOR = True`，并确保使用对应的模型检查点。

### Q: 为什么加载模型时出现架构不匹配错误？

A:
- 确保`USE_LIGHTWEIGHT_GENERATOR`参数设置与模型检查点的架构一致
- 轻量级生成器的检查点文件通常命名为`gen_epoch_*.pth.tar`

## 许可证

MIT License - 查看LICENSE文件了解详情

## 作者

你的名字 <your.email@example.com>