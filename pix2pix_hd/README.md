# Image Watermark Remover

一个基于Pix2PixHD GAN的深度学习模型，用于自动去除图片上的水印。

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

本项目利用Pix2PixHD GAN架构，实现了自动去除图片水印的功能。通过训练模型学习水印的特征，能够有效地去除图片上的水印，恢复原始图片。

主要特点：
- 使用Pix2PixHD GAN实现水印去除
- 支持多种水印类型和位置
- 提供自动数据准备和训练流程
- 包含测试和验证功能

## 技术实现

- **框架**: PyTorch
- **模型架构**: Pix2PixHD GAN
- **生成器**: Coarse-to-Fine两级生成器结构
  - **基础通道数**: 48
  - **残差块数量**: 6个/级
  - **输出激活函数**: Tanh
- **判别器**: 多尺度判别器（默认3个）
- **损失函数**: L1损失 + GAN损失 + 边缘损失
- **训练优化**: 混合精度训练、梯度裁剪、学习率调度
- **硬件加速**: CUDA TF32加速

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

#### 训练数据格式

训练数据采用配对格式，每个训练样本包含：
- **输入图像**: 带水印的图片
- **目标图像**: 原始无水印图片

数据目录结构：
```
data/
├── train_data/      # 训练数据
│   ├── input/       # 带水印的输入图片
│   └── target/      # 原始无水印图片
├── val_data/        # 验证数据
│   ├── input/       # 带水印的输入图片
│   └── target/      # 原始无水印图片
├── original_images/ # 原始无水印图片
└── watermarked_images/ # 带水印图片
```

#### 方式0: 自己生成

```shell
# 生成带水印的图片
python code/mock/create_train_data.py --num 3000 --angle 15 --density 0.8 --font-size 12
# 合并为训练数据格式
python code/combine_images.py --original-dir ./data/clean --watermarked-dir ./data/watermarked_images --train-output ./data/train_data

# 或使用简化命令
python code/combine_images.py --original-dir ../data/original_images --watermarked-dir ../data/watermarked_images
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
cd code
python train.py
```

#### 训练参数说明

训练参数可在`settings.py`文件中调整：

- **学习率**: 默认8e-6，可根据训练稳定性调整
- **批量大小**: 默认6（GPU），可根据硬件内存调整
- **梯度累积步数**: 默认2，用于模拟更大批量大小
- **训练轮数**: 默认200轮
- **L1损失权重**: 默认80，控制生成图像与目标图像的相似度
- **边缘损失权重**: 默认30，增强文字边缘清晰度

#### 训练过程

训练过程中会执行以下操作：
1. 每轮保存模型检查点到`code/checkpoints/`目录
2. 每轮生成评估样本到`evaluation/`目录
3. 每50轮生成损失可视化图表
4. 自动调整学习率（基于验证损失）

#### 训练稳定性优化

模型采用以下技术提高训练稳定性：
- 混合精度训练（仅GPU）
- 梯度裁剪（max_norm=0.5）
- 学习率调度（ReduceLROnPlateau）
- 数值稳定性处理（防止NaN值）

### 测试模型

使用训练好的模型去除水印：

```bash
cd code
python test.py
```

测试结果将保存到`evaluation/`目录。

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
pix2pix_hd/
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
│   ├── generator_model.py # 生成器模型
│   ├── settings.py       # 配置文件
│   ├── test.py           # 测试脚本
│   ├── train.py          # 训练脚本
│   ├── utilities.py      # 实用工具函数
│   ├── combine_images.py # 自定义数据合并脚本
│   └── check_image_color.py # 图像颜色检查脚本
├── data/                 # 数据目录
│   ├── original_images/  # 原始无水印图片
│   ├── train_data/       # 训练数据
│   │   ├── input/        # 带水印的输入图片
│   │   └── target/       # 原始无水印图片
│   ├── val_data/         # 验证数据
│   │   ├── input/        # 带水印的输入图片
│   │   └── target/       # 原始无水印图片
│   ├── watermarked_images/ # 带水印图片
│   └── unsplash_dataset/ # Unsplash数据集
├── evaluation/           # 评估结果目录
└── metrics/              # 评估指标目录
```

## 模型架构

### 生成器

采用Coarse-to-Fine两级生成器结构：

#### 粗生成器 (G1)
- **输入处理**: 7x7卷积层，提取初始特征
- **下采样**: 2个卷积层，将特征图尺寸减半，通道数翻倍
- **特征提取**: 6个残差块，用于提取深层特征
- **上采样**: 2个转置卷积层，将特征图尺寸恢复，通道数减半
- **输出层**: 7x7卷积层 + Tanh激活函数，生成低分辨率图像

#### 精生成器 (G2)
- **输入处理**: 接收原始输入图像和粗生成器的输出，拼接后通过7x7卷积层
- **下采样**: 2个卷积层，将特征图尺寸减半，通道数翻倍
- **特征提取**: 6个残差块，用于提取深层特征
- **上采样**: 2个转置卷积层，将特征图尺寸恢复，通道数减半
- **输出层**: 7x7卷积层 + Tanh激活函数，生成高分辨率图像

### 判别器

采用多尺度判别器架构（默认3个判别器）：
- 每个判别器独立判断输入图像的真伪
- 输出多个尺度的判断结果，捕捉不同尺度的特征
- 损失函数综合所有判别器的输出，提高判别能力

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

### Q: 为什么训练结果不好？

A:
- 训练样本数量不足
- 样本质量不佳（水印不明显或多样化）
- 训练轮数不够
- 模型参数设置不当

### Q: 如何调整训练参数？

A: 修改`settings.py`文件中的配置参数，包括学习率、批大小、训练轮数等。

## 许可证

MIT License - 查看LICENSE文件了解详情

## 作者

你的名字 <your.email@example.com>