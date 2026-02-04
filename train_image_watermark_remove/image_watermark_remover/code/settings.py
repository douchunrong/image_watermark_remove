"""
这个模块包含了项目中使用的所有设置和配置。
"""

import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


# 目录和文件位置
import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.checkpoint import checkpoint
BASE_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGINAL_IMAGE_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'clean')
WATERMARKED_IMAGE_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'watermarked_images')
TRAINING_DATA_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'train_data')
VAL_DATA_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'val_data')
CHECKPOINT_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')
EVALUATION_DIRECTORY = os.path.join(BASE_DIRECTORY, 'evaluation')
CHECKPOINT_DISC = os.path.join(CHECKPOINT_DIRECTORY, 'disc.pth.tar')
CHECKPOINT_GEN = os.path.join(CHECKPOINT_DIRECTORY, 'gen_epoch_400.pth.tar')

# 图像下载设置
TOTAL_NUM_OF_IMAGES = 16_707

# 图片保存质量设置
USE_DEFAULT_IMAGE_COMPRESSION = False  # 是否使用默认压缩格式，True则使用torchvision默认设置，False则使用高质量PNG格式
IMAGE_QUALITY = 90  # 仅当USE_DEFAULT_IMAGE_COMPRESSION=False时生效，设置PNG图像质量（0-100）
OPTIPNG_OPTIMIZATION_LEVEL = 3  # 仅当USE_DEFAULT_IMAGE_COMPRESSION=False时生效，设置optipng优化级别（0-7，3表示中等优化）
PNG_COMPRESS_LEVEL = 5  # PNG压缩级别（1-9，5表示较好压缩，平衡文件大小和质量，目标约1MB）

# 图片后处理设置
ENABLE_IMAGE_ENHANCE = True  # 启用图片增强以解决黑白色问题
CONTRAST_ENHANCE_RATIO = 1.5  # 增加对比度增强比例，提高文字清晰度
BRIGHTNESS_ENHANCE_RATIO = 1.2  # 增加亮度增强比例，改善背景文字可见性
ENABLE_IMAGE_SHARPEN = True  # 是否启用图片锐化
SHARPEN_RATIO = 3.0  # 大幅增加锐化比例，提高文字边缘清晰度

# VGG模型设置（用于感知损失）
VGG_WEIGHTS_PATH = os.path.join(CHECKPOINT_DIRECTORY, 'vgg16-397923af.pth')  # VGG模型权重文件路径（如果为None，则从官方下载）
# 示例：VGG_WEIGHTS_PATH = '/path/to/vgg16-397923af.pth'
# 下载地址：https://download.pytorch.org/models/vgg16-397923af.pth
# 默认缓存位置：~/.cache/torch/hub/checkpoints/vgg16-397923af.pth

# 训练设备配置
# 支持 CUDA (NVIDIA GPU)、MPS (Apple Silicon) 和 CPU
try:
    # 检查是否支持 MPS (Apple Silicon)
    if torch.backends.mps.is_available():
        DEVICE = 'mps'
    elif torch.cuda.is_available():
        DEVICE = 'cuda'
    else:
        DEVICE = 'cpu'
except AttributeError:
    # 旧版本PyTorch可能不支持MPS
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 模型配置
LEARNING_RATE = 1e-4 # 生成器学习率
DISCRIMINATOR_LEARNING_RATE = 1e-4  # 判别器学习率，与生成器保持 1:1 比例，避免判别器过弱
BATCH_SIZE = 32  # 降低batch size以减少GPU内存占用
NUM_EPOCHS = 500  # 大幅增加训练轮数以确保模型充分学习颜色信息
SAVE_CHECKPOINT_EVERY_EPOCH = 20  # 每50轮保存一次，更频繁地保存模型
NUM_WORKERS = 4  # 降低worker数量以减少内存占用
CHANNELS_IMG = 3
L1_LAMBDA = 150  # 增加L1损失权重，提高像素级重建质量
PERCEPTUAL_LAMBDA = 30  # 提高感知损失权重，更好地保留纹理、颜色和细节
COLOR_LAMBDA = 15  # 增加颜色损失权重，保留图像颜色信息
TEXTURE_LAMBDA = 10  # 增加纹理损失权重，保留图像纹理细节
USE_ENHANCED_LOSS = True  # 使用增强版损失函数（包含颜色和纹理损失）
LAMBDA_GP = 10
GENERATOR_FEATURES = 64  # 特征通道数
USE_LIGHTWEIGHT_GENERATOR = True  # 使用轻量级生成器（深度可分离卷积）

# 学习率调度器配置
# 可选值: 'reduce_on_plateau', 'step', 'exponential', 'cosine', 'linear'
# reduce_on_plateau 学习率调度器，当验证损失不再改善时，学习率衰减
# step 阶梯式衰减
# exponential 指数衰减
# cosine 余弦退火衰减
# linear 线性衰减
LR_SCHEDULER_TYPE = 'reduce_on_plateau'

# StepLR 参数
STEP_SIZE = 100  # 每100轮衰减一次
GAMMA = 0.5  # 衰减因子

# ExponentialLR 参数
EXP_GAMMA = 0.999  # 指数衰减因子

# CosineAnnealingLR 参数
COSINE_T_MAX = 100  # 余弦周期
COSINE_ETA_MIN = 1e-7  # 最小学习率

# LinearLR 参数
LINEAR_START_FACTOR = 1.0  # 起始因子
LINEAR_END_FACTOR = 0.1  # 结束因子
LINEAR_TOTAL_ITERS = 1000  # 总迭代次数

# 早停机制配置
EARLY_STOPPING_ENABLED = True  # 是否启用早停机制
EARLY_STOPPING_PATIENCE = 200  # 早停耐心值，即多少轮没有改善就停止（从 100 增加到 200）
EARLY_STOPPING_DELTA = 1e-4  # 损失改善的最小幅度，小于此值不认为是改善
EARLY_STOPPING_MONITOR = 'l1_loss'  # 监控指标：'gen_loss'（生成器总损失）或 'l1_loss'（L1 损失）

# 标签平滑配置
LABEL_SMOOTHING = 0.1  # 标签平滑系数，防止判别器过度自信

# WGAN-GP 配置
USE_WGAN_GP = True  # 是否使用 WGAN-GP
LAMBDA_GP = 10  # 梯度惩罚系数
CRITIC_ITERATIONS = 3  # 判别器（Critic）更新次数，WGAN-GP 通常需要更多更新

# 判别器更新频率（仅用于标准 GAN）
DISCRIMINATOR_UPDATE_FREQ = 2  # 每更新2次生成器才更新1次判别器

# 模型保存/加载配置
LOAD_MODEL = False  # 从头开始训练，使用新的轻量级生成器
SAVE_MODEL = True
OVERWRITE_CHECKPOINTS = False  # 如果为True：覆盖相同的文件 (gen.pth.tar, disc.pth.tar)
                               # 如果为False：每个epoch单独保存文件 (gen_epoch_5.pth.tar, disc_epoch_5.pth.tar) 并保留最新版本

# 图像增强
# both_transform 对两个图像应用相同的变换（如resize）
# 我们需要确保水平翻转也应用于两个图像
both_transform = A.Compose(
    [A.Resize(width=512, height=512), A.HorizontalFlip(p=0.5)], additional_targets={"mask": "image"}
)

# 仅对输入图像应用颜色抖动，并进行归一化和转张量
transform_only_input = A.Compose(
    [A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
     ToTensorV2(),]
)

transform_only_mask = A.Compose(
    [A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
     ToTensorV2()]
)