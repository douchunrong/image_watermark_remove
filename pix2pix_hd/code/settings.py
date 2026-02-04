"""
这个模块包含了项目中使用的所有设置和配置。
"""

import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


# 目录和文件位置
import os
BASE_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGINAL_IMAGE_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'original_images')
WATERMARKED_IMAGE_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'watermarked_images')
TRAINING_DATA_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'train_data')
VAL_DATA_DIRECTORY = os.path.join(BASE_DIRECTORY, 'data', 'val_data')
CHECKPOINT_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')
EVALUATION_DIRECTORY = os.path.join(BASE_DIRECTORY, 'evaluation')

# 检查点加载路径（设置为None表示从头开始训练）
# 如果你有预训练模型，将路径设置为相应的检查点文件
CHECKPOINT_DISC_LOAD = None  # 从头开始训练，不加载检查点
CHECKPOINT_GEN_LOAD = None  # 从头开始训练，不加载检查点

# 检查点保存路径
CHECKPOINT_DISC = os.path.join(CHECKPOINT_DIRECTORY, 'disc.pth.tar')
CHECKPOINT_GEN = os.path.join(CHECKPOINT_DIRECTORY, 'gen.pth.tar')

# 图像下载设置
TOTAL_NUM_OF_IMAGES = 16_707

# 图片保存质量设置
USE_DEFAULT_IMAGE_COMPRESSION = False  # 是否使用默认压缩格式，True则使用torchvision默认设置，False则使用高质量PNG格式
IMAGE_QUALITY = 90  # 仅当USE_DEFAULT_IMAGE_COMPRESSION=False时生效，设置PNG图像质量（0-100）
OPTIPNG_OPTIMIZATION_LEVEL = 6  # 仅当USE_DEFAULT_IMAGE_COMPRESSION=False时生效，设置optipng优化级别（0-7，0表示不优化）

# 训练设备配置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 模型配置
LEARNING_RATE = 1e-5  # 提高学习率，加快细节学习速度
# 根据设备类型调整批量大小
if torch.cuda.is_available():
    BATCH_SIZE = 6  # 调整批量大小，平衡稳定性和内存使用
    NUM_WORKERS = 4  # 调整GPU上的worker数量
    GRADIENT_ACCUMULATION_STEPS = 2  # 增加梯度累积步数，提高等效批量大小
else:
    BATCH_SIZE = 1  # CPU上的批次大小
    NUM_WORKERS = 0  # CPU上禁用多线程数据加载
    GRADIENT_ACCUMULATION_STEPS = 1  # CPU上禁用梯度累积
NUM_EPOCHS = 200  # 训练200轮
SAVE_CHECKPOINT_EVERY_EPOCH = 50  # 每50轮保存一次
CHANNELS_IMG = 3
L1_LAMBDA = 120  # 大幅提高L1损失权重，增强细节学习
LAMBDA_GP = 10
EDGE_LAMBDA = 60  # 大幅提高边缘损失权重，增强文字边缘清晰度
MODEL_NAME = "gen_epoch_200.pth.tar"  # 测试模型
# 推理优化配置
MAX_INFERENCE_RESOLUTION = (4096, 4096)  # 推理时的最大分辨率，大幅提高以支持大图
KEEP_ORIGINAL_SIZE = True  # 保持原始图片尺寸，不进行缩放

# 模型保存/加载配置
LOAD_MODEL = True
SAVE_MODEL = True
OVERWRITE_CHECKPOINTS = False  # 如果为True：覆盖相同的文件 (gen.pth.tar, disc.pth.tar)
                               # 如果为False：每个epoch单独保存文件 (gen_epoch_5.pth.tar, disc_epoch_5.pth.tar) 并保留最新版本

# 模型名称（测试使用的模型）
MODEL_NAME = "gen_epoch_100.pth.tar"  # 尝试使用不同的检查点

# 日志配置
LOGGING_ENABLED = True
LOG_FILE = os.path.join(BASE_DIRECTORY, 'training_log.txt')
LOG_LEVEL = 'INFO'  # 可选值: DEBUG, INFO, WARNING, ERROR, CRITICAL

# 图像增强
# both_transform 对两个图像应用相同的变换（如resize）
# 我们需要确保水平翻转也应用于两个图像
both_transform = A.Compose(
    [
        A.Resize(width=512, height=512),  # 降低训练分辨率以提高速度
        A.HorizontalFlip(p=0.5),
    ], 
    additional_targets={"mask": "image"}
)

# 仅对输入图像应用颜色抖动，并进行归一化和转张量
transform_only_input = A.Compose(
    [
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
        ToTensorV2(),
    ]
)

transform_only_mask = A.Compose(
    [
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
        ToTensorV2()
    ]
)