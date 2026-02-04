import sys
sys.path.insert(0, '/Users/apple/pyWork/pix2pix_hd/code')

import torch
import settings
from generator_model import Generator
from discriminator_model import Discriminator

def test_model_loading():
    """
    测试模型是否能够正常加载
    """
    print("测试模型加载...")
    print(f"设备: {settings.DEVICE}")
    print(f"学习率: {settings.LEARNING_RATE}")
    print(f"批量大小: {settings.BATCH_SIZE}")
    print(f"训练轮数: {settings.NUM_EPOCHS}")
    
    # 创建模型
    discriminator = Discriminator(num_discriminators=3, in_channels=settings.CHANNELS_IMG).to(settings.DEVICE)
    generator = Generator(in_channels=settings.CHANNELS_IMG).to(settings.DEVICE)
    
    print("模型创建成功!")
    print(f"生成器参数数量: {sum(p.numel() for p in generator.parameters())}")
    print(f"判别器参数数量: {sum(p.numel() for p in discriminator.parameters())}")
    
    # 尝试加载检查点
    if settings.LOAD_MODEL:
        try:
            import utilities
            utilities.load_checkpoint(settings.CHECKPOINT_GEN, generator, None, settings.LEARNING_RATE)
            print("生成器检查点加载成功!")
            
            utilities.load_checkpoint(settings.CHECKPOINT_DISC, discriminator, None, settings.LEARNING_RATE)
            print("判别器检查点加载成功!")
        except Exception as e:
            print(f"检查点加载失败: {e}")

if __name__ == "__main__":
    test_model_loading()