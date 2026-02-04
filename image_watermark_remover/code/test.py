"""
这个模块包含使用去水印模型处理测试图片的代码。
"""
import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

import settings
from generator_model import Generator

if settings.USE_LIGHTWEIGHT_GENERATOR:
    from lightweight_generator import LightweightGenerator

def load_model():
    """加载预训练的生成器模型。"""
    if settings.USE_LIGHTWEIGHT_GENERATOR:
        model = LightweightGenerator(in_channels=3, features=settings.GENERATOR_FEATURES).to(settings.DEVICE)
    else:
        model = Generator(in_channels=3, features=settings.GENERATOR_FEATURES).to(settings.DEVICE)
    
    # 首先尝试加载最新的模型检查点
    checkpoint_path = settings.CHECKPOINT_GEN
    if os.path.exists(checkpoint_path):
        # 在 PyTorch 2.6+ 版本中，weights_only=True 是默认值，但我们需要将其设为 False
        # 以正确加载检查点文件
        checkpoint = torch.load(checkpoint_path, map_location=settings.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        print(f"成功从检查点加载模型: {checkpoint_path}")
    else:
        print(f"警告: 未在 {checkpoint_path} 找到模型检查点")
        
        # 尝试加载最新的epoch模型
        import glob
        checkpoint_files = glob.glob(os.path.join(settings.CHECKPOINT_DIRECTORY, 'gen_epoch_*.pth.tar'))
        if checkpoint_files:
            # 选择最新的模型文件
            latest_checkpoint = max(checkpoint_files, key=os.path.getctime)
            checkpoint = torch.load(latest_checkpoint, map_location=settings.DEVICE, weights_only=False)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            print(f"成功从最新的epoch检查点加载模型: {latest_checkpoint}")
        else:
            print(f"警告: 未在 {settings.CHECKPOINT_DIRECTORY} 找到任何模型检查点")
    
    return model

def remove_watermark(model: Generator, input_image_path: str, output_image_path: str) -> None:
    """使用预训练模型去除输入图片中的水印。
    
    参数:
        model: 预训练的生成器模型
        input_image_path: 带水印的输入图片路径
        output_image_path: 去除水印后的图片保存路径
    """
    # 加载并变换输入图片
    input_image = Image.open(input_image_path).convert('RGB')
    original_size = input_image.size  # (width, height)
    
    # 计算下一个可以被256整除的尺寸（为了符合模型下采样/上采样的要求）
    required_size = (256 * (original_size[0] // 256 + 1), 256 * (original_size[1] // 256 + 1)) if max(original_size) % 256 != 0 else original_size
    
    # 定义图片变换流程
    transform = transforms.Compose([
        transforms.Resize(required_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    input_tensor = transform(input_image).unsqueeze(0).to(settings.DEVICE)
    
    # 模型推理
    with torch.no_grad():
        model.eval()
        output_tensor = model(input_tensor)
        
        # 对模型输出进行反归一化
        output_tensor = output_tensor * 0.5 + 0.5  # 将张量从 [-1, 1] 标准化到 [0, 1]
        output_tensor = torch.clamp(output_tensor, 0, 1)  # 确保张量在 [0, 1] 范围内
        
        # 将张量转换为PIL Image
        output_tensor = output_tensor.squeeze(0).cpu().numpy()
        output_tensor = np.transpose(output_tensor, (1, 2, 0))  # 从 (C, H, W) 转换为 (H, W, C)
        output_tensor = (output_tensor * 255).astype(np.uint8)  # 转换为 0-255 范围
        
        # 保存去水印后的图片 - 恢复为原始尺寸
        output_image = Image.fromarray(output_tensor)
        output_image = output_image.resize(original_size, Image.Resampling.LANCZOS)
        
        # 调整图片的对比度和亮度，使背景文字更清晰
        from PIL import ImageEnhance
        if settings.ENABLE_IMAGE_ENHANCE:
            enhancer = ImageEnhance.Contrast(output_image)
            output_image = enhancer.enhance(settings.CONTRAST_ENHANCE_RATIO)  # 调整对比度
            enhancer = ImageEnhance.Brightness(output_image)
            output_image = enhancer.enhance(settings.BRIGHTNESS_ENHANCE_RATIO)  # 调整亮度
        
        # 锐化图片，提高文字清晰度
        if settings.ENABLE_IMAGE_SHARPEN:
            enhancer = ImageEnhance.Sharpness(output_image)
            output_image = enhancer.enhance(settings.SHARPEN_RATIO)  # 锐化图片
        
        # 保存图片，使用高质量PNG格式
        if not settings.USE_DEFAULT_IMAGE_COMPRESSION:
            output_image.save(
                output_image_path, 
                format='PNG',
                quality=settings.IMAGE_QUALITY,
                optimize=True,
                compress_level=settings.PNG_COMPRESS_LEVEL,
            )
        else:
            output_image.save(output_image_path)
            
        print(f"去水印后的图片已保存至: {output_image_path} (原始尺寸: {original_size})")

def test_batch(model: Generator, input_dir: str, output_dir: str) -> None:
    """批量处理输入目录中的所有测试图片。
    
    参数:
        model: 预训练的生成器模型
        input_dir: 存放带水印测试图片的目录
        output_dir: 去水印后图片的保存目录
    """
    # 如果输出目录不存在则创建
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理输入目录中的所有图片
    for idx, filename in enumerate(os.listdir(input_dir)):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            remove_watermark(model, input_path, output_path)
        if idx == 9:
            return

def main():
    """主函数，用于执行去水印测试任务。"""
    # 加载模型
    generator = load_model()
    
    # 使用示例图片进行测试
    test_input_dir = os.path.join(settings.BASE_DIRECTORY, 'data', 'watermarked_images', )
    test_output_dir = os.path.join(settings.BASE_DIRECTORY, 'data', 'test')
    
    if os.path.exists(test_input_dir):
        print(f"开始批量处理测试目录下的图片: {test_input_dir}")
        test_batch(generator, test_input_dir, test_output_dir)
    else:
        # 如果测试目录不存在，则使用评估样例
        print(f"未找到测试目录，使用评估样例进行测试。")
        
        # 使用第一张评估样例图片进行测试
        input_image_path = os.path.join(settings.BASE_DIRECTORY, 'evaluation', 'input_image_0.png')
        output_image_path = os.path.join(settings.BASE_DIRECTORY, 'evaluation', 'watermark_removed_0.png')
        
        if os.path.exists(input_image_path):
            remove_watermark(generator, input_image_path, output_image_path)
        else:
            print(f"未找到任何测试图片，请将测试图片放置到以下目录: {test_input_dir}")

if __name__ == "__main__":
    main()